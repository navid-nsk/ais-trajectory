"""Profile both training paths (GRU + Transformer) at xcoarse 24h horizon.

Phase 7c.7. Runs a tiny representative training step (100 voyages, batch=32,
5 steps with profiler schedule wait=1/warmup=1/active=3) for each model and
dumps Chrome trace JSONs to tmp/profile_gru.json / tmp/profile_transformer.json.

Prints top-10 CUDA / CPU ops and a bottleneck-classification hint.

NOT a training run — this only exercises the forward+backward+step path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.profiler as profiler
from torch.utils.data import DataLoader

# Reuse trainer helpers so we're profiling the *exact* code path that
# headline training uses.
from arctic_ais.models.common import VoyageDataset, NTYPE_VOCAB
from arctic_ais.models.dest_seq2seq_gru.model import (
    DestSeq2SeqGRU, compute_loss as gru_compute_loss,
)
from arctic_ais.models.dest_seq2seq_gru.train import (
    _make_collate_with_anchors as gru_make_collate,
    _move as gru_move,
)
from arctic_ais.models.dest_seq2seq_transformer.model import (
    DestTransformer, compute_loss as tx_compute_loss,
)


def _summarise(prof: profiler.profile, label: str, fp) -> None:
    fp.write(f"\n===== {label} =====\n")
    # Top CUDA self-time.
    fp.write("\n--- Top 10 by CUDA self-time ---\n")
    fp.write(prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=10
    ))
    fp.write("\n--- Top 10 by CPU self-time ---\n")
    fp.write(prof.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=10
    ))


def _make_loader(ds: VoyageDataset, batch_size: int, collate) -> DataLoader:
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=collate, pin_memory=True, drop_last=True,
    )


def _profile_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    loader: DataLoader,
    compute_loss_fn,
    *,
    device: torch.device,
    n_steps: int,
    label: str,
    trace_dir: Path,
    autocast_dtype,
    extra_compute_loss_kwargs: dict | None = None,
    summary_fp,
    forward_kwargs: dict | None = None,
) -> float:
    """Run n_steps training iterations with the profiler attached.

    Returns the average wall-clock per step (post-warmup).
    """
    model.train()
    extra_compute_loss_kwargs = extra_compute_loss_kwargs or {}
    forward_kwargs = forward_kwargs or {}
    use_amp = autocast_dtype is not None

    # Pre-fetch enough batches that the iterator never runs out.
    it_loader = iter(loader)
    batches: list[dict] = []
    for _ in range(n_steps + 2):
        try:
            b = next(it_loader)
        except StopIteration:
            break
        batches.append(b)
    if not batches:
        raise RuntimeError(f"{label}: loader is empty (dataset too small)")

    # Warm-up step (cuDNN benchmarks, allocator caches, etc.).
    warm_batch = gru_move(batches[0], device)
    with torch.amp.autocast("cuda", enabled=use_amp,
                            dtype=autocast_dtype or torch.float16):
        out = model(warm_batch, **forward_kwargs)
        loss, _ = compute_loss_fn(out, warm_batch, **extra_compute_loss_kwargs)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    schedule = profiler.schedule(wait=1, warmup=1, active=3)
    activities = [profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(profiler.ProfilerActivity.CUDA)

    step_times: list[float] = []
    with profiler.profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=profiler.tensorboard_trace_handler(str(trace_dir)),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,  # stack capture is expensive on Windows
    ) as prof:
        for step in range(n_steps):
            batch = gru_move(batches[step % len(batches)], device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp,
                                    dtype=autocast_dtype or torch.float16):
                out = model(batch, **forward_kwargs)
                loss, _ = compute_loss_fn(out, batch, **extra_compute_loss_kwargs)
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.time() - t0)
            prof.step()

    avg = sum(step_times) / max(len(step_times), 1)
    _summarise(prof, label, summary_fp)
    summary_fp.write(f"\nPer-step wall-clock (s): {step_times}\n")
    summary_fp.write(f"Average step wall-clock: {avg*1000:.1f} ms\n")
    return avg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-voyages", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=5)
    ap.add_argument("--year", type=int, default=2015)
    ap.add_argument("--out-dir", type=str, default="tmp")
    ap.add_argument("--use-ice", action="store_true", default=True)
    ap.add_argument("--no-use-ice", dest="use_ice", action="store_false")
    ap.add_argument("--fused-adamw", action="store_true",
                    help="Use AdamW(fused=True) when constructing the "
                         "optimiser (the proposed easy-win).")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "profile_summary.txt"
    summary_fp = open(summary_path, "a", encoding="utf-8")
    summary_fp.write(
        f"\n\n#### Profile run at {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"max_voyages={args.max_voyages} bs={args.batch_size} "
        f"n_steps={args.n_steps} use_ice={args.use_ice} "
        f"fused_adamw={args.fused_adamw} ####\n"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary_fp.write(f"device={device}, torch={torch.__version__}\n")
    if device.type == "cuda":
        summary_fp.write(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # Performance switches (mirror trainer-import-time setup).
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # --- build dataset (24h xcoarse, with ice) ---------------------------
    print(f"[profile] building VoyageDataset(xcoarse, decoder_horizon=1440, "
          f"year={args.year}, max_voyages={args.max_voyages}, "
          f"include_ice={args.use_ice}) ...")
    ds_kwargs = dict(
        split="train",
        resolution="xcoarse",
        encoder_horizon_min=60,
        decoder_horizon_min=1440,
        sample_strategy="voyage_start",
        years=[args.year],
        include_ice=args.use_ice,
        max_voyages=args.max_voyages,
    )
    ds = VoyageDataset(**ds_kwargs)
    print(f"[profile] dataset size: {len(ds)} voyages, "
          f"n_input_features={ds.n_input_features}, "
          f"n_static_features={ds.n_static_features}, "
          f"n_clusters={ds.n_clusters}")
    if len(ds) < args.batch_size:
        print(f"[profile] WARNING: dataset only has {len(ds)} voyages "
              f"(batch_size={args.batch_size}); will not fill a batch")

    # ---------- GRU profile ---------------------------------------------
    print("[profile] >>> GRU (fp32 — known divergence in bf16)")
    gru_collate = gru_make_collate(ds)
    gru_loader = _make_loader(ds, args.batch_size, gru_collate)
    gru_model = DestSeq2SeqGRU(
        n_input_features=ds.n_input_features,
        n_static_features=ds.n_static_features,
        n_clusters=max(1, ds.n_clusters),
        enc_hidden=256, dec_hidden=512,
        enc_layers=2, dec_layers=2,
        dropout=0.1,
        dest_emb_dim=64, static_dim=64,
        ntype_vocab_size=max(20, len(NTYPE_VOCAB) + 4),
        ntype_emb_dim=16,
        teacher_forcing_p=0.5,
        use_dest_conditioning=True, use_static=True,
        use_dt_channel=True, use_destination_head=True,
    ).to(device)

    if args.fused_adamw and device.type == "cuda":
        gru_opt = torch.optim.AdamW(
            gru_model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True,
        )
        summary_fp.write("GRU optimiser: AdamW(fused=True)\n")
    else:
        gru_opt = torch.optim.AdamW(
            gru_model.parameters(), lr=1e-3, weight_decay=1e-4,
        )
        summary_fp.write("GRU optimiser: AdamW(fused=False)\n")

    gru_loss_kwargs = dict(
        w_traj=1.0, w_dest=0.5, w_tal=0.3,
        xy_scale_for_loss=10.0,
        sog_weight=0.1, cog_weight=0.1, ice_weight=0.1,
    )
    gru_avg = _profile_step(
        gru_model, gru_opt, gru_loader, gru_compute_loss,
        device=device, n_steps=args.n_steps, label="GRU (fp32)",
        trace_dir=out_dir / "profile_gru",
        autocast_dtype=None,  # GRU runs fp32 in headline training
        extra_compute_loss_kwargs=gru_loss_kwargs,
        forward_kwargs=dict(use_true_destination=True),
        summary_fp=summary_fp,
    )

    del gru_model, gru_opt, gru_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------- Transformer profile ------------------------------------
    print("[profile] >>> Transformer (bf16)")
    # Transformer uses the default collate (no special collate needed in
    # forecast mode).
    tx_loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=True, drop_last=True,
    )
    tx_model = DestTransformer(
        n_input_features=ds.n_input_features,
        n_static_features=ds.n_static_features,
        n_clusters=max(1, ds.n_clusters),
        d_model=256, nhead=8,
        num_encoder_layers=4, num_decoder_layers=4,
        dim_feedforward=1024, dropout=0.1,
        ntype_vocab_size=max(20, len(NTYPE_VOCAB) + 4),
        ntype_emb_dim=32,
        use_dest_conditioning=True, use_static=True,
        use_positional_encoding=True, use_dt_channel=True,
        scheduled_sampling_p=0.25,
    ).to(device)

    if args.fused_adamw and device.type == "cuda":
        tx_opt = torch.optim.AdamW(
            tx_model.parameters(), lr=2e-4, weight_decay=1e-4,
            betas=(0.9, 0.98), eps=1e-9, fused=True,
        )
        summary_fp.write("Transformer optimiser: AdamW(fused=True)\n")
    else:
        tx_opt = torch.optim.AdamW(
            tx_model.parameters(), lr=2e-4, weight_decay=1e-4,
            betas=(0.9, 0.98), eps=1e-9,
        )
        summary_fp.write("Transformer optimiser: AdamW(fused=False)\n")

    tx_loss_kwargs = dict(
        cluster_centers_xy=None,
        w_traj=1.0, w_dest=0.5, w_endpoint=0.3, w_ice=0.1,
    )
    tx_avg = _profile_step(
        tx_model, tx_opt, tx_loader, tx_compute_loss,
        device=device, n_steps=args.n_steps, label="Transformer (bf16)",
        trace_dir=out_dir / "profile_transformer",
        autocast_dtype=torch.bfloat16,
        extra_compute_loss_kwargs=tx_loss_kwargs,
        forward_kwargs=dict(use_true_destination=True, autoregressive=False),
        summary_fp=summary_fp,
    )

    summary_fp.write(
        f"\nSUMMARY: GRU {gru_avg*1000:.1f} ms/step, "
        f"Transformer {tx_avg*1000:.1f} ms/step "
        f"(batch_size={args.batch_size}, decoder_len=144)\n"
    )
    summary_fp.close()
    print(f"\n[profile] wrote summary to {summary_path}")
    print(f"[profile] GRU {gru_avg*1000:.1f} ms/step | "
          f"Transformer {tx_avg*1000:.1f} ms/step")
    return 0


if __name__ == "__main__":
    sys.exit(main())
