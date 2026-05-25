"""Destination-guided Transformer trajectory predictor (Model D).

Architecture
------------

A standard Transformer encoder-decoder (Vaswani et al. 2017) with two
Arctic-AIS-specific extensions:

  1. A *destination head* off the encoder that predicts the voyage cluster
     id, supervised by cross-entropy.
  2. A *destination-conditioned decoder* that prepends an embedding of the
     selected destination (true at training time, predicted at inference)
     as the first decoder token. Cross-attention propagates this signal
     across every decoder layer.

Static vessel metadata (vessel type, length, GT, width, draught, NaN flags)
is projected to ``d_model`` and prepended to the encoder sequence as a
"static token" at position 0 — same role as a [CLS] in BERT, except it
also carries numeric features.

Shapes
------

Let ``E = encoder_len`` and ``D = decoder_len`` (defaults 12 and 72).

    encoder_input    [B, E,   5]
    decoder_target   [B, D,   5]
    encoder_dt       [B, E]
    decoder_dt       [B, D]
    static           [B, 8]
    destination_id   [B]                  (int64; -1 = UNK)

Forward pass:

    encoder_input -> dt-concat -> enc_proj -> [B, E, d_model]
                                  ^^^^^^^^^
    static -> static_proj      -> [B, 1, d_model]                (prepended)
                                          \
                                           +-> [B, E+1, d_model] --(+ PE)
                                                |
                                           Transformer Encoder
                                                |
                                                v
                                  enc_out: [B, E+1, d_model]

    enc_out[:, 0]  (static-token output) -> dest_head -> [B, n_clusters]

    pred_or_true_dest_id -> dest_emb -> [B, 1, d_model]          (prepended)
    decoder_target -> shift right -> dec_proj -> [B, D, d_model]
                                                  \
                                                   +-> [B, D+1, d_model] --(+ PE)
                                                       |
                                                  Transformer Decoder
                                                  (causal self-attn,
                                                   cross-attn to enc_out)
                                                       |
                                                       v
                                            dec_out: [B, D+1, d_model]
    dec_out[:, 1:] -> out_proj -> pred_trajectory [B, D, 5]

Loss
----

    traj_loss     = mean Haversine great-circle distance in NM between
                    predicted and true (y, x) at every decoder step. The
                    sog/sin_cog/cos_cog channels are NOT supervised directly
                    — their errors propagate through future position
                    predictions.
    dest_loss     = CE(dest_logits, destination_id), masking destination_id == -1.
    endpoint_loss = Haversine NM between the y/x of the predicted *last
                    decoder step* and the true decoder endpoint (FDE).

    L = w_traj * traj_loss + w_dest * dest_loss + w_endpoint * endpoint_loss

Defaults: (1.0, 0.5, 0.3).

Inference
---------

Two modes:

    forward(batch, autoregressive=False, use_true_destination=True)
        Teacher-forced; used at training time.

    forward(batch, autoregressive=True,  use_true_destination=False)
        Autoregressive (one step at a time). The destination is taken from
        the model's own ``dest_logits`` (argmax). Used at validation/test.

The autoregressive loop materialises a [B, t, d_model] decoder input that
grows from t=1 (just the destination token) to t=D+1 over D steps.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- positional encoding --------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal PE (Vaswani et al. 2017).

    Registered as a buffer so it moves with .to(device) / .cuda() and is
    saved in state_dict for reproducibility.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # pe shape: [max_len, d_model]
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add PE to x. x shape: [B, T, d_model]. Returns same shape."""
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)  # [1, T, d] broadcasts over B


# ---- static feature embedding --------------------------------------------

class StaticFeatureEncoder(nn.Module):
    """Project the per-vessel static vector into a d_model "static token".

    Input ``static`` from VoyageDataset is float32 [B, 8]:
        idx 0   ntype_id (cast to float for packing; we cast back to long)
        idx 1   length
        idx 2   gt
        idx 3   width
        idx 4   draught
        idx 5   length_nan_flag
        idx 6   gt_nan_flag
        idx 7   width_nan_flag

    Output: [B, d_model] (caller unsqueezes a time dimension to prepend).
    """

    def __init__(
        self,
        d_model: int,
        n_static_features: int = 8,
        ntype_vocab_size: int = 20,
        ntype_emb_dim: int = 32,
    ):
        super().__init__()
        self.n_static_features = n_static_features
        self.ntype_emb = nn.Embedding(ntype_vocab_size, ntype_emb_dim)
        # Numeric features are idx 1..7 = 7 floats.
        n_numeric = n_static_features - 1
        # LayerNorm on the raw 7 numeric features (length, GT, width, draught,
        # and the three NaN flags) so wildly different physical scales don't
        # blow up the projection. Cheaper and more adaptive than fixed scales.
        self.numeric_ln = nn.LayerNorm(n_numeric)
        self.proj = nn.Sequential(
            nn.Linear(n_numeric + ntype_emb_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, static: torch.Tensor) -> torch.Tensor:
        # static: [B, n_static_features]
        ntype_id = static[:, 0].long().clamp_min(0)  # [B]
        # Clamp to vocab size in case CSV has more ntypes than reserved.
        ntype_id = ntype_id.clamp(max=self.ntype_emb.num_embeddings - 1)
        ntype = self.ntype_emb(ntype_id)             # [B, ntype_emb_dim]
        numeric = static[:, 1:]                       # [B, 7]
        numeric = self.numeric_ln(numeric)            # normalize raw scales
        x = torch.cat([ntype, numeric], dim=-1)       # [B, ntype_emb_dim + 7]
        return self.proj(x)                           # [B, d_model]


# ---- main model -----------------------------------------------------------

class DestTransformer(nn.Module):
    """Destination-guided Transformer encoder-decoder.

    Parameters
    ----------
    n_input_features : int
        Per-step channel count of encoder_input / decoder_target. Default 5.
    n_static_features : int
        Length of the static feature vector. Default 8.
    n_clusters : int
        Number of destination clusters. The destination embedding has
        n_clusters + 1 rows (last row = UNK token, index n_clusters).
    d_model : int
        Transformer hidden size.
    nhead : int
        Attention heads (must divide d_model).
    num_encoder_layers, num_decoder_layers : int
        Layer counts. 4-6 is the recommended range.
    dim_feedforward : int
        Inner dim of the position-wise FFN. Typically 4*d_model.
    dropout : float
        Applied throughout.
    ntype_vocab_size, ntype_emb_dim : int
        Static-feature embedding for the categorical ntype id.
    use_dest_conditioning : bool
        If True (default), prepend the destination embedding to the decoder.
        Setting False removes the conditioning while still predicting the
        cluster (useful for ablation).
    use_static : bool
        If True (default), prepend the static-feature token to the encoder.
    use_positional_encoding : bool
        If True (default), add sinusoidal PE to encoder + decoder inputs.
        Disable for ablation.
    max_seq_len : int
        Upper bound for positional encoding tables.
    use_dt_channel : bool
        If True, concatenate the per-step minutes-since-start as an extra
        input channel (recommended; helps the model handle irregular dt).
    scheduled_sampling_p : float
        Probability (per sample, per step) of replacing the teacher-forced
        decoder input at position p (p >= 1) with the model's OWN
        prediction of decoder_target[p-1] from a no-grad first pass.
        Default 0.0 (pure teacher forcing). Recommended values 0.2-0.3 once
        the model has learned the basic dynamics; it narrows the train/AR
        distribution gap dramatically (this is the standard fix for the
        exposure-bias problem that otherwise makes AR validation many times
        worse than the teacher-forced train loss).
    """

    def __init__(
        self,
        n_input_features: int = 5,
        n_static_features: int = 8,
        n_clusters: int = 594,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        ntype_vocab_size: int = 20,
        ntype_emb_dim: int = 32,
        use_dest_conditioning: bool = True,
        use_static: bool = True,
        use_positional_encoding: bool = True,
        max_seq_len: int = 512,
        use_dt_channel: bool = True,
        scheduled_sampling_p: float = 0.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by nhead={nhead}"
            )
        self.n_input_features = n_input_features
        self.n_static_features = n_static_features
        self.n_clusters = n_clusters
        self.d_model = d_model
        self.use_dest_conditioning = use_dest_conditioning
        self.use_static = use_static
        self.use_positional_encoding = use_positional_encoding
        self.use_dt_channel = use_dt_channel
        # Scheduled sampling probability (used during training only). 0.0
        # == pure teacher forcing; 1.0 == fully free-running on every step
        # (model never sees a true input). 0.2-0.3 is the standard recipe.
        self.scheduled_sampling_p = float(scheduled_sampling_p)

        # Input projections (encoder/decoder share the input channel layout
        # but get separate projections so they can specialise).
        in_channels = n_input_features + (1 if use_dt_channel else 0)
        self.enc_proj = nn.Linear(in_channels, d_model)
        self.dec_proj = nn.Linear(in_channels, d_model)

        # ---- input normalization --------------------------------------------
        # Fixed per-channel scaling for the trajectory channels:
        #   [y_km, x_km, sog_kn, sin_cog, cos_cog (, ice_conc)]
        # y/x can reach 300+ km, sog reaches ~30 kn, sin/cos are already in
        # [-1, 1], ice_conc (optional 6th channel) is already in [0, 1].
        # Dividing by these scales puts every channel roughly O(1) before
        # the linear projection so attention scores don't explode in fp16.
        # The output projection multiplies back by the same buffer so the
        # predicted trajectory comes out in raw km/kn (which the Haversine
        # loss expects).
        # NB: must match n_input_features. If the caller ever changes the
        #     channel layout, this buffer must be updated to match.
        input_scale = torch.tensor(
            [100.0, 100.0, 10.0, 1.0, 1.0, 1.0][:n_input_features],
            dtype=torch.float32,
        )
        self.register_buffer("input_scale", input_scale, persistent=False)
        # dt is in minutes (0..600+); scale to hours-ish.
        self.dt_scale = 60.0

        # LayerNorm right after the input projections to keep each token's
        # activations well-conditioned regardless of how the raw scaling
        # interacts with the learned projection. Applied in d_model space.
        self.enc_input_ln = nn.LayerNorm(d_model)
        self.dec_input_ln = nn.LayerNorm(d_model)

        # Static feature encoder (-> static token at encoder pos 0).
        self.static_encoder = (
            StaticFeatureEncoder(
                d_model=d_model,
                n_static_features=n_static_features,
                ntype_vocab_size=ntype_vocab_size,
                ntype_emb_dim=ntype_emb_dim,
            )
            if use_static
            else None
        )

        # Destination embedding for decoder conditioning.
        # +1 row reserved for UNK (last index = n_clusters).
        self.dest_emb = nn.Embedding(n_clusters + 1, d_model)
        self.unk_dest_id = n_clusters  # last row

        # Positional encoding (shared between enc and dec).
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_seq_len)

        # Transformer encoder / decoder.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # pre-LN — more stable for deeper stacks
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            # We use norm_first=True (pre-LN); the nested-tensor fastpath
            # doesn't apply and otherwise emits a noisy UserWarning. Be
            # explicit to silence it.
            enable_nested_tensor=False,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        # Heads.
        # Destination classification head reads the static-token output
        # (pos 0) if present; otherwise the mean-pooled encoder output.
        self.dest_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_clusters),
        )
        # Trajectory head: d_model -> n_input_features.
        self.out_proj = nn.Linear(d_model, n_input_features)

        # Learnable BOS for the decoder when conditioning is disabled
        # (otherwise the destination embedding plays that role).
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.bos, std=0.02)

        # Initialisation.
        self._reset_parameters()

    # ---- init -------------------------------------------------------------

    def _reset_parameters(self) -> None:
        """Xavier init for projection layers; default for nn.Transformer
        sublayers (they have their own init)."""
        for m in [self.enc_proj, self.dec_proj, self.out_proj]:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.dest_emb.weight, std=0.02)

    # ---- helpers ----------------------------------------------------------

    @staticmethod
    def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
        """[T, T] additive mask: 0 on/below diagonal, -inf above."""
        return torch.triu(
            torch.full((T, T), float("-inf"), device=device), diagonal=1
        )

    # One-time warning latch (class-level): we don't want to spam logs every
    # step if upstream data is dirty, just complain once.
    _warned_nan_input: bool = False

    @classmethod
    def _warn_once(cls, msg: str) -> None:
        if not cls._warned_nan_input:
            cls._warned_nan_input = True
            print(f"[DestTransformer] WARNING: {msg}")

    @classmethod
    def _sanitize_batch(cls, batch: dict) -> dict:
        """Return a *shallow copy* of ``batch`` with model-input tensors
        cleaned in-place-on-the-copy. We replace NaN/Inf and clamp the y/x
        (km) channels to a safe range to prevent fp16/bf16 overflow.

        We do NOT mutate the caller's dict.

        Performance note
        ----------------
        Earlier revisions of this method called ``torch.isnan(...).any()``
        on every input tensor to decide whether to print a warning. That
        forced a host<->device sync on EVERY forward pass and was the
        single biggest waste in the hot path. We now apply ``nan_to_num``
        unconditionally (it's a cheap fused op that no-ops for clean
        tensors) and skip the detection entirely. If you need NaN
        debugging, run with ``torch.autograd.set_detect_anomaly(True)``
        outside of this method.
        """
        cleaned = dict(batch)

        for key in ("encoder_input", "decoder_target"):
            t = cleaned.get(key)
            if isinstance(t, torch.Tensor):
                t = torch.nan_to_num(t, nan=0.0, posinf=1e4, neginf=-1e4)
                if t.size(-1) >= 2:
                    # Clamp y/x channels (idx 0, 1) only; keep sog and
                    # sin/cos cog as-is.
                    yx = t[..., :2].clamp(-2000.0, 2000.0)
                    rest = t[..., 2:]
                    t = torch.cat([yx, rest], dim=-1)
                cleaned[key] = t

        for key in ("encoder_dt", "decoder_dt", "static"):
            t = cleaned.get(key)
            if isinstance(t, torch.Tensor):
                cleaned[key] = torch.nan_to_num(
                    t, nan=0.0, posinf=1e4, neginf=-1e4
                )

        return cleaned

    def _maybe_pe(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_positional_encoding:
            return self.pos_enc(x)
        return x

    def _make_enc_input(self, batch: dict) -> torch.Tensor:
        """Build [B, E(+1), d_model] from encoder_input + static."""
        x_raw = batch["encoder_input"]              # [B, E, n_input]
        # Fixed per-channel scaling so y_km/x_km/sog don't dominate.
        x = x_raw / self.input_scale                # broadcast on last dim
        if self.use_dt_channel:
            dt = batch["encoder_dt"].unsqueeze(-1)  # [B, E, 1]
            dt = dt / self.dt_scale
            x = torch.cat([x, dt], dim=-1)         # [B, E, n_input+1]
        h = self.enc_proj(x)                        # [B, E, d_model]
        h = self.enc_input_ln(h)                    # stabilise activations
        if self.use_static and self.static_encoder is not None:
            static_tok = self.static_encoder(batch["static"]).unsqueeze(1)
            # [B, 1, d_model] -> prepend
            h = torch.cat([static_tok, h], dim=1)   # [B, E+1, d_model]
        return self._maybe_pe(h)

    def _dest_token(self, dest_id: torch.Tensor) -> torch.Tensor:
        """Look up destination embedding. UNK (-1) -> last row."""
        # dest_id: [B] long, may contain -1. Use ``torch.where`` so we do
        # not need to allocate via clone + boolean-mask assignment.
        ids = torch.where(
            dest_id < 0,
            torch.full_like(dest_id, self.unk_dest_id),
            dest_id,
        )
        ids = ids.clamp(min=0, max=self.dest_emb.num_embeddings - 1)
        return self.dest_emb(ids).unsqueeze(1)     # [B, 1, d_model]

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the encoder. Returns (enc_out, dest_logits).

        enc_out      [B, E+1, d_model]   (or [B, E, d_model] if no static)
        dest_logits  [B, n_clusters]
        """
        enc_in = self._make_enc_input(batch)
        enc_out = self.encoder(enc_in)
        # Destination head: use static-token pos 0 if present, else mean-pool.
        if self.use_static and self.static_encoder is not None:
            cls_h = enc_out[:, 0]                   # [B, d_model]
        else:
            cls_h = enc_out.mean(dim=1)             # [B, d_model]
        dest_logits = self.dest_head(cls_h)          # [B, n_clusters]
        return enc_out, dest_logits

    # ---- forward (training: teacher forced) -------------------------------

    def forward(
        self,
        batch: dict,
        *,
        use_true_destination: bool = True,
        autoregressive: bool = False,
    ) -> dict:
        """Run the model.

        Args
        ----
        batch : dict
            From VoyageDataset, must contain:
                encoder_input, encoder_dt, static, decoder_target,
                decoder_dt, destination_id
        use_true_destination : bool
            If True, condition the decoder on batch['destination_id'].
            If False, take argmax of dest_logits.
        autoregressive : bool
            If True, run the decoder step-by-step feeding predictions
            back in (used at validation/test). If False, run with
            teacher-forced inputs (used during training).

        Returns
        -------
        dict with keys
            'pred_trajectory' : [B, D, n_input_features]
            'dest_logits'     : [B, n_clusters]
        """
        # Defensive sanitisation: replace NaN/Inf and clamp y/x channels.
        # This prevents fp16 overflow under autocast when upstream data has
        # rare bad values (dateline-crossing voyages, missing fields, etc.).
        batch = self._sanitize_batch(batch)
        enc_out, dest_logits = self.encode(batch)

        # Pick the destination to feed into the decoder.
        if self.use_dest_conditioning:
            if use_true_destination:
                dest_id = batch["destination_id"]
            else:
                dest_id = dest_logits.argmax(dim=-1)
            dest_tok = self._dest_token(dest_id)    # [B, 1, d_model]
        else:
            # Decoder still needs a leading token. Use the learnable BOS.
            B = enc_out.size(0)
            dest_tok = self.bos.expand(B, -1, -1)   # [B, 1, d_model]

        if autoregressive:
            pred = self._decode_autoregressive(enc_out, dest_tok, batch)
        else:
            pred = self._decode_teacher_forced(enc_out, dest_tok, batch)

        return {"pred_trajectory": pred, "dest_logits": dest_logits}

    # ---- decoding ---------------------------------------------------------
    #
    # IMPORTANT — both the teacher-forced and the autoregressive decoders
    # MUST be byte-identical on the forward computation given the same
    # inputs at the same positions. Any divergence between paths shows up
    # at val time as "model is much worse than train loss" and is
    # historically the #1 source of seq2seq bugs.
    #
    # To eliminate that entire bug class we route both paths through
    # *exactly one* "build d_model token from a normalised (target + dt)"
    # helper, and *exactly one* "run the decoder on a list of d_model
    # tokens" helper. The TF path builds the full D-length input in a
    # single vectorised call; the AR path appends one token per step. Each
    # individual operation (linear, layernorm, PE, attention) is invoked
    # via the same helper so there is no chance of a subtle mismatch.
    #
    # The convention is:
    #   - position 0 in dec_in is `dest_tok` (un-normed).
    #   - position p (1 <= p <= D-1) in dec_in is the d_model token built
    #     from `(prev_step_norm, dt[p-1] / dt_scale)`, where
    #     `prev_step_norm` is the target step at index `p-1` divided by
    #     `input_scale` (TF) or the model's prediction of step `p-1` in
    #     normalised space (AR).
    #   - the output at position t predicts decoder_target[:, t] in
    #     normalised space; we multiply by input_scale on the way out.

    def _build_dec_token(
        self,
        prev_step_norm: torch.Tensor,
        dt_norm: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build a single d_model decoder input token from a normalised
        previous-step vector (+ optional dt channel).

        Inputs
        ------
        prev_step_norm : [B, T, n_input]
            Previous step(s) in normalised space (already divided by
            input_scale).
        dt_norm : [B, T, 1] or None
            Per-step dt, already divided by dt_scale.

        Output
        ------
        [B, T, d_model] — projected and LayerNorm'd. CALLER prepends
        dest_tok and adds PE.

        T can be 1 (single-step AR feed) or D-1 (vectorised TF feed); both
        produce mathematically identical per-token results since dec_proj
        is a per-position Linear and dec_input_ln normalises over the last
        (d_model) dim only.
        """
        if dt_norm is not None:
            x = torch.cat([prev_step_norm, dt_norm], dim=-1)
        else:
            x = prev_step_norm
        return self.dec_input_ln(self.dec_proj(x))

    def _decode_block(
        self,
        dec_tokens: torch.Tensor,
        enc_out: torch.Tensor,
    ) -> torch.Tensor:
        """Run the decoder on a [B, T, d_model] stack of un-PE'd tokens.

        Applies PE, builds a TxT causal mask, calls the TransformerDecoder
        with cross-attention to enc_out, and returns the full dec_out in
        d_model space (not yet projected to the trajectory head). Used by
        BOTH the teacher-forced and autoregressive paths so they cannot
        drift apart.
        """
        x = self._maybe_pe(dec_tokens)
        causal = self._causal_mask(x.size(1), x.device)
        return self.decoder(x, enc_out, tgt_mask=causal)

    def _normalise_decoder_inputs(
        self, batch: dict
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Pre-scale decoder_target and decoder_dt the same way for both
        paths. Returns (tgt_scaled, dt_norm) where shapes are
        [B, D, n_input] and [B, D, 1] (or None).
        """
        tgt = batch["decoder_target"]              # [B, D, n_input]
        tgt_scaled = tgt / self.input_scale
        if self.use_dt_channel:
            dt_norm = batch["decoder_dt"].unsqueeze(-1) / self.dt_scale
        else:
            dt_norm = None
        return tgt_scaled, dt_norm

    def _decode_teacher_forced(
        self,
        enc_out: torch.Tensor,
        dest_tok: torch.Tensor,
        batch: dict,
    ) -> torch.Tensor:
        """Teacher-forced decode. Returns [B, D, n_input_features].

        Standard shifted-right scheme:
            position 0    = dest_tok                       (un-normed)
            position p>=1 = token(target_step_{p-1},
                                  dt[p-1])                  (normed)
            output[t] predicts decoder_target[:, t].

        With ``self.scheduled_sampling_p > 0`` AND ``self.training`` we
        first run a no-grad teacher-forced forward, then with the given
        per-(sample, step) probability replace the input at position p
        with a token built from the model's own prediction of
        decoder_target[:, p-1]. This shrinks the train/inference
        distribution mismatch (exposure bias) — the single most common
        cause of "AR validation is many x worse than TF training". The
        prediction comes from a *detached* forward so we don't quadruple
        backprop cost.
        """
        tgt_scaled, dt_norm = self._normalise_decoder_inputs(batch)
        B, D, _ = tgt_scaled.shape

        # ---- shift right: drop last step ---------------------------------
        prev_norm = tgt_scaled[:, :-1]              # [B, D-1, n_input]
        if dt_norm is not None:
            # dt_norm[p] is the dt of decoder step p, and we want the dt
            # alongside *prev_step_{p}* at decoder-input-position p+1, so
            # the dt channel paired with prev_norm[:, :-1+1] is
            # dt_norm[:, :-1] (steps 0..D-2). This matches the AR feedback,
            # where the token built at iteration t uses dt_norm[:, t:t+1].
            prev_dt = dt_norm[:, :-1]               # [B, D-1, 1]
        else:
            prev_dt = None

        # ---- optional scheduled sampling --------------------------------
        # Mix in the model's own predictions at a per-sample / per-step
        # rate. We run a quick no-grad TF pass to get the model's current
        # predictions, then linearly mix them with the truth at the
        # specified probability. Only active during training.
        if (
            self.training
            and self.scheduled_sampling_p > 0.0
            and D > 1
        ):
            with torch.no_grad():
                # Detached forward — same code path, but the predictions
                # won't propagate gradients through the second pass.
                tf_tokens = self._build_dec_token(prev_norm, prev_dt)
                dec_in_no_grad = torch.cat([dest_tok, tf_tokens], dim=1)
                dec_out_no_grad = self._decode_block(dec_in_no_grad, enc_out)
                # pred_norm_no_grad[:, p] predicts step p in normalised
                # space; we want to feed pred[:, p-1] back at position p,
                # so for prev_norm we want pred_norm_no_grad[:, :D-1].
                pred_norm_no_grad = self.out_proj(dec_out_no_grad)  # [B, D, n_in]
                pred_prev = pred_norm_no_grad[:, :-1]  # [B, D-1, n_input]

            # Bernoulli mask: 1 -> use model prediction, 0 -> use truth.
            # Shape [B, D-1, 1] so it broadcasts across n_input channels;
            # different (sample, step) draws choose independently — mirrors
            # the GRU's per-sample sampling but adds per-step variation.
            ss_mask = (
                torch.rand(B, D - 1, 1, device=prev_norm.device)
                < self.scheduled_sampling_p
            ).to(prev_norm.dtype)
            prev_norm = ss_mask * pred_prev + (1.0 - ss_mask) * prev_norm

        # ---- build d_model tokens for positions 1..D-1 ------------------
        dec_in_steps = self._build_dec_token(prev_norm, prev_dt)  # [B, D-1, d_model]

        # Prepend dest_tok at position 0 (NOT normed — already in d_model
        # space from the embedding / learnable BOS), then run decoder.
        dec_in = torch.cat([dest_tok, dec_in_steps], dim=1)        # [B, D, d_model]
        dec_out = self._decode_block(dec_in, enc_out)              # [B, D, d_model]

        pred_norm = self.out_proj(dec_out)          # [B, D, n_input]
        return pred_norm * self.input_scale         # back to raw km/kn

    def _decode_autoregressive(
        self,
        enc_out: torch.Tensor,
        dest_tok: torch.Tensor,
        batch: dict,
    ) -> torch.Tensor:
        """Autoregressive decode. Returns [B, D, n_input_features].

        Steps through D iterations, appending one d_model token per step.
        Uses the SAME `_build_dec_token` / `_decode_block` helpers as the
        teacher-forced path so there's no chance of a mask/PE/LayerNorm
        mismatch between paths.

        At step t we feed the full prefix [dest_tok, tok_1, ..., tok_t]
        back through the decoder and use the output at the last position
        as the prediction for decoder step t. For default D=72 this is
        fine (O(D^2) attention is cheap); for much larger D switch to
        KV-caching.
        """
        _, dt_norm = self._normalise_decoder_inputs(batch)
        D = batch["decoder_target"].size(1)

        # Running prefix of decoder input tokens (in d_model space).
        dec_tokens = [dest_tok]                     # list of [B, 1, d_model]
        preds_norm: list[torch.Tensor] = []         # list of [B, 1, n_input]

        for t in range(D):
            # Stack current prefix: [B, t+1, d_model].
            x = torch.cat(dec_tokens, dim=1)
            dec_out = self._decode_block(x, enc_out)
            # Output at position t is the prediction for decoder step t.
            # out_proj operates in normalised space; keep the normalised
            # form so we can (a) feed it back through _build_dec_token on
            # the next step (matching TF input scale) and (b) multiply by
            # input_scale before returning.
            y_t_norm = self.out_proj(dec_out[:, -1:])    # [B, 1, n_input]
            preds_norm.append(y_t_norm)

            # Build the next input token from this prediction (+ dt
            # channel). This is the SAME helper TF uses; the only
            # difference vs TF is that here `y_t_norm` is the model's
            # prediction instead of the ground-truth target step.
            if dt_norm is not None:
                dt_t = dt_norm[:, t:t + 1]          # [B, 1, 1]
            else:
                dt_t = None
            nxt_tok = self._build_dec_token(y_t_norm, dt_t)  # [B, 1, d_model]
            dec_tokens.append(nxt_tok)

        pred_norm = torch.cat(preds_norm, dim=1)    # [B, D, n_input]
        return pred_norm * self.input_scale         # back to raw km/kn


# ---- loss -----------------------------------------------------------------

def build_cluster_centers_xy(
    cluster_df,
    n_clusters: int,
) -> torch.Tensor:
    """Build a [n_clusters, 2] tensor of (lat, lon) cluster centers.

    `cluster_df` is the polars DataFrame from
    `arctic_ais.models.common.load_clusters()`.

    Returns float32 tensor on CPU. The caller is expected to move it to the
    device and convert to the model's local coordinate frame at training
    time (cluster centers are in absolute lat/lon; the model works in
    relative-to-start km).
    """
    centers = torch.zeros(n_clusters, 2, dtype=torch.float32)
    cids = cluster_df["cluster_id"].to_list()
    lats = cluster_df["center_lat"].to_list()
    lons = cluster_df["center_lon"].to_list()
    for cid, lat, lon in zip(cids, lats, lons):
        if 0 <= int(cid) < n_clusters:
            centers[int(cid), 0] = float(lat)
            centers[int(cid), 1] = float(lon)
    return centers


def _endpoint_xy_for_voyage(
    batch: dict,
    cluster_centers_latlon: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each sample, return the (y_km_north, x_km_east) of the true
    destination cluster center in the *same relative-to-encoder-start*
    frame the model predicts in.

    Returns
    -------
    target_yx : [B, 2]   the cluster center in km offset from the first
                          encoder point.
    valid     : [B]      bool — True if destination_id >= 0 AND we have a
                          cluster center for it.

    Notes
    -----
    The dataset normalises lat/lon via the equirectangular small-displacement
    approximation:

        y_km = (lat - lat0) * 111
        x_km = (lon - lon0) * 111 * cos(lat0_rad)

    where (lat0, lon0) is the *first encoder point*. We recover (lat0, lon0)
    by inverting the y/x of `encoder_input[:, 0]` (which is always [0, 0] by
    construction) — but since we can't know lat0 without it, we approximate
    lat0 by reading the cluster-center latitude and assuming the encoder
    start latitude is "close enough" for the cos-correction. In practice the
    caller passes `lat0` explicitly via batch['_lat0_lon0'] if available;
    otherwise we estimate lat0 from the decoder ground truth.

    For this baseline implementation, since `VoyageDataset` does not expose
    lat0/lon0 directly, we instead compute the endpoint loss between
    *predicted last decoder step* and *true last decoder step* expressed in
    relative coords — which is just FDE on the (y, x) channels — and add the
    destination cluster center as an absolute anchor only when the dataset
    exposes lat0/lon0 in the batch. The destination-loss term already
    pressures the encoder toward the right cluster.
    """
    # Default: align endpoint to the TRUE decoder endpoint in relative coords.
    # decoder_target[:, -1, :2] are (y, x) at the final step.
    target_yx = batch["decoder_target"][:, -1, :2]
    valid = torch.ones(target_yx.size(0), dtype=torch.bool,
                       device=target_yx.device)
    return target_yx, valid


# ---- coordinate / distance helpers used by the loss ----------------------

# Reference latitude for the relative-to-start km projection. train.py uses
# lat0 = 70.0 deg as the global reference for ADE/FDE evaluation; we use the
# same constant here so traj/endpoint losses share an interpretable
# nautical-mile scale.
_LAT0_REF_DEG: float = 70.0
_KM_PER_DEG_LAT: float = 111.0  # equirectangular small-displacement approx
# 111 * cos(70 deg) ~= 37.96 km per deg lon at lat 70.
_KM_PER_DEG_LON_AT_REF: float = 111.0 * math.cos(math.radians(_LAT0_REF_DEG))
# Earth's mean radius in nautical miles (matches metrics._R_NM).
_R_NM: float = 3440.065


def _haversine_nm_from_yx(
    pred_yx: torch.Tensor,
    true_yx: torch.Tensor,
) -> torch.Tensor:
    """Haversine distance in nautical miles between predicted and true
    (y_km, x_km) points expressed in the relative-to-encoder-start frame.

    Both inputs share the same (unknown) anchor (lat0, lon0); since
    haversine is translation-equivariant under small displacements, the
    anchor cancels out and we can use a fixed reference lat0=70 deg for
    the km->deg conversion.

    Inputs shape: [..., 2] with channel 0 = y (north, km), 1 = x (east, km).
    Returns: distance in NM with the leading shape preserved (last dim
    reduced away).

    Computed in float32 (haversine is well-conditioned at the scales we
    see; we don't need fp64) so it stays AMP-friendly.
    """
    # Promote to float32 so the trig math stays numerically stable even
    # when this helper is called inside an fp16 autocast region.
    pred_yx = pred_yx.float()
    true_yx = true_yx.float()
    # Convert relative-km to *relative-degree* offsets from the reference
    # anchor. The anchor itself is identical for pred and true so cancels.
    py = pred_yx[..., 0] / _KM_PER_DEG_LAT
    px = pred_yx[..., 1] / _KM_PER_DEG_LON_AT_REF
    ty = true_yx[..., 0] / _KM_PER_DEG_LAT
    tx = true_yx[..., 1] / _KM_PER_DEG_LON_AT_REF
    # Add the reference latitude back so cos(lat) inside haversine is
    # evaluated at a realistic Arctic latitude rather than equator.
    lat1 = torch.deg2rad(py + _LAT0_REF_DEG)
    lat2 = torch.deg2rad(ty + _LAT0_REF_DEG)
    dlat = lat2 - lat1
    dlon = torch.deg2rad(tx - px)
    a = torch.sin(dlat * 0.5) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon * 0.5) ** 2
    a = a.clamp(0.0, 1.0)
    return 2.0 * _R_NM * torch.asin(torch.sqrt(a + 1e-12))


def compute_loss(
    out: dict,
    batch: dict,
    cluster_centers_xy: Optional[torch.Tensor] = None,
    *,
    w_traj: float = 1.0,
    w_dest: float = 0.5,
    w_endpoint: float = 0.3,
    w_ice: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """Compute the combined loss.

    Trajectory and endpoint terms are computed in **nautical miles** via the
    Haversine formula, using a fixed reference latitude of 70 deg (matching
    train.evaluate). This keeps every component in a physically meaningful,
    naturally O(1-100) range so fp16 AMP doesn't overflow.

    The non-positional channels (speed, sin_cog, cos_cog at indices 2, 3, 4)
    are NOT supervised directly — their errors propagate through future
    position predictions, and a previously included auxiliary MSE on those
    channels was driving the loss into the 10K-1M range under raw SOG
    units (0..30 kn).

    Parameters
    ----------
    out : dict
        Output of DestTransformer.forward — has 'pred_trajectory' and
        'dest_logits'.
    batch : dict
        From VoyageDataset.
    cluster_centers_xy : optional Tensor [n_clusters, 2]
        Reserved for future use (absolute-anchor endpoint loss). Currently
        unused — the endpoint loss anchors against the true decoder
        endpoint in relative coords (see `_endpoint_xy_for_voyage`).
    w_traj, w_dest, w_endpoint : float
        Component weights.

    Returns
    -------
    total : scalar Tensor
    components : dict with float values for each loss term.
    """
    pred = out["pred_trajectory"]            # [B, D, n_input]
    tgt = batch["decoder_target"]            # [B, D, n_input]

    # ---- defensive NaN/Inf scrub before any loss math ------------------
    # We don't want one bad sample to NaN out the entire batch's gradient.
    # nan_to_num is autograd-friendly. posinf/neginf bounds are generous
    # (1e4 km is well beyond any real voyage); subsequent clamps tighten.
    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    tgt = torch.nan_to_num(tgt, nan=0.0, posinf=1e4, neginf=-1e4)

    # ---- trajectory loss: Haversine NM on (y, x) only ------------------
    # Spatial term: per-step great-circle distance in NM, then mean over
    # steps and batch. Typical Arctic voyages produce 0-100 NM per-step
    # errors early in training -> O(10) loss.
    #
    # We DROPPED the auxiliary MSE on speed/sin_cog/cos_cog. With the raw
    # SOG channel in 0..30 kn its MSE could reach ~900 per element which
    # (summed × steps × batch × x5 weight) drove `traj_loss` into the
    # 10K-1M range and dominated the spatial signal. Speed/heading errors
    # propagate naturally through future *position* predictions, so the
    # Haversine term on (y, x) is sufficient supervision.
    dist_nm = _haversine_nm_from_yx(pred[..., :2], tgt[..., :2])  # [B, D]
    traj_loss = dist_nm.mean()

    # ---- destination CE (mask out UNK / -1) ----------------------------
    # Vectorised masked CE via ``ignore_index`` — avoids the host-side
    # ``keep.any()`` sync that the old "if keep.any(): ..." branch needed.
    dest_logits = out["dest_logits"]          # [B, n_clusters]
    dest_id = batch["destination_id"]         # [B] long, may contain -1
    keep = dest_id >= 0
    n_dest_classes = dest_logits.shape[-1]
    _IGNORE = -100
    safe_dest_id = torch.where(
        (dest_id >= 0) & (dest_id < n_dest_classes),
        dest_id,
        torch.full_like(dest_id, _IGNORE),
    )
    dest_loss = F.cross_entropy(
        dest_logits, safe_dest_id, ignore_index=_IGNORE,
    )
    # When every sample is ignored CE returns NaN — clamp to zero so the
    # batch doesn't poison the running mean.
    dest_loss = torch.where(
        torch.isfinite(dest_loss), dest_loss, torch.zeros_like(dest_loss),
    )

    # ---- endpoint anchor loss (also in NM) -----------------------------
    # _endpoint_xy_for_voyage always returns valid=ones for the current
    # baseline (it just uses decoder_target[:, -1, :2]), so the previous
    # ``if valid.any(): ...`` branch always took the True path AND forced
    # a host sync. We drop the branch and compute on the whole batch.
    pred_end_yx = pred[:, -1, :2]             # [B, 2]
    true_end_yx, valid = _endpoint_xy_for_voyage(batch, cluster_centers_xy)
    true_end_yx = torch.nan_to_num(
        true_end_yx, nan=0.0, posinf=1e4, neginf=-1e4
    )
    valid_f = valid.to(pred.dtype)            # [B]
    denom = valid_f.sum().clamp_min(1.0)
    endpoint_per_sample = _haversine_nm_from_yx(pred_end_yx, true_end_yx)
    endpoint_loss = (endpoint_per_sample * valid_f).sum() / denom

    # ---- optional ice MSE (only when n_input_features >= 6) ------------
    # Sea-ice concentration is in [0, 1], so MSE here is naturally
    # O(0.01-0.1). w_ice default 0.1 prevents it from drowning the spatial
    # haversine signal. When the model is 5-channel (no ice) the term is
    # zero and adds nothing to the total.
    if pred.shape[-1] >= 6 and tgt.shape[-1] >= 6:
        ice_loss = F.mse_loss(pred[..., 5], tgt[..., 5])
    else:
        ice_loss = torch.zeros((), device=pred.device)

    total = (
        w_traj * traj_loss
        + w_dest * dest_loss
        + w_endpoint * endpoint_loss
        + w_ice * ice_loss
    )
    # Return tensors (detached) so the caller can accumulate them on the
    # GPU without forcing a per-step sync. Converting to Python floats here
    # called .item() on every component on every step and was the single
    # biggest contributor to inter-batch CPU stalls. The caller is expected
    # to do .item() (or .cpu()) at logging time only.
    components = {
        "loss": total.detach(),
        "traj_loss": traj_loss.detach(),
        "dest_loss": dest_loss.detach(),
        "endpoint_loss": endpoint_loss.detach(),
        "ice_loss": ice_loss.detach(),
        "n_dest_samples": keep.sum().detach(),
    }
    return total, components


# ---- param counting -------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
