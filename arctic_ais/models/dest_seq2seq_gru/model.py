"""Destination-guided cascaded BiGRU seq2seq trajectory predictor.

Reference
---------
Sun et al. 2026, "Learning to Predict Trajectories with Destinations
from Massive Vessel Data", Maritime Transport Research.

Architecture (high level)
-------------------------
    encoder (BiGRU)                ->  enc_summary  +  per-step outputs
        + static-feature MLP       ->  static_emb
        + destination head (MLP)   ->  dest_logits  -> [during train: true_id;
                                                       during infer: argmax]
        + destination embedding    ->  dest_emb
    decoder (unidirectional GRU)   <-  h0 = proj([enc_summary, static_emb, dest_emb])
        step input  = prev_step_5d (+ decoder_dt scalar) (+ tiled dest_emb)
        step output = next (y_km, x_km, sog_kn, sin_cog, cos_cog)

Loss (three terms, configurable weights):

    L_traj = mean Haversine NM between pred and true (y_km, x_km), per step
           + MSE(pred_trajectory[..., 2], true_sog)           # knots
           + circular-COG loss on sin/cos channels
    L_dest = cross_entropy(dest_logits, destination_id), masking -1
    L_tal  = mean Haversine NM between decoder endpoint and the true
             destination's cluster center (both in the local-km frame)
             (Trajectory Alignment Loss; only over labeled samples)

    L = w_traj * L_traj  +  w_dest * L_dest  +  w_tal * L_tal
        defaults: (1.0, 0.5, 0.3)

The trajectory loss is in nautical miles (naturally O(1-100) for Arctic
voyages), which keeps the loss magnitude safe for fp16 mixed precision and
gives a directly-interpretable training signal.

Coordinate frame
----------------
The dataset's default ``normalize='relative_to_start'`` returns
(y_km_north, x_km_east) from each voyage's first encoder point. The model
operates entirely in this local frame. Cluster centers therefore need to be
projected into the same local frame at every forward pass — we do that by
storing each cluster's (lat, lon) center as a buffer and re-projecting it
on the fly with the per-sample (lat0, lon0). Because the dataset does not
expose (lat0, lon0) directly (it only returns the relative km tensors),
the trainer derives (lat0, lon0) from the un-normalised voyage start in
the dataset before calling ``compute_loss``. See ``train.py``.

If the model is run on data normalised with ``world_scaled`` instead, the
TAL is skipped (set ``w_tal=0``).

Sea-ice extension
-----------------
When ``n_input_features=6`` the encoder/decoder consume an additional
per-step channel: sea ice concentration in [0, 1] (0 = open water, 1 =
fully ice-covered, 0 = land/missing after dataset-level NaN-fill). The
decoder also predicts the future ice trajectory; in autoregressive
decoding the model consumes its own prediction at the next step. The
``compute_loss`` trajectory term gains an ``ice_mse`` component weighted
by ``ice_weight`` (default 0.1) so the spatial xy haversine signal still
dominates. Pair this with ``VoyageDataset(include_ice=True)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def build_cluster_centers_xy(
    cluster_df,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Pack cluster centers into a Tensor [n_clusters, 2] of (lat_deg, lon_deg).

    The caller can then either (a) register it as a buffer and project per
    batch in compute_loss, or (b) pre-project once if all training is in
    a world-fixed frame. This helper just packs the data — no projection.

    cluster_df : polars.DataFrame loaded by common.destinations.load_clusters()
        with columns ['cluster_id', 'center_lat', 'center_lon'].
    """
    import numpy as np

    # The clusters.parquet table is sorted by descending n_voyages, so
    # cluster_id and row index are NOT the same. Build an index by cluster_id.
    n = int(cluster_df["cluster_id"].max() + 1) if cluster_df.height > 0 else 0
    centers = np.zeros((max(n, 1), 2), dtype=np.float32)
    cids = cluster_df["cluster_id"].to_numpy().astype(int)
    lats = cluster_df["center_lat"].to_numpy().astype("float32")
    lons = cluster_df["center_lon"].to_numpy().astype("float32")
    for cid, lat, lon in zip(cids, lats, lons):
        if 0 <= cid < n:
            centers[cid, 0] = lat
            centers[cid, 1] = lon
    t = torch.from_numpy(centers)
    if device is not None:
        t = t.to(device)
    return t


def _project_centers_to_local_km(
    centers_latlon: torch.Tensor,  # [K, 2]
    lat0: torch.Tensor,            # [B]
    lon0: torch.Tensor,            # [B]
) -> torch.Tensor:
    """Project cluster (lat, lon) centers into each sample's local km frame.

    Equirectangular (small-displacement) approximation that matches what
    the dataset uses to build encoder_input / decoder_target:
        y_km = (lat - lat0) * 111
        x_km = (lon - lon0) * 111 * cos(lat0)

    Returns Tensor [B, K, 2] of (y_km, x_km).
    """
    # [B, 1] and [1, K]
    lat = centers_latlon[None, :, 0]      # [1, K]
    lon = centers_latlon[None, :, 1]      # [1, K]
    lat0_b = lat0[:, None]                # [B, 1]
    lon0_b = lon0[:, None]                # [B, 1]
    cos_lat0 = torch.cos(torch.deg2rad(lat0_b))
    y_km = (lat - lat0_b) * 111.0
    x_km = (lon - lon0_b) * 111.0 * cos_lat0
    return torch.stack([y_km, x_km], dim=-1)   # [B, K, 2]


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------

class StaticEncoder(nn.Module):
    """Embed the [ntype_id_as_float, ...7 floats] static vector into a vector.

    Element 0 is cast to long and looked up in an ``Embedding(ntype_vocab_size,
    ntype_emb_dim)``. The remaining 7 floats are concatenated and projected
    by a small MLP to ``static_dim``.

    If ``use_static=False`` you should not even build this module — its
    output is fed nowhere by the parent.
    """

    def __init__(
        self,
        n_static_features: int = 8,
        ntype_vocab_size: int = 20,
        ntype_emb_dim: int = 16,
        static_dim: int = 64,
    ):
        super().__init__()
        self.n_static_features = n_static_features
        self.ntype_vocab_size = ntype_vocab_size
        self.ntype_emb = nn.Embedding(ntype_vocab_size, ntype_emb_dim)
        n_floats = n_static_features - 1
        # LayerNorm over the raw float features tames their wildly different
        # scales (length in metres, GT in tonnes, year-built, etc.) so the
        # downstream Linear sees a well-conditioned input.
        self.float_norm = nn.LayerNorm(n_floats)
        self.mlp = nn.Sequential(
            nn.Linear(n_floats + ntype_emb_dim, static_dim),
            nn.GELU(),
            nn.Linear(static_dim, static_dim),
        )
        self.out_dim = static_dim

    def forward(self, static: torch.Tensor) -> torch.Tensor:
        """static : [B, n_static_features] -> [B, static_dim]."""
        ntype_ids = static[:, 0].clamp(min=0).long()
        # Out-of-vocab safety: if NTYPE_VOCAB grows past the embedding size,
        # clip to <UNK>=0 rather than crashing. Vectorised (no .any() sync,
        # no in-place mutation) — torch.where compiles cleanly.
        ntype_ids = torch.where(
            ntype_ids < self.ntype_vocab_size,
            ntype_ids,
            torch.zeros_like(ntype_ids),
        )
        ntype_e = self.ntype_emb(ntype_ids)              # [B, ntype_emb_dim]
        floats = static[:, 1:]                            # [B, 7]
        # Sanitise NaN/Inf (rare bad static rows) then LayerNorm to a stable
        # distribution before mixing with the ntype embedding.
        floats = torch.nan_to_num(floats, nan=0.0, posinf=0.0, neginf=0.0)
        floats = self.float_norm(floats)
        return self.mlp(torch.cat([floats, ntype_e], dim=-1))  # [B, static_dim]


class DestinationHead(nn.Module):
    """Cluster classifier on top of [enc_summary, static_emb].

    Two-layer MLP -> logits over (n_clusters + 1); the last index is the
    UNK token, present so the decoder's destination embedding always has a
    valid entry for cluster_id == -1 inputs even when the head is being
    trained only on labeled rows.
    """

    def __init__(self, in_dim: int, n_clusters: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_clusters = n_clusters
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_clusters),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ---------------------------------------------------------------------------
# main model
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Plain-data config — mirrors DestSeq2SeqGRU.__init__ kwargs.

    Stored on the model so training can ``torch.save({'state_dict': ..., 'cfg': cfg})``.
    """
    n_input_features: int = 5
    n_static_features: int = 8
    n_clusters: int = 594
    enc_hidden: int = 256
    dec_hidden: int = 512
    enc_layers: int = 2
    dec_layers: int = 2
    dropout: float = 0.1
    dest_emb_dim: int = 64
    static_dim: int = 64
    ntype_vocab_size: int = 20
    ntype_emb_dim: int = 16
    teacher_forcing_p: float = 0.5
    use_dest_conditioning: bool = True
    use_static: bool = True
    use_dt_channel: bool = True
    use_destination_head: bool = True
    # Loss weights are kept here too so they round-trip with the checkpoint.
    w_traj: float = 1.0
    w_dest: float = 0.5
    w_tal: float = 0.3


class DestSeq2SeqGRU(nn.Module):
    """Destination-guided cascaded BiGRU seq2seq.

    Shapes (B = batch, T_e = encoder_len=12, T_d = decoder_len=72):

        encoder_input  : [B, T_e, 5]
        encoder_dt     : [B, T_e]          (optional 6th channel)
        decoder_dt     : [B, T_d]          (optional 6th channel for decoder)
        static         : [B, 8]
        destination_id : [B] int64 (-1 = UNK)

        forward(batch, use_true_destination=True) returns:
            'pred_trajectory' : [B, T_d, 5]
            'dest_logits'     : [B, n_clusters]
            'selected_dest_id': [B] (true if use_true_destination else argmax;
                                     -1 entries are remapped to UNK index)
    """

    def __init__(
        self,
        n_input_features: int = 5,
        n_static_features: int = 8,
        n_clusters: int = 594,
        enc_hidden: int = 256,
        dec_hidden: int = 512,
        enc_layers: int = 2,
        dec_layers: int = 2,
        dropout: float = 0.1,
        dest_emb_dim: int = 64,
        static_dim: int = 64,
        ntype_vocab_size: int = 20,
        ntype_emb_dim: int = 16,
        teacher_forcing_p: float = 0.5,
        use_dest_conditioning: bool = True,
        use_static: bool = True,
        use_dt_channel: bool = True,
        use_destination_head: bool = True,
        # Loss weights (stored for round-tripping; the *active* weights at
        # training time are read from compute_loss kwargs).
        w_traj: float = 1.0,
        w_dest: float = 0.5,
        w_tal: float = 0.3,
    ):
        super().__init__()
        self.cfg = ModelConfig(
            n_input_features=n_input_features,
            n_static_features=n_static_features,
            n_clusters=n_clusters,
            enc_hidden=enc_hidden,
            dec_hidden=dec_hidden,
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            dropout=dropout,
            dest_emb_dim=dest_emb_dim,
            static_dim=static_dim,
            ntype_vocab_size=ntype_vocab_size,
            ntype_emb_dim=ntype_emb_dim,
            teacher_forcing_p=teacher_forcing_p,
            use_dest_conditioning=use_dest_conditioning,
            use_static=use_static,
            use_dt_channel=use_dt_channel,
            use_destination_head=use_destination_head,
            w_traj=w_traj,
            w_dest=w_dest,
            w_tal=w_tal,
        )

        # ---- encoder ------------------------------------------------------
        enc_in = n_input_features + (1 if use_dt_channel else 0)
        self.encoder = nn.GRU(
            input_size=enc_in,
            hidden_size=enc_hidden,
            num_layers=enc_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if enc_layers > 1 else 0.0,
        )
        # The "summary" used by both heads. We take the final hidden state of
        # both directions, concat them, and project through a Linear so all
        # downstream modules see the same width (2*enc_hidden -> 2*enc_hidden).
        self.enc_summary_proj = nn.Linear(2 * enc_hidden, 2 * enc_hidden)
        self.enc_dropout = nn.Dropout(dropout)

        # ---- static encoder ----------------------------------------------
        if use_static:
            self.static_encoder = StaticEncoder(
                n_static_features=n_static_features,
                ntype_vocab_size=ntype_vocab_size,
                ntype_emb_dim=ntype_emb_dim,
                static_dim=static_dim,
            )
            static_out_dim = static_dim
        else:
            self.static_encoder = None
            static_out_dim = 0

        # ---- destination head + embedding --------------------------------
        # Embedding always exists at size (n_clusters + 1) so the UNK index
        # is well-defined. UNK index = n_clusters.
        self.unk_dest_index = n_clusters
        self.dest_emb = nn.Embedding(n_clusters + 1, dest_emb_dim)
        if use_destination_head:
            self.dest_head = DestinationHead(
                in_dim=2 * enc_hidden + static_out_dim,
                n_clusters=n_clusters,
                hidden=2 * enc_hidden,
                dropout=dropout,
            )
        else:
            self.dest_head = None

        # ---- decoder ------------------------------------------------------
        # Decoder hidden init is built by projecting [enc_summary, static, dest_emb]
        # to dec_layers * dec_hidden, then reshaped into the GRU's (L, B, H) format.
        h0_in_dim = 2 * enc_hidden + static_out_dim + (
            dest_emb_dim if use_dest_conditioning else 0
        )
        self.h0_proj = nn.Linear(h0_in_dim, dec_layers * dec_hidden)
        self.h0_act = nn.Tanh()

        dec_step_in = n_input_features + (1 if use_dt_channel else 0) + (
            dest_emb_dim if use_dest_conditioning else 0
        )
        self.decoder = nn.GRU(
            input_size=dec_step_in,
            hidden_size=dec_hidden,
            num_layers=dec_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if dec_layers > 1 else 0.0,
        )
        self.dec_out = nn.Linear(dec_hidden, n_input_features)

        # ---- input normalisation ----------------------------------------
        # VoyageDataset hands us raw, unstandardised features whose
        # magnitudes span several orders of magnitude:
        #     y_km, x_km : ~[-300, 300]   -> scale by 100 -> ~[-3, 3]
        #     sog (kn)   : ~[0, 30]       -> scale by 10  -> ~[0, 3]
        #     sin/cos cog: already in [-1, 1]
        #     ice_conc   : already in [0, 1]   (only present when n_input_features==6)
        # Feeding these directly to the GRU caused activations to explode
        # and ~25% of batches to produce non-finite losses. We register a
        # fixed per-channel scale as a buffer (moves with .to(device); not
        # learned; reproducible) and divide every encoder / decoder step
        # input by it before the GRU sees it. The dec_out layer therefore
        # learns to produce values in the *normalised* space; we multiply
        # by the same scale before returning so the trajectory loss
        # (Haversine on raw km) is unchanged.
        scale = torch.ones(n_input_features, dtype=torch.float32)
        if n_input_features >= 2:
            scale[0] = 100.0   # y_km
            scale[1] = 100.0   # x_km
        if n_input_features >= 3:
            scale[2] = 10.0    # sog (knots)
        # sin/cos cog stay at 1.0
        # ice_conc (channel 5, if present) is already in [0, 1] -> scale 1.0
        self.register_buffer("input_scale", scale)
        # dt is in minutes (0..600 for the 6h decoder horizon); /60 yields
        # hours which are O(1-10).
        self.dt_scale = 60.0

        # LayerNorm "belt-and-suspenders" insurance on top of the fixed
        # scaling. Operates on the per-step feature vector before the GRU.
        enc_in_dim = n_input_features + (1 if use_dt_channel else 0)
        self.enc_input_norm = nn.LayerNorm(enc_in_dim)
        # Decoder step input = prev_step_5d (+ dt) (+ dest_emb). We only
        # normalise the *feature* part (5d + optional dt); the dest_emb is
        # already produced by an Embedding and is well-scaled on its own.
        dec_feat_norm_dim = n_input_features + (1 if use_dt_channel else 0)
        self.dec_input_norm = nn.LayerNorm(dec_feat_norm_dim)

        # cache
        self.dec_layers = dec_layers
        self.dec_hidden = dec_hidden
        self.enc_hidden = enc_hidden
        self.n_clusters = n_clusters
        self.n_input_features = n_input_features
        self.use_static = use_static
        self.use_dt_channel = use_dt_channel
        self.use_dest_conditioning = use_dest_conditioning
        self.use_destination_head = use_destination_head
        self.teacher_forcing_p = float(teacher_forcing_p)
        self.dest_emb_dim = dest_emb_dim

    # ------------------------------------------------------------------
    # encoder + heads
    # ------------------------------------------------------------------

    def encode(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        enc_in = batch["encoder_input"]                      # [B, T_e, 5]
        # ---- input normalisation ---------------------------------------
        # Sanitise (NaN/Inf can sneak through for short voyages with no
        # earlier data), divide by the fixed per-channel scale, then layer-
        # norm the concatenated feature vector.
        enc_in = torch.nan_to_num(enc_in, nan=0.0, posinf=0.0, neginf=0.0)
        enc_in = enc_in / self.input_scale                   # broadcasts on last dim
        if self.use_dt_channel:
            dt = batch["encoder_dt"].unsqueeze(-1)           # [B, T_e, 1]
            dt = torch.nan_to_num(dt, nan=0.0, posinf=0.0, neginf=0.0) / self.dt_scale
            enc_in = torch.cat([enc_in, dt], dim=-1)         # [B, T_e, 6]
        enc_in = self.enc_input_norm(enc_in)
        enc_out, h_n = self.encoder(enc_in)                  # h_n: [2*L, B, H]
        # Concat the *final* layer's two directions to get a [B, 2*H] summary.
        # h_n shape is (num_layers*num_directions, B, H); the final-layer
        # forward direction is at index 2*(L-1), backward at 2*(L-1)+1.
        L = self.encoder.num_layers
        fwd = h_n[2 * (L - 1)]                                # [B, H]
        bwd = h_n[2 * (L - 1) + 1]                            # [B, H]
        enc_summary = torch.cat([fwd, bwd], dim=-1)           # [B, 2*H]
        enc_summary = self.enc_dropout(self.enc_summary_proj(enc_summary))

        out = {"enc_summary": enc_summary, "enc_outputs": enc_out}

        if self.use_static and self.static_encoder is not None:
            static_emb = self.static_encoder(batch["static"])  # [B, static_dim]
            out["static_emb"] = static_emb
        else:
            out["static_emb"] = None
        return out

    def predict_destination(
        self, enc_summary: torch.Tensor, static_emb: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Return dest_logits [B, n_clusters], or None if head disabled."""
        if self.dest_head is None:
            return None
        if static_emb is not None:
            x = torch.cat([enc_summary, static_emb], dim=-1)
        else:
            x = enc_summary
        return self.dest_head(x)

    # ------------------------------------------------------------------
    # decoder
    # ------------------------------------------------------------------

    def _build_h0(
        self,
        enc_summary: torch.Tensor,
        static_emb: Optional[torch.Tensor],
        dest_vec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Project [enc_summary, static, dest_emb] -> [dec_layers, B, dec_hidden]."""
        parts = [enc_summary]
        if static_emb is not None:
            parts.append(static_emb)
        if dest_vec is not None:
            parts.append(dest_vec)
        x = torch.cat(parts, dim=-1)                                  # [B, sum]
        h0 = self.h0_act(self.h0_proj(x))                             # [B, L*H]
        B = h0.shape[0]
        h0 = h0.view(B, self.dec_layers, self.dec_hidden).transpose(0, 1).contiguous()
        return h0                                                     # [L, B, H]

    def _decode(
        self,
        batch: dict[str, torch.Tensor],
        h0: torch.Tensor,
        dest_vec: Optional[torch.Tensor],
        dec_target: Optional[torch.Tensor],
        teacher_forcing_p: float,
    ) -> torch.Tensor:
        """Autoregressive decode for dec_len steps.

        Args:
            batch: needs 'encoder_input' (for the first step's prev_step) and
                'decoder_dt' (if use_dt_channel).
            h0: initial hidden state [L, B, dec_hidden].
            dest_vec: [B, dest_emb_dim] or None.
            dec_target: ground-truth [B, T_d, 5] for teacher forcing, or None
                (free-running).
            teacher_forcing_p: probability per step of using true previous
                target instead of predicted previous. 0.0 means fully
                free-running; 1.0 means full teacher forcing.

        Returns: pred_trajectory [B, T_d, 5].
        """
        B = batch["encoder_input"].shape[0]
        # Initial "previous step" = last encoder step, in RAW units (km/kn/
        # sin/cos). We keep prev_step in raw units throughout the loop so
        # teacher forcing (which substitutes raw-unit dec_target rows) and
        # autoregressive feedback are interchangeable. Normalisation happens
        # right before the GRU sees the step.
        prev_step = batch["encoder_input"][:, -1, :]                   # [B, 5]
        prev_step = torch.nan_to_num(prev_step, nan=0.0, posinf=0.0, neginf=0.0)

        dec_dt = None
        if self.use_dt_channel:
            dec_dt = batch["decoder_dt"]                               # [B, T_d]
            dec_dt = torch.nan_to_num(dec_dt, nan=0.0, posinf=0.0, neginf=0.0)
        T_d = dec_dt.shape[1] if dec_dt is not None else dec_target.shape[1]

        outs = []
        h = h0
        for t in range(T_d):
            # ---- normalise the per-step feature vector ----------------
            prev_norm = prev_step / self.input_scale                   # [B, 5]
            step_feat = [prev_norm]
            if self.use_dt_channel:
                step_feat.append(dec_dt[:, t:t + 1] / self.dt_scale)   # [B, 1]
            feat = torch.cat(step_feat, dim=-1)                        # [B, 5 or 6]
            feat = self.dec_input_norm(feat)
            # Concatenate dest embedding (already well-scaled) AFTER LN.
            if dest_vec is not None:
                step_in = torch.cat([feat, dest_vec], dim=-1)          # [B, *]
            else:
                step_in = feat
            step_in = step_in.unsqueeze(1)                             # [B, 1, *]
            step_out, h = self.decoder(step_in, h)                     # [B, 1, H]
            pred_norm = self.dec_out(step_out.squeeze(1))              # [B, 5] (normalised)
            # Un-normalise back to raw units so the trajectory loss (km
            # Haversine) sees the right scale and the next prev_step is
            # comparable to teacher-forced dec_target rows.
            pred = pred_norm * self.input_scale                        # [B, 5]
            outs.append(pred)

            # Decide next "prev_step": true (teacher forcing) or predicted.
            if self.training and dec_target is not None and teacher_forcing_p > 0.0:
                if teacher_forcing_p >= 1.0:
                    prev_step = dec_target[:, t, :]
                else:
                    # Bernoulli per *sample* (not per channel) so different
                    # rows in the batch can take different paths.
                    mask = (torch.rand(B, device=pred.device) < teacher_forcing_p)
                    mask_f = mask.unsqueeze(-1).to(pred.dtype)
                    prev_step = mask_f * dec_target[:, t, :] + (1 - mask_f) * pred
            else:
                prev_step = pred

        return torch.stack(outs, dim=1)                                # [B, T_d, 5]

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_true_destination: bool = True,
        teacher_forcing_p: Optional[float] = None,
    ) -> dict[str, torch.Tensor]:
        """Run the full encoder + destination head + decoder.

        Args:
            batch: a dict of tensors from VoyageDataset (already collated;
                B = batch size).
            use_true_destination: if True (training), the decoder is
                conditioned on batch['destination_id'] (with -1 remapped to
                the UNK embedding index). If False (inference), it is
                conditioned on argmax(dest_logits). When the destination
                head is disabled, ``dest_logits`` is None and the decoder
                receives no dest conditioning.
            teacher_forcing_p: override the module-level teacher_forcing_p
                for this forward pass; None means use self.teacher_forcing_p.
        """
        enc = self.encode(batch)
        enc_summary = enc["enc_summary"]
        static_emb = enc["static_emb"]

        dest_logits = None
        if self.use_destination_head:
            dest_logits = self.predict_destination(enc_summary, static_emb)

        # Pick which destination_id to feed the decoder.
        # (Even when use_dest_conditioning=False, we still emit dest_logits.)
        if self.use_dest_conditioning:
            # No .clone() — torch.where allocates a fresh tensor anyway.
            unk = self.unk_dest_index
            raw_ids = batch["destination_id"]
            true_ids = torch.where(raw_ids < 0,
                                   torch.full_like(raw_ids, unk),
                                   raw_ids)
            if use_true_destination or dest_logits is None:
                selected_ids = true_ids
            else:
                selected_ids = dest_logits.argmax(dim=-1)             # [B]
            dest_vec = self.dest_emb(selected_ids)                    # [B, D]
        else:
            selected_ids = None
            dest_vec = None

        h0 = self._build_h0(enc_summary, static_emb, dest_vec)
        tfp = self.teacher_forcing_p if teacher_forcing_p is None else float(teacher_forcing_p)
        dec_target = batch.get("decoder_target", None)
        pred_traj = self._decode(batch, h0, dest_vec, dec_target, tfp)

        return {
            "pred_trajectory": pred_traj,
            "dest_logits": dest_logits,
            "selected_dest_id": selected_ids,
        }


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------

# Earth radius in nautical miles (matches arctic_ais.models.common.metrics).
_R_NM_LOSS = 3440.065

# Hard clamp on the input target xy (km). Anything past this is almost
# certainly a teleport / bad row that survived filtering; we clamp rather
# than drop so the sample still contributes to the dest/static signal.
_XY_KM_CLAMP = 2000.0


def _haversine_nm_from_local_km(
    y_km_a: torch.Tensor, x_km_a: torch.Tensor,
    y_km_b: torch.Tensor, x_km_b: torch.Tensor,
    lat0: torch.Tensor,
) -> torch.Tensor:
    """Great-circle distance (NM) between two points expressed in the same
    local-km frame anchored at (lat0, lon0).

    We re-derive lat/lon for each point using the same equirectangular
    inverse as ``train._local_km_to_latlon`` (kept in-module so this loss
    has no import-cycle dependency on the trainer). Inputs can have any
    matching shape (e.g. [B, T] or [B]); lat0 is broadcast.

    Computation is done in float32 (autocast-safe) and the result is
    naturally O(1-100 NM) for Arctic voyages, which keeps fp16 happy.
    """
    # Promote to float32 inside autocast — float16 trig is lossy here.
    y_a = y_km_a.float()
    x_a = x_km_a.float()
    y_b = y_km_b.float()
    x_b = x_km_b.float()
    lat0_f = lat0.float()
    # Broadcast lat0 to match the trailing dims of y_a.
    while lat0_f.dim() < y_a.dim():
        lat0_f = lat0_f.unsqueeze(-1)
    cos_lat0 = torch.cos(torch.deg2rad(lat0_f)).clamp_min(1e-3)
    lat_a = lat0_f + y_a / 111.0
    lat_b = lat0_f + y_b / 111.0
    lon_a = (x_a / (111.0 * cos_lat0))  # relative lon offset (deg)
    lon_b = (x_b / (111.0 * cos_lat0))
    lat_a_r = torch.deg2rad(lat_a)
    lat_b_r = torch.deg2rad(lat_b)
    dlat = lat_b_r - lat_a_r
    dlon = torch.deg2rad(lon_b - lon_a)
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat_a_r) * torch.cos(lat_b_r) * torch.sin(dlon / 2) ** 2
    a = torch.clamp(a, 0.0, 1.0)
    return 2.0 * _R_NM_LOSS * torch.asin(torch.sqrt(a))


def _traj_components(
    pred: torch.Tensor,
    true: torch.Tensor,
    lat0: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-channel loss pieces, returned for logging.

    pred, true : [B, T, C]   channels = (y_km, x_km, sog_kn, sin_cog, cos_cog
                                         [, ice_conc])
    lat0       : [B]         per-sample anchor latitude (deg)

    The xy term is the **mean Haversine distance (NM)** between predicted
    and true points — naturally O(1-100) for Arctic voyages. Keys named
    'xy_mse' / 'sog_mse' / 'cog_loss' are preserved for downstream logging
    consumers; 'xy_mse' is now actually mean-NM, not km^2.

    When C >= 6 the ``ice_mse`` key is also populated (MSE on the ice
    channel in its native [0, 1] units, so the term is naturally O(0.01-
    0.1)). When C == 5 the key is still present but holds a zero tensor so
    downstream logging code does not need to special-case the absence.
    """
    xy_nm = _haversine_nm_from_local_km(
        pred[..., 0], pred[..., 1],
        true[..., 0], true[..., 1],
        lat0,
    )                                                   # [B, T]
    xy_loss = xy_nm.mean()

    sog_mse = F.mse_loss(pred[..., 2], true[..., 2])

    # Circular COG loss: instead of MSE on (sin, cos), penalise the angular
    # error directly. cos(theta_pred - theta_true) = sin*sin + cos*cos.
    sin_p, cos_p = pred[..., 3], pred[..., 4]
    sin_t, cos_t = true[..., 3], true[..., 4]
    cos_err = sin_p * sin_t + cos_p * cos_t                # [B, T] in [-1, 1]
    cog_loss = (1.0 - cos_err).mean()

    # Optional ice channel (idx 5). Mean-squared error in normalised [0, 1]
    # space; gives an O(0.01-0.1) term that does not dominate the xy
    # haversine signal when weighted at the default w_ice = 0.1.
    if pred.shape[-1] >= 6:
        ice_mse = F.mse_loss(pred[..., 5], true[..., 5])
    else:
        ice_mse = torch.zeros((), device=pred.device, dtype=pred.dtype)

    return {
        "xy_mse": xy_loss,
        "sog_mse": sog_mse,
        "cog_loss": cog_loss,
        "ice_mse": ice_mse,
    }


def _traj_components_masked(
    pred: torch.Tensor,
    true: torch.Tensor,
    lat0: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Masked variant of ``_traj_components`` for variable-length decoder
    targets (sparsify / reconstruction mode).

    pred, true : [B, T, C]
    lat0       : [B]
    mask       : [B, T] bool — True = real position, False = padding.

    Padded positions are excluded from every per-channel mean reduction
    so a short voyage doesn't pollute the loss with phantom "true=0 vs
    predicted" error. NaN-safe when a sample has zero real positions
    (returns 0 for that sample's contribution).
    """
    m = mask.to(pred.dtype)                                # [B, T]
    denom = m.sum().clamp_min(1.0)

    xy_nm = _haversine_nm_from_local_km(
        pred[..., 0], pred[..., 1],
        true[..., 0], true[..., 1],
        lat0,
    )                                                       # [B, T]
    xy_loss = (xy_nm * m).sum() / denom

    sog_sq = (pred[..., 2] - true[..., 2]) ** 2
    sog_mse = (sog_sq * m).sum() / denom

    sin_p, cos_p = pred[..., 3], pred[..., 4]
    sin_t, cos_t = true[..., 3], true[..., 4]
    cos_err = sin_p * sin_t + cos_p * cos_t
    cog_loss = ((1.0 - cos_err) * m).sum() / denom

    if pred.shape[-1] >= 6:
        ice_sq = (pred[..., 5] - true[..., 5]) ** 2
        ice_mse = (ice_sq * m).sum() / denom
    else:
        ice_mse = torch.zeros((), device=pred.device, dtype=pred.dtype)

    return {
        "xy_mse": xy_loss,
        "sog_mse": sog_mse,
        "cog_loss": cog_loss,
        "ice_mse": ice_mse,
    }


def compute_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    cluster_centers_xy: Optional[torch.Tensor] = None,
    w_traj: float = 1.0,
    w_dest: float = 0.5,
    w_tal: float = 0.3,
    xy_scale_for_loss: float = 1.0,  # retained for back-compat; unused
    sog_weight: float = 0.1,
    cog_weight: float = 0.1,
    ice_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute combined loss = w_traj * L_traj + w_dest * L_dest + w_tal * L_tal.

    The trajectory term is now the mean Haversine distance (NM) between
    predicted and true points (Option A). This is naturally O(1-100) for
    Arctic voyages, which keeps fp16 mixed precision stable AND yields a
    directly-interpretable training signal that mirrors ADE/FDE.

    Args:
        out: dict returned by DestSeq2SeqGRU.forward.
        batch: collated batch dict; must contain 'decoder_target',
            'destination_id', and 'lat0'. For TAL, must also contain
            'cluster_center_xy' with shape [B, 2] giving the *true*
            destination's cluster center already projected into the same
            local-km frame as decoder_target. (The trainer is responsible
            for building these; see train.py.) Alternatively pass
            ``cluster_centers_xy`` as [B, 2] directly.
        w_traj, w_dest, w_tal: scalar weights.
        xy_scale_for_loss: retained as a kwarg for back-compat with old
            config/checkpoint dicts; it is now ignored (Haversine NM is
            already a well-scaled loss).
        sog_weight, cog_weight: relative within-traj weights for SOG and
            COG components (the dominant signal is xy).
        ice_weight: relative within-traj weight for the optional ice
            channel (only contributes when n_input_features >= 6). The
            ice MSE is computed on the normalised [0, 1] field, so it is
            naturally O(0.01-0.1); the default 0.1 keeps it well below
            the xy haversine signal.

    Returns: (total_loss, components_dict)
        components: { 'traj', 'xy_mse', 'sog_mse', 'cog_loss', 'ice_mse',
                       'dest', 'tal', 'total' }
    """
    pred_traj = out["pred_trajectory"]                                 # [B, T, 5]
    dec_target = batch["decoder_target"]                               # [B, T, 5]
    lat0 = batch.get("lat0", None)
    if lat0 is None:
        # Fallback: assume 60N if the caller didn't attach an anchor. The
        # error in cos(lat0) is bounded over Arctic latitudes and the loss
        # is still well-scaled.
        lat0 = torch.full(
            (pred_traj.shape[0],), 60.0,
            device=pred_traj.device, dtype=torch.float32,
        )

    # ---- input sanitisation ----------------------------------------------
    # Always nan_to_num (cheap, no host sync). The old code did
    # ``if isnan(...).any():`` which forced a CPU sync every batch *and*
    # only emitted the warning lazily — we drop the warning and apply the
    # transform unconditionally. The branch was always taken on degenerate
    # batches anyway.
    pred_traj = torch.nan_to_num(
        pred_traj, nan=0.0, posinf=_XY_KM_CLAMP, neginf=-_XY_KM_CLAMP,
    )
    dec_target = torch.nan_to_num(
        dec_target, nan=0.0, posinf=_XY_KM_CLAMP, neginf=-_XY_KM_CLAMP,
    )
    # Clamp pathological target xy (rare teleport-style segments) so they
    # don't blow up the loss. Keep the sample so its dest/static signal is
    # still used. Rebuild the 5-channel target with clamped xy.
    dec_target_xy = dec_target[..., :2].clamp(min=-_XY_KM_CLAMP, max=_XY_KM_CLAMP)
    dec_target = torch.cat([dec_target_xy, dec_target[..., 2:]], dim=-1)

    # In sparsify (reconstruction) mode the decoder length varies per
    # sample, so the collate pads to the batch max and emits a
    # decoder_mask. When present, route through a masked variant of
    # ``_traj_components`` so padded steps don't contribute spurious
    # "true=0 vs predicted" error. Forecast mode (no mask) keeps the
    # baseline unweighted reduction bit-for-bit.
    dec_mask = batch.get("decoder_mask", None)
    if dec_mask is not None:
        comp = _traj_components_masked(pred_traj, dec_target, lat0, dec_mask)
    else:
        comp = _traj_components(pred_traj, dec_target, lat0)
    traj_loss = (
        comp["xy_mse"]
        + sog_weight * comp["sog_mse"]
        + cog_weight * comp["cog_loss"]
        + ice_weight * comp["ice_mse"]
    )

    # ---- destination cross-entropy ----------------------------------------
    # Vectorised masked CE: use the ``ignore_index`` argument so unlabeled
    # samples are dropped from the mean *without* a host-side .any() sync.
    # We substitute -1 -> ignore_idx (a sentinel outside the cluster range)
    # so the masked-out samples never look up a real class.
    dest_logits = out.get("dest_logits", None)
    if dest_logits is None or w_dest == 0.0:
        dest_loss = torch.zeros((), device=pred_traj.device, dtype=traj_loss.dtype)
    else:
        n_classes = dest_logits.shape[-1]
        true_ids = batch["destination_id"].long()
        ignore_idx = -100   # PyTorch's default ignore_index sentinel
        safe_ids = torch.where(
            (true_ids >= 0) & (true_ids < n_classes),
            true_ids,
            torch.full_like(true_ids, ignore_idx),
        )
        dest_loss = F.cross_entropy(
            dest_logits, safe_ids, ignore_index=ignore_idx,
        )
        # When *all* samples are ignored, PyTorch returns NaN; convert to 0.
        dest_loss = torch.where(
            torch.isfinite(dest_loss), dest_loss, torch.zeros_like(dest_loss),
        )

    # ---- trajectory alignment loss (TAL) ---------------------------------
    # Vectorised masked mean: compute Haversine NM on the FULL batch (the
    # cluster center for ignored samples is a no-op since we mask the
    # result), then divide by the count of valid samples. No .any() sync.
    if w_tal == 0.0:
        tal_loss = torch.zeros((), device=pred_traj.device, dtype=traj_loss.dtype)
    else:
        # Endpoint of the *predicted trajectory*, in local-km.
        pred_end_y = pred_traj[:, -1, 0]                                # [B]
        pred_end_x = pred_traj[:, -1, 1]                                # [B]
        # True cluster center in km — supplied via batch['cluster_center_xy']
        # or the kwarg.
        if cluster_centers_xy is not None:
            center_xy = cluster_centers_xy
        else:
            center_xy = batch.get("cluster_center_xy", None)
        if center_xy is None:
            tal_loss = torch.zeros((), device=pred_traj.device, dtype=traj_loss.dtype)
        else:
            true_ids = batch["destination_id"].long()
            keep_mask = (true_ids >= 0).to(pred_traj.dtype)             # [B]
            tal_nm = _haversine_nm_from_local_km(
                pred_end_y, pred_end_x,
                center_xy[:, 0], center_xy[:, 1],
                lat0,
            )                                                            # [B]
            # Weighted mean: sum(d * keep) / max(sum(keep), 1).
            denom = keep_mask.sum().clamp_min(1.0)
            tal_loss = (tal_nm * keep_mask).sum() / denom

    total = w_traj * traj_loss + w_dest * dest_loss + w_tal * tal_loss

    components = {
        "traj": traj_loss.detach(),
        "xy_mse": comp["xy_mse"].detach(),
        "sog_mse": comp["sog_mse"].detach(),
        "cog_loss": comp["cog_loss"].detach(),
        "ice_mse": comp["ice_mse"].detach(),
        "dest": dest_loss.detach(),
        "tal": tal_loss.detach(),
        "total": total.detach(),
    }
    return total, components


# ---------------------------------------------------------------------------
# parameter count (handy for the report; cheap to compute)
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
