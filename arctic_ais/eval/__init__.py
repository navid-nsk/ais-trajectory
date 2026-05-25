"""Evaluation harnesses for the trained trajectory models.

Public modules
--------------
``stratified``
    Vessel-type (NTYPE) stratified evaluation. Produces per-class ADE/FDE
    at multiple horizons + destination top-k, plus a bar chart and a
    markdown summary. Drop-in for any DestSeq2SeqGRU checkpoint produced
    by ``arctic_ais.models.dest_seq2seq_gru.train``.

``per_class_train``
    Launcher that emits the per-class training commands (one run per
    top-K NTYPE class). Does NOT actually train — only prints commands.
"""
from __future__ import annotations
