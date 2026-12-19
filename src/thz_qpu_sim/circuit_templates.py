"""Sample audited gate-level templates without a runtime compiler dependency."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import SystemConfig

CATALOG_PATH = Path(__file__).with_name("data") / "circuit_templates_matched_v1.json"


@lru_cache(maxsize=2)
def load_catalog(mode: str = "template_matched_v1") -> dict:
    if mode != "template_matched_v1":
        raise ValueError(f"Unsupported circuit catalog mode: {mode}")
    path = CATALOG_PATH
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["schema_version"] != 1 or catalog["generator"] != mode:
        raise ValueError("Unsupported circuit template catalog")
    encoded = json.dumps(catalog["records"], sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != catalog["records_sha256"]:
        raise ValueError("Circuit template catalog checksum mismatch; rebuild it explicitly")
    return catalog


@lru_cache(maxsize=128)
def _eligible_records(
    kind: str, is_loop: bool, max_width: int, max_depth: int, mode: str = "template_matched_v1"
) -> tuple:
    family = {
        "vqe": "vqe_hea",
        "qaoa": "qaoa_maxcut",
        "qml": "qml_reupload",
        "sampling": "sampling_qcbm" if is_loop else "sampling_random",
    }[kind]
    groups = {}
    for record in load_catalog(mode)["records"]:
        if (
            record["family"] == family
            and record["n_qubits"] <= max_width
            and record["depth"] <= max_depth
            and record.get("sampling_weight", 1.0) > 0
        ):
            groups.setdefault(record["n_qubits"], []).append(record)
    if not groups:
        raise ValueError(f"No {family} templates fit width <= {max_width}, depth <= {max_depth}")
    return tuple(tuple(groups[n]) for n in sorted(groups))


def sample_template(cfg: SystemConfig, rng: np.random.Generator, kind: str, is_loop: bool) -> dict:
    mode = cfg.circuit_profile_mode
    groups = _eligible_records(kind, is_loop, cfg.circuit_max_n_qubits, cfg.circuit_max_depth, mode)
    group = groups[int(rng.integers(len(groups)))]
    weights = np.array([record["sampling_weight"] for record in group], dtype=float)
    weights /= weights.sum()
    return group[int(rng.choice(len(group), p=weights))].copy()
