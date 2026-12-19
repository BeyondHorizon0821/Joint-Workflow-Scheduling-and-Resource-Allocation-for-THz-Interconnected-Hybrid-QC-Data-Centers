from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import SystemConfig


@dataclass
class ChannelSnapshot:
    snr_db: np.ndarray  # shape [n_qpu, n_subbands]
    snr_lin: np.ndarray
    rates_bps: np.ndarray
    blockage: np.ndarray  # shape [n_qpu]
    fading_db: np.ndarray  # shape [n_qpu]


class THzChannel:
    def __init__(self, cfg: SystemConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.blockage = np.zeros(cfg.n_qpu, dtype=np.int8)
        self.fading_db = np.zeros(cfg.n_qpu, dtype=float)

    def _update_blockage(self) -> None:
        for i in range(self.cfg.n_qpu):
            if self.blockage[i] == 0:
                if self.rng.random() < self.cfg.p01:
                    self.blockage[i] = 1
            else:
                if self.rng.random() < self.cfg.p10:
                    self.blockage[i] = 0

    def _update_fading(self) -> None:
        innovation_std = self.cfg.fading_sigma_db * math.sqrt(1.0 - self.cfg.fading_rho**2)
        eps = self.rng.normal(0.0, innovation_std, size=self.cfg.n_qpu)
        self.fading_db = self.cfg.fading_rho * self.fading_db + eps

    def sample(self) -> ChannelSnapshot:
        self._update_blockage()
        self._update_fading()

        snr_db = np.zeros((self.cfg.n_qpu, self.cfg.n_subbands), dtype=float)
        snr_lin = np.zeros_like(snr_db)
        rates_bps = np.zeros_like(snr_db)

        for i in range(self.cfg.n_qpu):
            d_i = float(self.cfg.qpu_distances_m[i])
            blockage_penalty = self.cfg.blockage_loss_db * float(self.blockage[i])
            for m in range(self.cfg.n_subbands):
                gamma_ref = float(self.cfg.gamma_ref_db_per_subband[m])
                absorption = float(self.cfg.absorption_db_per_m_per_subband[m])
                value_db = (
                    gamma_ref
                    - 10.0 * self.cfg.pathloss_alpha * math.log10(d_i)
                    - absorption * d_i
                    - blockage_penalty
                    + self.fading_db[i]
                )
                snr_db[i, m] = value_db
                lin = max(self.cfg.min_snr_linear, 10.0 ** (value_db / 10.0))
                snr_lin[i, m] = lin
                rates_bps[i, m] = self.cfg.subband_width_hz * math.log2(1.0 + lin)

        return ChannelSnapshot(
            snr_db=snr_db,
            snr_lin=snr_lin,
            rates_bps=rates_bps,
            blockage=self.blockage.copy(),
            fading_db=self.fading_db.copy(),
        )
