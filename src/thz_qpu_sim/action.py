from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SchedulerAction:
    x_f: np.ndarray  # shape [n_qpu, n_subbands]
    x_r: np.ndarray  # shape [n_qpu, n_subbands]
    u_stop: np.ndarray  # shape [n_qpu], values: 1 stop, 0 continue, -1 null
    shots_idx: np.ndarray  # shape [n_qpu], index into cfg.shots_choices, -1 null
    power_share_f: np.ndarray  # shape [n_qpu], nonnegative shares before env-side masking
    power_share_r: np.ndarray  # shape [n_qpu], nonnegative shares before env-side masking

    @classmethod
    def empty(cls, n_qpu: int, n_subbands: int) -> "SchedulerAction":
        return cls(
            x_f=np.zeros((n_qpu, n_subbands), dtype=np.int8),
            x_r=np.zeros((n_qpu, n_subbands), dtype=np.int8),
            u_stop=np.full(n_qpu, -1, dtype=np.int8),
            shots_idx=np.full(n_qpu, -1, dtype=np.int16),
            power_share_f=np.zeros(n_qpu, dtype=np.float32),
            power_share_r=np.zeros(n_qpu, dtype=np.float32),
        )

    def copy(self) -> "SchedulerAction":
        return SchedulerAction(
            self.x_f.copy(),
            self.x_r.copy(),
            self.u_stop.copy(),
            self.shots_idx.copy(),
            self.power_share_f.copy(),
            self.power_share_r.copy(),
        )
