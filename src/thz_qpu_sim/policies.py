"""Spread scheduling with task-specific reference shot counts."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .action import SchedulerAction
from .config import SystemConfig
from .workflow import Stage


class SpreadReferenceStopPolicy:
    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def _base_action(self) -> SchedulerAction:
        return SchedulerAction.empty(self.cfg.n_qpu, self.cfg.n_subbands)

    def _active_tx_candidates(self, obs: Dict) -> List[int]:
        out: List[int] = []
        for i, q in enumerate(obs["qpu_states"]):
            if q["stage"] in {Stage.FWD_TX.value, Stage.RET_TX.value}:
                out.append(i)
        return out

    def _fill_stop_when_eligible(
        self, action: SchedulerAction, obs: Dict, shots_idx: Optional[int] = None
    ) -> None:
        for i, q in enumerate(obs["qpu_states"]):
            if q["stage"] != Stage.DECISION.value:
                action.u_stop[i] = -1
                action.shots_idx[i] = -1
                continue
            action.u_stop[i] = 1 if q["eligible_to_stop"] else 0
            action.shots_idx[i] = self._reference_shots_idx(q) if shots_idx is None else shots_idx

    def _reference_shots_for_q_state(self, q: Dict) -> int:
        value = int(q.get("reference_shots") or self.cfg.reference_shots)
        try:
            self.cfg.shots_idx_for_value(value)
        except ValueError:
            return self.cfg.reference_shots
        return value

    def _reference_shots_idx(self, q: Dict) -> int:
        return self.cfg.shots_idx_for_value(self._reference_shots_for_q_state(q))

    def _fill_power_shares(self, action: SchedulerAction) -> None:
        forward_active = np.sum(action.x_f, axis=1) > 0
        return_active = np.sum(action.x_r, axis=1) > 0
        if np.any(forward_active):
            action.power_share_f[forward_active] = 1.0 / float(np.count_nonzero(forward_active))
        if np.any(return_active):
            action.power_share_r[return_active] = 1.0 / float(np.count_nonzero(return_active))

    def _assign_subband(
        self, action: SchedulerAction, q_state: Dict, qpu_id: int, subband: int
    ) -> None:
        if q_state["stage"] == Stage.FWD_TX.value:
            action.x_f[qpu_id, subband] = 1
        elif q_state["stage"] == Stage.RET_TX.value:
            action.x_r[qpu_id, subband] = 1

    def act(self, obs: Dict) -> SchedulerAction:
        action = self._base_action()
        candidates = self._active_tx_candidates(obs)
        if candidates:
            ordered = sorted(candidates)
            for m in range(self.cfg.n_subbands):
                i = ordered[m % len(ordered)]
                self._assign_subband(action, obs["qpu_states"][i], i, m)
        self._fill_stop_when_eligible(action, obs)
        self._fill_power_shares(action)
        return action
