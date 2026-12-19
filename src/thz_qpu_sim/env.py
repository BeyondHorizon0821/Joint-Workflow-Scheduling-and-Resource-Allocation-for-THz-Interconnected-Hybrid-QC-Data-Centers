from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .action import SchedulerAction
from .channel import ChannelSnapshot, THzChannel
from .config import SystemConfig
from .metrics import MetricsRecorder
from .workflow import (
    QPUState,
    Stage,
    WorkflowFactory,
    load_round_into_qpu_state,
)


@dataclass
class StepResult:
    reward: float
    done: bool
    info: Dict


class MultiQPUEnv:
    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        self._initialize_random_streams()
        self.metrics = MetricsRecorder()
        self.t = 0
        self.qpus: List[QPUState] = [QPUState(qpu_id=i) for i in range(cfg.n_qpu)]
        self.channel_snapshot: Optional[ChannelSnapshot] = None
        self.reset()

    def reset(self) -> Dict:
        self._initialize_random_streams()
        self.metrics = MetricsRecorder()
        self.t = 0
        self.qpus = [QPUState(qpu_id=i) for i in range(self.cfg.n_qpu)]
        for qpu in self.qpus:
            qpu.pending_release_next_slot = True
        self._release_new_workflows(now_s=0.0)
        self.channel_snapshot = self.channel.sample()
        self.metrics.record_channel_snapshot(self.channel_snapshot)
        return self.observe()

    def _initialize_random_streams(self) -> None:
        seed_sequence = np.random.SeedSequence(self.cfg.seed)
        streams = seed_sequence.spawn(2 + self.cfg.n_qpu)
        self.rng = np.random.default_rng(streams[0])
        self.channel = THzChannel(self.cfg, np.random.default_rng(streams[1]))
        self.workflow_factories = [
            WorkflowFactory(self.cfg, np.random.default_rng(streams[2 + qpu_id]))
            for qpu_id in range(self.cfg.n_qpu)
        ]
        # Expose this generator for external diagnostics. Environment
        # workflow generation and updates use the QPU-specific factories.
        self.factory = self.workflow_factories[0]

    @property
    def now_s(self) -> float:
        return self.t * self.cfg.dt

    def _slot_end_s(self) -> float:
        return (self.t + 1) * self.cfg.dt

    def _release_new_workflows(self, now_s: float) -> None:
        for qpu in self.qpus:
            if qpu.pending_release_next_slot and qpu.workflow is None and qpu.stage == Stage.IDLE:
                qpu.workflow_counter += 1
                factory = self.workflow_factories[qpu.qpu_id]
                qpu.workflow = factory.new_workflow(
                    qpu_id=qpu.qpu_id, workflow_counter=qpu.workflow_counter
                )
                self.metrics.record_workflow_release(qpu.workflow)
                qpu.pending_release_next_slot = False
                if qpu.workflow.is_loop:
                    qpu.stage = Stage.DECISION
                    qpu.awaiting_initial_shots = True
                    qpu.eligible_to_stop = False
                    qpu.latest_round_reward = 0.0
                    qpu.latest_round_progress = 0.0
                    qpu.latest_round_metrics = {}
                    qpu.timing.clear_for_new_round()
                else:
                    load_round_into_qpu_state(qpu, now_s=now_s)

    def _sanitize_action(self, action: SchedulerAction) -> SchedulerAction:
        clean = SchedulerAction.empty(self.cfg.n_qpu, self.cfg.n_subbands)
        if action.x_f.shape != (self.cfg.n_qpu, self.cfg.n_subbands):
            raise ValueError("x_f has wrong shape")
        if action.x_r.shape != (self.cfg.n_qpu, self.cfg.n_subbands):
            raise ValueError("x_r has wrong shape")
        if action.u_stop.shape != (self.cfg.n_qpu,):
            raise ValueError("u_stop has wrong shape")
        if action.shots_idx.shape != (self.cfg.n_qpu,):
            raise ValueError("shots_idx has wrong shape")
        if action.power_share_f.shape != (self.cfg.n_qpu,):
            raise ValueError("power_share_f has wrong shape")
        if action.power_share_r.shape != (self.cfg.n_qpu,):
            raise ValueError("power_share_r has wrong shape")

        for m in range(self.cfg.n_subbands):
            candidates = []
            for i, qpu in enumerate(self.qpus):
                wants_f = (qpu.stage == Stage.FWD_TX) and (int(action.x_f[i, m]) == 1)
                wants_r = (qpu.stage == Stage.RET_TX) and (int(action.x_r[i, m]) == 1)

                # 同一 QPU 同一子带若同时申请前向和回传，保留与当前 stage 一致的那个；
                # 这里实际上 stage 已经保证不会两者同时为真。
                if wants_f:
                    candidates.append((i, "f"))
                elif wants_r:
                    candidates.append((i, "r"))

            if len(candidates) == 1:
                i, direction = candidates[0]
            elif len(candidates) > 1:
                idx = int(self.rng.integers(len(candidates)))
                i, direction = candidates[idx]
            else:
                continue

            if direction == "f":
                clean.x_f[i, m] = 1
            else:
                clean.x_r[i, m] = 1

        for i, qpu in enumerate(self.qpus):
            u = int(action.u_stop[i])
            if qpu.stage == Stage.DECISION:
                clean.u_stop[i] = u if u in {-1, 0, 1} else 0
                if clean.u_stop[i] == -1:
                    clean.u_stop[i] = 0
                shots_idx = int(action.shots_idx[i])
                if (
                    qpu.workflow is not None
                    and qpu.workflow.is_loop
                    and self.cfg.adaptive_loop_shots
                ):
                    if 0 <= shots_idx < len(self.cfg.shots_choices):
                        clean.shots_idx[i] = shots_idx
                    else:
                        clean.shots_idx[i] = self.cfg.reference_shots_idx
                else:
                    clean.shots_idx[i] = -1
            else:
                clean.u_stop[i] = -1
                clean.shots_idx[i] = -1

        clean.power_share_f = self._sanitize_power_shares(action.power_share_f, clean.x_f)
        clean.power_share_r = self._sanitize_power_shares(action.power_share_r, clean.x_r)
        return clean

    def _sanitize_power_shares(self, raw_shares: np.ndarray, assignment: np.ndarray) -> np.ndarray:
        shares = np.asarray(raw_shares, dtype=np.float64).copy()
        shares = np.nan_to_num(shares, nan=0.0, posinf=0.0, neginf=0.0)
        shares = np.maximum(shares, 0.0)
        active = np.sum(assignment, axis=1) > 0
        if not np.any(active):
            return np.zeros(self.cfg.n_qpu, dtype=np.float32)
        shares[~active] = 0.0
        total = float(np.sum(shares))
        if total <= 0.0:
            shares[active] = 1.0 / float(np.count_nonzero(active))
        else:
            shares /= total
        return shares.astype(np.float32)

    def _time_metrics_for_qpu(self, qpu: QPUState) -> Dict[str, float]:
        if qpu.workflow is None:
            return {
                "t_f": 0.0,
                "t_r": 0.0,
                "t_round": 0.0,
                "lateness_r": 0.0,
                "lateness_round": 0.0,
                "violated_r": False,
                "violated_round": False,
            }
        spec = qpu.workflow.current_round
        t_f = 0.0
        if qpu.timing.t_f_start is not None and qpu.timing.t_f_fin is not None:
            t_f = qpu.timing.t_f_fin - qpu.timing.t_f_start
        t_r = 0.0
        if qpu.timing.t_r_ready is not None and qpu.timing.t_r_fin is not None:
            t_r = qpu.timing.t_r_fin - qpu.timing.t_r_ready
        t_round = 0.0
        if qpu.timing.t_pre_start is not None and qpu.timing.t_post_fin is not None:
            t_round = qpu.timing.t_post_fin - qpu.timing.t_pre_start
        r_deadline = spec.return_deadline_slots * self.cfg.dt
        round_deadline = spec.round_deadline_slots * self.cfg.dt
        lateness_r = max(0.0, t_r - r_deadline)
        lateness_round = max(0.0, t_round - round_deadline)
        return {
            "t_f": t_f,
            "t_r": t_r,
            "t_round": t_round,
            "lateness_r": lateness_r,
            "lateness_round": lateness_round,
            "violated_r": lateness_r > 0.0,
            "violated_round": lateness_round > 0.0,
        }

    def _compute_open_reward(self, qpu: QPUState) -> Tuple[float, Dict[str, float]]:
        time_m = self._time_metrics_for_qpu(qpu)
        spec = qpu.workflow.current_round  # type: ignore[union-attr]
        reward = (
            self.cfg.timely_open_reward
            * float(time_m["t_round"] <= spec.round_deadline_slots * self.cfg.dt)
            - self.cfg.lambda_r_open * time_m["lateness_r"]
            - self.cfg.lambda_w_open * time_m["lateness_round"]
        )
        return reward, time_m

    def _compute_loop_reward(self, qpu: QPUState) -> Tuple[float, float, Dict[str, float]]:
        time_m = self._time_metrics_for_qpu(qpu)
        spec = qpu.workflow.current_round  # type: ignore[union-attr]
        raw_progress = spec.delta_u * math.exp(
            -self.cfg.kappa_r * time_m["lateness_r"] - self.cfg.kappa_w * time_m["lateness_round"]
        )
        progress = raw_progress
        if self.cfg.cap_loop_progress_at_threshold:
            threshold = max(0.0, float(getattr(qpu.workflow, "stop_threshold", 0.0)))  # type: ignore[arg-type]
            accumulated = max(0.0, float(getattr(qpu.workflow, "u_eff", 0.0)))  # type: ignore[arg-type]
            remaining = max(0.0, threshold - accumulated)
            progress = min(raw_progress, remaining)
        threshold = max(1.0, float(getattr(qpu.workflow, "stop_threshold", 0.0)))  # type: ignore[arg-type]
        r_deadline_s = max(self.cfg.dt, spec.return_deadline_slots * self.cfg.dt)
        round_deadline_s = max(self.cfg.dt, spec.round_deadline_slots * self.cfg.dt)
        lateness_ratio = (
            time_m["lateness_r"] / r_deadline_s + time_m["lateness_round"] / round_deadline_s
        )
        reward = (
            self.cfg.loop_progress_reward * (progress / threshold)
            - self.cfg.loop_lateness_weight * lateness_ratio
            - self.cfg.loop_iteration_cost
        )
        time_m["ideal_delta_u"] = float(getattr(spec, "ideal_delta_u", spec.delta_u))
        time_m["quantum_fidelity"] = float(getattr(spec, "quantum_fidelity", 1.0))
        return reward, progress, time_m

    def _terminate_workflow(self, qpu: QPUState) -> None:
        qpu.workflow = None
        qpu.stage = Stage.IDLE
        qpu.q_f_bits = 0.0
        qpu.q_r_bits = 0.0
        qpu.l_pre = 0
        qpu.l_q = 0
        qpu.l_post = 0
        qpu.pending_release_next_slot = True
        qpu.awaiting_initial_shots = False
        qpu.eligible_to_stop = False
        qpu.timing.clear_for_new_round()

    def _advance_decision_stage(self, qpu: QPUState, stop_flag: int, shots_idx: int) -> float:
        if qpu.workflow is None:
            return 0.0
        wf = qpu.workflow
        if qpu.awaiting_initial_shots:
            qpu.awaiting_initial_shots = False
            if self.cfg.adaptive_loop_shots:
                if not 0 <= shots_idx < len(self.cfg.shots_choices):
                    shots_idx = self.cfg.reference_shots_idx
                self.workflow_factories[qpu.qpu_id].apply_shots_to_round(
                    wf.current_round,
                    shots=int(self.cfg.shots_choices[shots_idx]),
                    is_loop=True,
                )
            load_round_into_qpu_state(qpu, now_s=self._slot_end_s())
            return 0.0

        current_idx = wf.current_round_idx
        at_final_round = current_idx >= wf.kmax - 1
        if at_final_round:
            bonus = (
                self.cfg.loop_completion_reward
                if wf.u_eff >= wf.stop_threshold
                else -self.cfg.loop_target_miss_penalty
            )
            self._terminate_workflow(qpu)
            return bonus

        should_stop = bool(qpu.eligible_to_stop and stop_flag == 1)
        if should_stop:
            self.metrics.stopped_loop_workflows += 1
            self.metrics.terminated_workflows += 1
            self._terminate_workflow(qpu)
            return self.cfg.loop_completion_reward

        wf.current_round_idx += 1
        if self.cfg.adaptive_loop_shots:
            if not 0 <= shots_idx < len(self.cfg.shots_choices):
                shots_idx = self.cfg.reference_shots_idx
            self.workflow_factories[qpu.qpu_id].apply_shots_to_round(
                wf.current_round,
                shots=int(self.cfg.shots_choices[shots_idx]),
                is_loop=True,
            )
        load_round_into_qpu_state(qpu, now_s=self._slot_end_s())
        return 0.0

    def _service_amounts_bits(self, action: SchedulerAction) -> Tuple[np.ndarray, np.ndarray]:
        if self.channel_snapshot is None:
            raise ValueError("Channel snapshot is missing")
        snr_nom = self.channel_snapshot.snr_lin
        power_f, power_r = self._power_per_subband(action)
        snr_eff_f = snr_nom * (power_f / self.cfg.power_ref_per_subband)
        snr_eff_r = snr_nom * (power_r / self.cfg.power_ref_per_subband)
        rates_f = self.cfg.subband_width_hz * np.log2(1.0 + snr_eff_f)
        rates_r = self.cfg.subband_width_hz * np.log2(1.0 + snr_eff_r)
        mu_f = np.sum(action.x_f * rates_f, axis=1) * self.cfg.dt
        mu_r = np.sum(action.x_r * rates_r, axis=1) * self.cfg.dt
        return mu_f, mu_r

    def _power_per_subband(self, action: SchedulerAction) -> Tuple[np.ndarray, np.ndarray]:
        power_f = np.zeros((self.cfg.n_qpu, self.cfg.n_subbands), dtype=np.float64)
        power_r = np.zeros((self.cfg.n_qpu, self.cfg.n_subbands), dtype=np.float64)
        counts_f = np.sum(action.x_f, axis=1)
        counts_r = np.sum(action.x_r, axis=1)

        for i in range(self.cfg.n_qpu):
            if counts_f[i] > 0:
                qpu_power_f = float(action.power_share_f[i]) * self.cfg.pf_total
                power_f[i, action.x_f[i] == 1] = qpu_power_f / float(counts_f[i])
            if counts_r[i] > 0:
                qpu_power_r = float(action.power_share_r[i]) * self.cfg.pr_total
                power_r[i, action.x_r[i] == 1] = qpu_power_r / float(counts_r[i])
        return power_f, power_r

    def _record_trace(self, reward: float, action: SchedulerAction) -> None:
        if self.channel_snapshot is None:
            return
        record = {
            "slot": self.t,
            "reward": reward,
            "stages": [q.stage.value for q in self.qpus],
            "q_f_bits": [q.q_f_bits for q in self.qpus],
            "q_r_bits": [q.q_r_bits for q in self.qpus],
            "l_pre": [q.l_pre for q in self.qpus],
            "l_q": [q.l_q for q in self.qpus],
            "l_post": [q.l_post for q in self.qpus],
            "u_eff": [q.workflow.u_eff if q.workflow else 0.0 for q in self.qpus],
            "blockage": self.channel_snapshot.blockage.tolist(),
            "fading_db": self.channel_snapshot.fading_db.tolist(),
            "snr_db": self.channel_snapshot.snr_db.tolist(),
            "x_f": action.x_f.tolist(),
            "x_r": action.x_r.tolist(),
            "u_stop": action.u_stop.tolist(),
            "shots_idx": action.shots_idx.tolist(),
            "power_share_f": action.power_share_f.tolist(),
            "power_share_r": action.power_share_r.tolist(),
        }
        self.metrics.maybe_add_trace(
            record, enabled=self.cfg.record_trace, max_len=self.cfg.max_trace_len
        )

    def _dense_delay_reward(self, at_s: float) -> float:
        if self.cfg.dense_round_delay_weight <= 0.0 and self.cfg.dense_return_delay_weight <= 0.0:
            return 0.0

        cost = 0.0
        for qpu in self.qpus:
            if qpu.workflow is None or qpu.stage == Stage.IDLE:
                continue
            spec = qpu.workflow.current_round

            if self.cfg.dense_round_delay_weight > 0.0 and qpu.timing.t_pre_start is not None:
                deadline_s = max(self.cfg.dt, spec.round_deadline_slots * self.cfg.dt)
                elapsed_s = max(0.0, at_s - qpu.timing.t_pre_start)
                cost += self.cfg.dense_round_delay_weight * min(5.0, elapsed_s / deadline_s)

            if self.cfg.dense_return_delay_weight > 0.0 and qpu.timing.t_r_ready is not None:
                deadline_s = max(self.cfg.dt, spec.return_deadline_slots * self.cfg.dt)
                elapsed_s = max(0.0, at_s - qpu.timing.t_r_ready)
                cost += self.cfg.dense_return_delay_weight * min(5.0, elapsed_s / deadline_s)

        return -cost

    def observe(self) -> Dict:
        if self.channel_snapshot is None:
            raise ValueError("Channel snapshot is missing")
        qpu_states = []
        now = self.now_s
        for qpu in self.qpus:
            wf = qpu.workflow
            spec = wf.current_round if wf is not None else None
            elapsed_round = 0.0
            if qpu.timing.t_pre_start is not None:
                elapsed_round = max(0.0, now - qpu.timing.t_pre_start)
            elapsed_return = 0.0
            if qpu.timing.t_r_ready is not None:
                elapsed_return = max(0.0, now - qpu.timing.t_r_ready)
            return_deadline_s = (spec.return_deadline_slots * self.cfg.dt) if spec else 0.0
            round_deadline_s = (spec.round_deadline_slots * self.cfg.dt) if spec else 0.0
            circuit = spec.circuit if spec else None
            qpu_states.append(
                {
                    "qpu_id": qpu.qpu_id,
                    "stage": qpu.stage.value,
                    "workflow_type": wf.workflow_type if wf else None,
                    "kmax": wf.kmax if wf else 0,
                    "current_round_idx": (
                        0 if qpu.awaiting_initial_shots else wf.current_round_idx + 1
                    )
                    if wf
                    else 0,
                    "u_eff": wf.u_eff if wf else 0.0,
                    "stop_threshold": getattr(wf, "stop_threshold", 0.0) if wf else 0.0,
                    "eligible_to_stop": qpu.eligible_to_stop,
                    "q_f_bits": qpu.q_f_bits,
                    "q_r_bits": qpu.q_r_bits,
                    "l_pre": qpu.l_pre,
                    "l_q": qpu.l_q,
                    "l_post": qpu.l_post,
                    "n_meas": spec.n_meas if spec else 0,
                    "shots": spec.shots if spec else 0,
                    "reference_shots": spec.reference_shots if spec and wf and wf.is_loop else 0,
                    "delta_u": spec.delta_u if spec else 0.0,
                    "ideal_delta_u": spec.ideal_delta_u if spec else 0.0,
                    "quantum_fidelity": spec.quantum_fidelity if spec else 1.0,
                    "return_deadline_slots": spec.return_deadline_slots if spec else 0,
                    "round_deadline_slots": spec.round_deadline_slots if spec else 0,
                    "elapsed_return_s": elapsed_return,
                    "elapsed_round_s": elapsed_round,
                    "slack_return_s": return_deadline_s - elapsed_return,
                    "slack_round_s": round_deadline_s - elapsed_round,
                    "circuit_type": circuit.circuit_type if circuit else None,
                    "reference_b_f_bits": spec.reference_b_f_bits if spec else 0.0,
                    "reference_b_r_bits": spec.reference_b_r_bits if spec else 0.0,
                    "reference_qexec_slots": spec.reference_qexec_slots if spec else 0,
                }
            )
        return {
            "time_slot": self.t,
            "time_s": now,
            "snr_db": self.channel_snapshot.snr_db.copy(),
            "snr_lin": self.channel_snapshot.snr_lin.copy(),
            "rates_bps": self.channel_snapshot.rates_bps.copy(),
            "blockage": self.channel_snapshot.blockage.copy(),
            "fading_db": self.channel_snapshot.fading_db.copy(),
            "pf_total": self.cfg.pf_total,
            "pr_total": self.cfg.pr_total,
            "qpu_states": qpu_states,
        }

    def step(self, action: SchedulerAction, include_summary: bool = True) -> StepResult:
        action = self._sanitize_action(action)
        slot_reward = 0.0
        loop_round_events = []
        slot_end_s = self._slot_end_s()

        # Service amounts for active communication stages.
        mu_f, mu_r = self._service_amounts_bits(action)

        # Stage evolution.
        for i, qpu in enumerate(self.qpus):
            if qpu.workflow is None and qpu.stage == Stage.IDLE:
                continue

            if qpu.stage == Stage.PRE:
                qpu.l_pre = max(0, qpu.l_pre - 1)
                if qpu.l_pre == 0:
                    qpu.stage = Stage.FWD_TX
                    qpu.timing.t_f_start = slot_end_s

            elif qpu.stage == Stage.FWD_TX:
                qpu.q_f_bits = max(0.0, qpu.q_f_bits - float(mu_f[i]))
                if qpu.q_f_bits == 0.0:
                    qpu.stage = Stage.QEXEC
                    qpu.timing.t_f_fin = slot_end_s
                    qpu.timing.t_q_start = slot_end_s

            elif qpu.stage == Stage.QEXEC:
                qpu.l_q = max(0, qpu.l_q - 1)
                if qpu.l_q == 0:
                    qpu.stage = Stage.RET_TX
                    qpu.timing.t_q_fin = slot_end_s
                    qpu.timing.t_r_ready = slot_end_s

            elif qpu.stage == Stage.RET_TX:
                qpu.q_r_bits = max(0.0, qpu.q_r_bits - float(mu_r[i]))
                if qpu.q_r_bits == 0.0:
                    qpu.stage = Stage.POST
                    qpu.timing.t_r_fin = slot_end_s

            elif qpu.stage == Stage.POST:
                qpu.l_post = max(0, qpu.l_post - 1)
                if qpu.l_post == 0:
                    qpu.timing.t_post_fin = slot_end_s
                    if qpu.workflow is None:
                        continue
                    if qpu.workflow.workflow_type == "o":
                        reward, time_m = self._compute_open_reward(qpu)
                        slot_reward += reward
                        qpu.latest_round_reward = reward
                        qpu.latest_round_progress = 0.0
                        qpu.latest_round_metrics = time_m
                        self.metrics.record_open_completion(
                            reward=reward,
                            t_f=time_m["t_f"],
                            t_r=time_m["t_r"],
                            t_round=time_m["t_round"],
                            violated_r=bool(time_m["violated_r"]),
                            violated_round=bool(time_m["violated_round"]),
                        )
                        self._terminate_workflow(qpu)
                    else:
                        reward, progress, time_m = self._compute_loop_reward(qpu)
                        slot_reward += reward
                        qpu.workflow.u_eff += progress
                        qpu.latest_round_reward = reward
                        qpu.latest_round_progress = progress
                        qpu.latest_round_metrics = time_m
                        at_final = qpu.workflow.current_round_idx >= qpu.workflow.kmax - 1
                        reached_threshold = qpu.workflow.u_eff >= getattr(
                            qpu.workflow, "stop_threshold", 0.0
                        )
                        auto_complete = bool(
                            self.cfg.auto_complete_on_threshold and reached_threshold
                        )
                        eligible = reached_threshold and not at_final and not auto_complete
                        qpu.eligible_to_stop = eligible
                        self.metrics.record_loop_round(
                            reward=reward,
                            progress=progress,
                            shots=qpu.workflow.current_round.shots,
                            payload_bits=qpu.workflow.current_round.b_r_bits,
                            qexec_slots=qpu.workflow.current_round.qexec_slots,
                            circuit_type=(
                                qpu.workflow.current_round.circuit.circuit_type
                                if qpu.workflow.current_round.circuit is not None
                                else None
                            ),
                            reference_shots=qpu.workflow.current_round.reference_shots,
                            quantum_fidelity=qpu.workflow.current_round.quantum_fidelity,
                            t_f=time_m["t_f"],
                            t_r=time_m["t_r"],
                            t_round=time_m["t_round"],
                            violated_r=bool(time_m["violated_r"]),
                            violated_round=bool(time_m["violated_round"]),
                            terminated_workflow=bool(auto_complete or at_final),
                            stopped_early=bool(auto_complete and not at_final),
                            forced_at_kmax=bool(at_final and not auto_complete),
                        )
                        terminal_bonus = 0.0
                        if auto_complete:
                            terminal_bonus = float(self.cfg.loop_completion_reward)
                        elif at_final:
                            if qpu.workflow.u_eff >= getattr(qpu.workflow, "stop_threshold", 0.0):
                                terminal_bonus = float(self.cfg.loop_completion_reward)
                            else:
                                terminal_bonus = -float(self.cfg.loop_target_miss_penalty)
                        loop_round_events.append(
                            {
                                "qpu_id": int(qpu.qpu_id),
                                "workflow_id": str(qpu.workflow.workflow_id),
                                "round_idx": int(qpu.workflow.current_round_idx),
                                "round_reward": float(reward),
                                "terminal_bonus": terminal_bonus,
                                "event_reward": float(reward + terminal_bonus),
                                "terminated": bool(auto_complete or at_final),
                                "shots": int(qpu.workflow.current_round.shots),
                                "round_duration_slots": int(
                                    round(float(time_m["t_round"]) / self.cfg.dt)
                                ),
                            }
                        )
                        if auto_complete:
                            slot_reward += self.cfg.loop_completion_reward
                            self._terminate_workflow(qpu)
                        elif at_final:
                            slot_reward += terminal_bonus
                            self._terminate_workflow(qpu)
                        else:
                            qpu.stage = Stage.DECISION

            elif qpu.stage == Stage.DECISION:
                slot_reward += self._advance_decision_stage(
                    qpu, int(action.u_stop[i]), int(action.shots_idx[i])
                )

        dense_delay_reward = self._dense_delay_reward(slot_end_s)
        slot_reward += dense_delay_reward

        # Metrics bookkeeping.
        self.metrics.add_slot_reward(slot_reward)
        self.metrics.add_dense_delay_reward(dense_delay_reward)
        self._record_trace(slot_reward, action)

        # Advance slot.
        self.t += 1
        done = self.t >= self.cfg.steps

        # Release new workflows and sample next channel for next-slot observation.
        self._release_new_workflows(now_s=self.now_s)
        if not done:
            self.channel_snapshot = self.channel.sample()
            self.metrics.record_channel_snapshot(self.channel_snapshot)

        info = {
            "time_slot": self.t,
            "loop_round_events": loop_round_events,
        }
        if include_summary:
            info["summary"] = self.metrics.summary()
        return StepResult(reward=slot_reward, done=done, info=info)

    def run(self, policy) -> Dict[str, float]:
        bind_env = getattr(policy, "bind_env", None)
        if callable(bind_env):
            bind_env(self)
        obs = self.observe()
        done = False
        while not done:
            action = policy.act(obs)
            result = self.step(action, include_summary=False)
            done = result.done
            if not done:
                obs = self.observe()
        return self.metrics.summary()
