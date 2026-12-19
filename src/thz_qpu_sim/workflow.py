from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from .config import SystemConfig


class Stage(str, Enum):
    IDLE = "Idle"
    PRE = "Pre"
    FWD_TX = "FwdTx"
    QEXEC = "QExec"
    RET_TX = "RetTx"
    POST = "Post"
    DECISION = "Decision"


def shots_utility_value(
    cfg: SystemConfig, shots: int, reference_shots: Optional[int] = None
) -> float:
    ref_value = cfg.reference_shots if reference_shots is None else int(reference_shots)
    ref = max(1.0, float(ref_value))
    base = math.log(1.0 + ref)
    ratio = max(0.0, float(shots)) / ref

    delta_ref = min(1.0 - 1.0e-8, max(1.0e-8, float(cfg.shots_confidence_delta_ref)))
    c = math.log(2.0 / delta_ref)
    failure_bound = min(1.0, 2.0 * math.exp(-c * ratio))
    confidence = max(0.0, 1.0 - failure_bound)
    quality = confidence / (1.0 - delta_ref)
    return base * quality


@lru_cache(maxsize=256)
def _horizon_scale(rho: float, reference_rho: float, kmax: int) -> float:
    return sum(reference_rho**j for j in range(kmax)) / sum(rho**j for j in range(kmax))


def round_utility_weight(cfg: SystemConfig, round_idx: int, kmax: Optional[int] = None) -> float:
    weight = cfg.utility_a * (cfg.utility_rho ** (round_idx - 1))
    reference_rho = getattr(cfg, "utility_normalization_rho", 0.0)
    if reference_rho:
        if kmax is None or kmax < 1 or not 1 <= round_idx <= kmax:
            raise ValueError("Normalized utility requires a valid workflow horizon and round")
        if reference_rho != cfg.utility_rho:
            weight *= _horizon_scale(cfg.utility_rho, reference_rho, kmax)
    return weight


@dataclass
class CircuitProfile:
    circuit_type: str
    n_qubits: int
    depth: int
    n_1q_gates: int
    n_2q_gates: int
    param_dim: int
    reference_shots: int
    template_id: str = ""


def circuit_fidelity_value(cfg: SystemConfig, circuit: Optional[CircuitProfile]) -> float:
    if circuit is None or not bool(getattr(cfg, "enable_circuit_fidelity", False)):
        return 1.0

    log_success = (
        float(circuit.n_1q_gates) * math.log1p(-float(cfg.circuit_fidelity_1q_error))
        + float(circuit.n_2q_gates) * math.log1p(-float(cfg.circuit_fidelity_2q_error))
        + float(circuit.n_qubits) * math.log1p(-float(cfg.circuit_fidelity_readout_error))
    )
    fidelity = math.exp(max(-745.0, log_success))
    floor = min(1.0, max(0.0, float(cfg.circuit_fidelity_floor)))
    return min(1.0, max(floor, fidelity))


@dataclass
class RoundSpec:
    round_idx: int
    n_meas: int
    shots: int
    b_r_bits: float
    b_f_bits: float
    pre_slots: int
    qexec_slots: int
    post_slots: int
    delta_u: float
    return_deadline_slots: int
    round_deadline_slots: int
    circuit: Optional[CircuitProfile] = None
    reference_b_r_bits: float = 0.0
    reference_b_f_bits: float = 0.0
    reference_qexec_slots: int = 0
    reference_shots: int = 0
    ideal_delta_u: float = 0.0
    quantum_fidelity: float = 1.0
    utility_horizon: int = 1


@dataclass
class WorkflowInstance:
    workflow_id: str
    qpu_id: int
    workflow_type: str  # 'o' or 'l'
    kmax: int
    round_specs: List[RoundSpec]
    current_round_idx: int = 0
    u_eff: float = 0.0
    terminated: bool = False
    stop_threshold: float = 0.0

    @property
    def is_loop(self) -> bool:
        return self.workflow_type == "l"

    @property
    def current_round(self) -> RoundSpec:
        return self.round_specs[self.current_round_idx]


@dataclass
class TimingRecord:
    t_pre_start: Optional[float] = None
    t_f_start: Optional[float] = None
    t_f_fin: Optional[float] = None
    t_q_start: Optional[float] = None
    t_q_fin: Optional[float] = None
    t_r_ready: Optional[float] = None
    t_r_fin: Optional[float] = None
    t_post_fin: Optional[float] = None

    def clear_for_new_round(self) -> None:
        self.t_pre_start = None
        self.t_f_start = None
        self.t_f_fin = None
        self.t_q_start = None
        self.t_q_fin = None
        self.t_r_ready = None
        self.t_r_fin = None
        self.t_post_fin = None


@dataclass
class QPUState:
    qpu_id: int
    workflow_counter: int = 0
    stage: Stage = Stage.IDLE
    workflow: Optional[WorkflowInstance] = None
    q_f_bits: float = 0.0
    q_r_bits: float = 0.0
    l_pre: int = 0
    l_q: int = 0
    l_post: int = 0
    pending_release_next_slot: bool = True
    awaiting_initial_shots: bool = False
    eligible_to_stop: bool = False
    latest_round_reward: float = 0.0
    latest_round_progress: float = 0.0
    latest_round_metrics: Dict[str, float] = field(default_factory=dict)
    timing: TimingRecord = field(default_factory=TimingRecord)

    def has_active_tx(self) -> bool:
        return self.stage in {Stage.FWD_TX, Stage.RET_TX}

    def is_idle(self) -> bool:
        return self.stage == Stage.IDLE and self.workflow is None

    @property
    def is_loop(self) -> bool:
        return bool(self.workflow and self.workflow.is_loop)

    @property
    def current_round(self) -> Optional[RoundSpec]:
        if self.workflow is None:
            return None
        return self.workflow.current_round


class WorkflowFactory:
    def __init__(self, cfg: SystemConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    def _sample_slots(self, low_high: tuple[int, int]) -> int:
        low, high = low_high
        return int(self.rng.integers(low, high + 1))

    def _g_of_shots(self, shots: int, reference_shots: Optional[int] = None) -> float:
        return shots_utility_value(self.cfg, shots, reference_shots=reference_shots)

    def _delta_u(
        self,
        shots: int,
        round_idx: int,
        reference_shots: Optional[int] = None,
        quality_factor: float = 1.0,
        kmax: Optional[int] = None,
    ) -> float:
        return (
            round_utility_weight(self.cfg, round_idx, kmax)
            * self._g_of_shots(shots, reference_shots=reference_shots)
            * float(quality_factor)
        )

    def _processing_slots(self, is_loop: bool) -> tuple[int, int, int]:
        if is_loop:
            return (
                self._sample_slots(self.cfg.pre_slots_loop),
                self._sample_slots(self.cfg.qexec_slots_loop),
                self._sample_slots(self.cfg.post_slots_loop),
            )
        return (
            self._sample_slots(self.cfg.pre_slots_open),
            self._sample_slots(self.cfg.qexec_slots_open),
            self._sample_slots(self.cfg.post_slots_open),
        )

    def _sample_circuit_profile(self, is_loop: bool) -> CircuitProfile:
        probs = np.asarray(self.cfg.circuit_type_probs, dtype=np.float64)
        probs = probs / probs.sum()
        circuit_type = str(self.rng.choice(list(self.cfg.circuit_type_choices), p=probs))

        from .circuit_templates import sample_template

        record = sample_template(self.cfg, self.rng, circuit_type, is_loop)
        return CircuitProfile(
            circuit_type=circuit_type,
            n_qubits=record["n_qubits"],
            depth=record["depth"],
            n_1q_gates=record["n_1q_gates"],
            n_2q_gates=record["n_2q_gates"],
            param_dim=record["param_dim"],
            reference_shots=self.cfg.circuit_reference_shots(circuit_type),
            template_id=record["template_id"],
        )

    def _estimate_tx_slots(self, payload_bits: float) -> int:
        mean_snr_lin = 10.0 ** (np.mean(self.cfg.gamma_ref_db_per_subband) / 10.0)
        rate_per_subband = self.cfg.subband_width_hz * math.log2(1.0 + mean_snr_lin)
        total_rate = max(rate_per_subband * self.cfg.n_subbands * 0.5, 1.0)
        return max(1, int(math.ceil(float(payload_bits) / (total_rate * self.cfg.dt))))

    def _circuit_return_bits(self, spec: RoundSpec, shots: int) -> float:
        if spec.circuit is None:
            raise ValueError("Missing circuit template")
        return float(self.cfg.payload_scale_cu * spec.circuit.n_qubits * int(shots))

    def _circuit_forward_bits(self, spec: RoundSpec, shots: int, is_loop: bool) -> float:
        if spec.circuit is None:
            raise ValueError("Missing circuit template")

        param_bits = float(spec.circuit.param_dim) * self.cfg.circuit_param_bits
        shot_config_bits = self.cfg.circuit_round_config_bits
        template_bits = (
            self.cfg.circuit_ir_bits_per_1q_gate * spec.circuit.n_1q_gates
            + self.cfg.circuit_ir_bits_per_2q_gate * spec.circuit.n_2q_gates
            + self.cfg.circuit_round_config_bits
        )
        include_template = (
            (not is_loop) or (not self.cfg.circuit_reuse_loop_template) or spec.round_idx == 1
        )
        if include_template:
            return float(template_bits + param_bits + shot_config_bits)
        return float(param_bits + shot_config_bits)

    def _circuit_qexec_slots(self, spec: RoundSpec, shots: int, is_loop: bool) -> int:
        if spec.circuit is None:
            raise ValueError("Missing circuit template")

        setup_slots = (
            self.cfg.circuit_qexec_setup_slots_loop
            if is_loop
            else self.cfg.circuit_qexec_setup_slots_open
        )
        depth_factor = 0.35 + 0.65 * (float(spec.circuit.depth) / float(self.cfg.circuit_ref_depth))
        width_factor = (
            max(1.0, float(spec.circuit.n_qubits)) / float(self.cfg.circuit_ref_n_qubits)
        ) ** 0.20
        per_shot_s = self.cfg.circuit_shot_time_ref_s * depth_factor * width_factor
        shot_slots = int(math.ceil(float(shots) * per_shot_s / self.cfg.dt))
        return max(1, min(int(self.cfg.circuit_max_qexec_slots), int(setup_slots) + shot_slots))

    def _reference_shots_for_spec(self, spec: RoundSpec, is_loop: bool) -> int:
        if not is_loop:
            return int(spec.shots)
        if spec.circuit is not None:
            return int(spec.circuit.reference_shots)
        return int(self.cfg.reference_shots)

    def _circuit_deadline_slots(
        self, spec: RoundSpec, shots: int, is_loop: bool
    ) -> tuple[int, int]:
        deadline_shots = (
            self._reference_shots_for_spec(spec, is_loop=is_loop) if is_loop else int(shots)
        )
        ref_b_r = self._circuit_return_bits(spec, deadline_shots)
        ref_b_f = self._circuit_forward_bits(spec, deadline_shots, is_loop=is_loop)
        ref_qexec = self._circuit_qexec_slots(spec, deadline_shots, is_loop=is_loop)
        spec.reference_b_r_bits = ref_b_r
        spec.reference_b_f_bits = ref_b_f
        spec.reference_qexec_slots = ref_qexec

        est_return_slots = self._estimate_tx_slots(ref_b_r)
        est_forward_slots = self._estimate_tx_slots(ref_b_f)
        if is_loop:
            return_deadline_slots = int(
                math.ceil(
                    self.cfg.circuit_return_deadline_margin_loop
                    + self.cfg.circuit_return_deadline_slack_loop * est_return_slots
                )
            )
            round_deadline_slots = int(
                math.ceil(
                    self.cfg.circuit_round_deadline_margin_loop
                    + self.cfg.circuit_round_deadline_slack_loop
                    * (
                        spec.pre_slots
                        + est_forward_slots
                        + ref_qexec
                        + est_return_slots
                        + spec.post_slots
                    )
                )
            )
        else:
            return_deadline_slots = int(
                math.ceil(
                    self.cfg.circuit_return_deadline_margin_open
                    + self.cfg.circuit_return_deadline_slack_open * est_return_slots
                )
            )
            round_deadline_slots = int(
                math.ceil(
                    self.cfg.circuit_round_deadline_margin_open
                    + self.cfg.circuit_round_deadline_slack_open
                    * (
                        spec.pre_slots
                        + est_forward_slots
                        + ref_qexec
                        + est_return_slots
                        + spec.post_slots
                    )
                )
            )
        return max(1, return_deadline_slots), max(1, round_deadline_slots)

    def apply_shots_to_round(self, spec: RoundSpec, shots: int, is_loop: bool) -> None:
        spec.shots = int(shots)
        spec.reference_shots = self._reference_shots_for_spec(spec, is_loop=is_loop)
        if self.cfg.enable_circuit_workloads and spec.circuit is not None:
            spec.n_meas = int(spec.circuit.n_qubits)
            spec.qexec_slots = self._circuit_qexec_slots(spec, spec.shots, is_loop=is_loop)
        spec.b_r_bits = self._circuit_return_bits(spec, spec.shots)
        spec.b_f_bits = self._circuit_forward_bits(spec, spec.shots, is_loop=is_loop)
        spec.ideal_delta_u = self._delta_u(
            shots=spec.shots,
            round_idx=spec.round_idx,
            reference_shots=spec.reference_shots,
            kmax=spec.utility_horizon,
        )
        spec.quantum_fidelity = circuit_fidelity_value(self.cfg, spec.circuit)
        spec.delta_u = spec.ideal_delta_u * spec.quantum_fidelity
        spec.return_deadline_slots, spec.round_deadline_slots = self._circuit_deadline_slots(
            spec,
            shots=spec.shots,
            is_loop=is_loop,
        )

    def new_workflow(self, qpu_id: int, workflow_counter: int) -> WorkflowInstance:
        is_loop = self.rng.random() < self.cfg.p_loop
        workflow_type = "l" if is_loop else "o"
        kmax = int(self.rng.choice(self.cfg.kmax_choices)) if is_loop else 1
        circuit = self._sample_circuit_profile(is_loop=is_loop)
        loop_reference_shots = (
            int(circuit.reference_shots) if circuit is not None else self.cfg.reference_shots
        )

        round_specs: List[RoundSpec] = []
        for r in range(1, kmax + 1):
            n_meas = circuit.n_qubits
            if (
                is_loop
                and (not self.cfg.adaptive_loop_shots)
                and int(self.cfg.fixed_loop_shots_value) > 0
            ):
                shots = int(self.cfg.fixed_loop_shots_value)
            else:
                shots = (
                    loop_reference_shots
                    if is_loop
                    else int(self.rng.choice(self.cfg.open_shots_choices))
                )
            pre_slots, qexec_slots, post_slots = self._processing_slots(is_loop=is_loop)
            spec = RoundSpec(
                round_idx=r,
                n_meas=n_meas,
                shots=0,
                b_r_bits=0.0,
                b_f_bits=0.0,
                pre_slots=pre_slots,
                qexec_slots=qexec_slots,
                post_slots=post_slots,
                delta_u=0.0,
                return_deadline_slots=0,
                round_deadline_slots=0,
                circuit=circuit,
                utility_horizon=kmax,
            )
            self.apply_shots_to_round(spec, shots=shots, is_loop=is_loop)
            round_specs.append(spec)

        if is_loop:
            reference_total_utility = sum(
                self._delta_u(
                    shots=loop_reference_shots,
                    round_idx=r,
                    reference_shots=loop_reference_shots,
                    kmax=kmax,
                )
                for r in range(1, kmax + 1)
            )
            if self.cfg.enable_circuit_fidelity:
                reference_total_utility *= float(self.cfg.circuit_nominal_fidelity)
        else:
            reference_total_utility = sum(spec.delta_u for spec in round_specs)

        wf = WorkflowInstance(
            workflow_id=f"q{qpu_id}_wf{workflow_counter}",
            qpu_id=qpu_id,
            workflow_type=workflow_type,
            kmax=kmax,
            round_specs=round_specs,
            stop_threshold=self.cfg.stop_eta * reference_total_utility,
        )
        return wf


def load_round_into_qpu_state(qpu: QPUState, now_s: float) -> None:
    if qpu.workflow is None:
        raise ValueError("Cannot load round into empty QPU state")
    spec = qpu.workflow.current_round
    qpu.stage = Stage.PRE
    qpu.q_f_bits = float(spec.b_f_bits)
    qpu.q_r_bits = float(spec.b_r_bits)
    qpu.l_pre = int(spec.pre_slots)
    qpu.l_q = int(spec.qexec_slots)
    qpu.l_post = int(spec.post_slots)
    qpu.eligible_to_stop = False
    qpu.latest_round_reward = 0.0
    qpu.latest_round_progress = 0.0
    qpu.latest_round_metrics = {}
    qpu.timing.clear_for_new_round()
    qpu.timing.t_pre_start = now_s
