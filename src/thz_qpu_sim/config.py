from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple


@dataclass
class SystemConfig:
    # Simulation horizon
    n_qpu: int = 4
    n_subbands: int = 4
    steps: int = 1000
    dt: float = 1e-3  # seconds per slot
    seed: int = 401004

    # THz bandwidth and per-subband setup
    b_total_hz: float = 5e9
    gamma_ref_db_per_subband: Sequence[float] = field(
        default_factory=lambda: [18.0, 17.5, 17.0, 16.5]
    )
    absorption_db_per_m_per_subband: Sequence[float] = field(
        default_factory=lambda: [0.1, 0.12000000000000001, 0.14, 0.16]
    )

    qpu_distances_m: Sequence[float] = field(default_factory=lambda: [1.0, 1.5, 2.0, 2.5])
    pathloss_alpha: float = 2.0
    blockage_loss_db: float = 25.0
    p01: float = 0.02
    p10: float = 0.15
    fading_rho: float = 0.95
    fading_sigma_db: float = 2.0
    min_snr_linear: float = 1e-6
    pf_total: float = 2.0
    pr_total: float = 8.0
    power_ref_per_subband: float = 1.0

    # Workflow generation
    p_loop: float = 0.55
    kmax_choices: Sequence[int] = field(default_factory=lambda: [15, 20, 25])
    n_meas_choices: Sequence[int] = field(default_factory=lambda: [32, 64, 128])
    shots_choices: Sequence[int] = field(
        default_factory=lambda: [500000, 600000, 700000, 750000, 800000, 875000, 1000000]
    )
    open_shots_choices: Sequence[int] = field(
        default_factory=lambda: [200000, 500000, 750000, 1000000]
    )
    adaptive_loop_shots: bool = True
    enforce_shots_threshold_feasibility: bool = False
    reference_shots_value: int = 750000
    fixed_loop_shots_value: int = 0
    payload_scale_cu: float = 3.0
    rho_f_payload_ratio: float = 0.02

    # Workloads from the matched circuit catalog.
    enable_circuit_workloads: bool = True
    circuit_profile_mode: str = "template_matched_v1"
    circuit_type_choices: Sequence[str] = field(
        default_factory=lambda: ["vqe", "qaoa", "qml", "sampling"]
    )
    circuit_type_probs: Sequence[float] = field(default_factory=lambda: [0.35, 0.30, 0.20, 0.15])
    circuit_use_type_reference_shots: bool = True
    circuit_type_reference_shots: Sequence[int] = field(
        default_factory=lambda: [1000000, 750000, 500000, 500000]
    )
    circuit_max_n_qubits: int = 32
    circuit_max_depth: int = 160
    circuit_max_gates: int = 4096  # per-gate-class normalization bound
    circuit_max_param_dim: int = 256
    circuit_ref_depth: int = 64
    circuit_ref_n_qubits: int = 16
    circuit_shot_time_ref_s: float = 4.0e-9
    circuit_qexec_setup_slots_loop: int = 1
    circuit_qexec_setup_slots_open: int = 1
    circuit_max_qexec_slots: int = 24
    circuit_ir_bits_per_1q_gate: float = 1024.0
    circuit_ir_bits_per_2q_gate: float = 2048.0
    circuit_param_bits: float = 32.0
    circuit_round_config_bits: float = 4096.0
    circuit_reuse_loop_template: bool = True
    enable_circuit_fidelity: bool = True
    rl_observe_circuit_context: bool = True
    rl_observe_quantum_fidelity: bool = True
    circuit_fidelity_1q_error: float = 1.0e-4
    circuit_fidelity_2q_error: float = 1.0e-3
    circuit_fidelity_readout_error: float = 5.0e-3
    circuit_fidelity_floor: float = 0.0
    circuit_nominal_fidelity: float = 0.72
    circuit_return_deadline_slack_loop: float = 1.8
    circuit_return_deadline_slack_open: float = 2.0
    circuit_round_deadline_slack_loop: float = 1.25
    circuit_round_deadline_slack_open: float = 1.35
    circuit_return_deadline_margin_loop: int = 2
    circuit_return_deadline_margin_open: int = 3
    circuit_round_deadline_margin_loop: int = 3
    circuit_round_deadline_margin_open: int = 4

    # Processing-time ranges in slots (inclusive)
    pre_slots_open: Tuple[int, int] = (1, 3)
    qexec_slots_open: Tuple[int, int] = (2, 5)
    post_slots_open: Tuple[int, int] = (1, 2)
    pre_slots_loop: Tuple[int, int] = (1, 2)
    qexec_slots_loop: Tuple[int, int] = (2, 6)
    post_slots_loop: Tuple[int, int] = (1, 2)

    # Loop utility / stop logic
    utility_a: float = 1.0
    utility_rho: float = 0.85
    utility_normalization_rho: float = 0.0  # 0 disables horizon-matched utility scaling
    stop_eta: float = 0.7
    shots_utility_mode: str = "finite_shot_confidence"
    shots_utility_exponent: float = 0.5
    shots_low_exponent: float = 1.5
    shots_high_log_weight: float = 0.15
    shots_utility_eta: float = 2.0
    shots_confidence_lambda: float = 0.5
    shots_confidence_delta_ref: float = 0.15
    loop_reward_mode: str = "normalized"
    loop_progress_reward: float = 20.0
    loop_lateness_weight: float = 4.0
    loop_iteration_cost: float = 0.5
    loop_completion_reward: float = 100.0
    loop_target_miss_penalty: float = 100.0
    auto_complete_on_threshold: bool = True
    cap_loop_progress_at_threshold: bool = True
    dense_round_delay_weight: float = 0.0
    dense_return_delay_weight: float = 0.0

    # Deadline design in slots
    return_deadline_small_open: int = 6
    return_deadline_medium_open: int = 14
    return_deadline_large_open: int = 28

    return_deadline_small_loop: int = 5
    return_deadline_medium_loop: int = 12
    return_deadline_large_loop: int = 24

    round_deadline_margin_open: int = 4
    round_deadline_margin_loop: int = 3

    # Reward parameters (second-based lateness, equivalent to slot-based when dt=1ms)
    timely_open_reward: float = 10.0

    lambda_r_open: float = 800.0
    lambda_w_open: float = 1200.0

    lambda_r_loop: float = 600.0
    lambda_w_loop: float = 1000.0

    kappa_r: float = 80.0
    kappa_w: float = 50.0

    # Decision rule defaults for heuristic policies
    stop_slack_margin: float = 0.0

    # Trace / reproducibility
    record_trace: bool = False
    max_trace_len: int = 20000

    def __post_init__(self) -> None:
        if not 0.0 <= self.utility_normalization_rho <= 1.0:
            raise ValueError("utility_normalization_rho must lie in [0, 1]")
        if self.utility_normalization_rho and not 0.0 < self.utility_rho <= 1.0:
            raise ValueError("Normalized utility requires utility_rho in (0, 1]")
        if len(self.gamma_ref_db_per_subband) != self.n_subbands:
            raise ValueError("gamma_ref_db_per_subband length must equal n_subbands")
        if len(self.absorption_db_per_m_per_subband) != self.n_subbands:
            raise ValueError("absorption_db_per_m_per_subband length must equal n_subbands")
        if len(self.qpu_distances_m) != self.n_qpu:
            raise ValueError("qpu_distances_m length must equal n_qpu")
        if self.b_total_hz <= 0:
            raise ValueError("b_total_hz must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.pf_total <= 0 or self.pr_total <= 0:
            raise ValueError("pf_total and pr_total must be positive")
        if self.power_ref_per_subband <= 0:
            raise ValueError("power_ref_per_subband must be positive")
        if self.n_qpu <= 0 or self.n_subbands <= 0:
            raise ValueError("n_qpu and n_subbands must be positive")
        if not (0.0 <= self.p_loop <= 1.0):
            raise ValueError("p_loop must be within [0, 1]")
        if not (0.0 <= self.p01 <= 1.0 and 0.0 <= self.p10 <= 1.0):
            raise ValueError("p01 and p10 must be within [0, 1]")
        if not (0.0 < self.fading_rho < 1.0):
            raise ValueError("fading_rho must lie in (0, 1)")
        if len(self.shots_choices) <= 0:
            raise ValueError("shots_choices must be non-empty")
        if any(int(shots) <= 0 for shots in self.shots_choices):
            raise ValueError("shots_choices values must be positive")
        if len(self.open_shots_choices) <= 0:
            raise ValueError("open_shots_choices must be non-empty")
        if any(int(shots) <= 0 for shots in self.open_shots_choices):
            raise ValueError("open_shots_choices values must be positive")
        if int(self.reference_shots_value) not in [int(shots) for shots in self.shots_choices]:
            raise ValueError("reference_shots_value must be one of shots_choices")
        if int(self.fixed_loop_shots_value) not in [
            0,
            *[int(shots) for shots in self.shots_choices],
        ]:
            raise ValueError("fixed_loop_shots_value must be 0 or one of shots_choices")
        if not self.enable_circuit_workloads or self.circuit_profile_mode != "template_matched_v1":
            raise ValueError("Use the supplied matched-template workload")
        if any(
            kind not in {"vqe", "qaoa", "qml", "sampling"} for kind in self.circuit_type_choices
        ):
            raise ValueError("The catalog supports vqe, qaoa, qml and sampling")
        if len(self.circuit_type_choices) <= 0:
            raise ValueError("circuit_type_choices must be non-empty")
        if len(self.circuit_type_probs) != len(self.circuit_type_choices):
            raise ValueError("circuit_type_probs length must match circuit_type_choices")
        if len(self.circuit_type_reference_shots) != len(self.circuit_type_choices):
            raise ValueError("circuit_type_reference_shots length must match circuit_type_choices")
        valid_shots = [int(shots) for shots in self.shots_choices]
        if any(int(shots) not in valid_shots for shots in self.circuit_type_reference_shots):
            raise ValueError("circuit_type_reference_shots values must be in shots_choices")
        if (
            any(float(p) < 0.0 for p in self.circuit_type_probs)
            or sum(float(p) for p in self.circuit_type_probs) <= 0.0
        ):
            raise ValueError("circuit_type_probs must be nonnegative with positive sum")
        if (
            self.circuit_max_n_qubits <= 0
            or self.circuit_max_depth <= 0
            or self.circuit_max_gates <= 0
        ):
            raise ValueError("circuit max sizes must be positive")
        if self.circuit_max_param_dim <= 0:
            raise ValueError("circuit parameter maximum must be positive")
        if self.circuit_ref_depth <= 0 or self.circuit_ref_n_qubits <= 0:
            raise ValueError("circuit reference depth and qubit count must be positive")
        if self.circuit_shot_time_ref_s <= 0:
            raise ValueError("circuit_shot_time_ref_s must be positive")
        if self.circuit_qexec_setup_slots_loop < 0 or self.circuit_qexec_setup_slots_open < 0:
            raise ValueError("circuit qexec setup slots must be nonnegative")
        if self.circuit_max_qexec_slots <= 0:
            raise ValueError("circuit_max_qexec_slots must be positive")
        if self.circuit_ir_bits_per_1q_gate < 0 or self.circuit_ir_bits_per_2q_gate < 0:
            raise ValueError("circuit IR bit weights must be nonnegative")
        if self.circuit_param_bits < 0 or self.circuit_round_config_bits < 0:
            raise ValueError("circuit control bit weights must be nonnegative")
        if not (0.0 <= self.circuit_fidelity_1q_error < 1.0):
            raise ValueError("circuit_fidelity_1q_error must lie in [0, 1)")
        if not (0.0 <= self.circuit_fidelity_2q_error < 1.0):
            raise ValueError("circuit_fidelity_2q_error must lie in [0, 1)")
        if not (0.0 <= self.circuit_fidelity_readout_error < 1.0):
            raise ValueError("circuit_fidelity_readout_error must lie in [0, 1)")
        if not (0.0 <= self.circuit_fidelity_floor <= 1.0):
            raise ValueError("circuit_fidelity_floor must lie in [0, 1]")
        if not (0.0 < self.circuit_nominal_fidelity <= 1.0):
            raise ValueError("circuit_nominal_fidelity must lie in (0, 1]")
        if (
            self.circuit_return_deadline_slack_loop <= 0
            or self.circuit_return_deadline_slack_open <= 0
            or self.circuit_round_deadline_slack_loop <= 0
            or self.circuit_round_deadline_slack_open <= 0
        ):
            raise ValueError("circuit deadline slack factors must be positive")
        if (
            self.circuit_return_deadline_margin_loop < 0
            or self.circuit_return_deadline_margin_open < 0
            or self.circuit_round_deadline_margin_loop < 0
            or self.circuit_round_deadline_margin_open < 0
        ):
            raise ValueError("circuit deadline margins must be nonnegative")
        if self.shots_utility_mode != "finite_shot_confidence":
            raise ValueError("Use the finite-shot confidence model")
        if not (0.0 < self.shots_confidence_delta_ref < 1.0):
            raise ValueError("shots_confidence_delta_ref must lie in (0, 1)")
        if self.loop_reward_mode != "normalized":
            raise ValueError("Use normalized loop rewards")
        if (
            self.loop_progress_reward < 0
            or self.loop_lateness_weight < 0
            or self.loop_iteration_cost < 0
        ):
            raise ValueError("loop progress reward and lateness weight must be nonnegative")
        if self.loop_completion_reward < 0 or self.loop_target_miss_penalty < 0:
            raise ValueError("loop completion reward and target miss penalty must be nonnegative")
        if self.dense_round_delay_weight < 0 or self.dense_return_delay_weight < 0:
            raise ValueError("dense delay weights must be nonnegative")

    @property
    def subband_width_hz(self) -> float:
        return self.b_total_hz / self.n_subbands

    @property
    def reference_shots_idx(self) -> int:
        return [int(shots) for shots in self.shots_choices].index(int(self.reference_shots_value))

    @property
    def reference_shots(self) -> int:
        return int(self.shots_choices[self.reference_shots_idx])

    def shots_idx_for_value(self, shots_value: int) -> int:
        return [int(shots) for shots in self.shots_choices].index(int(shots_value))

    def circuit_reference_shots(self, circuit_type: str) -> int:
        if not self.circuit_use_type_reference_shots:
            return self.reference_shots
        type_names = [str(name).lower() for name in self.circuit_type_choices]
        try:
            idx = type_names.index(str(circuit_type).lower())
        except ValueError:
            return self.reference_shots
        return int(self.circuit_type_reference_shots[idx])
