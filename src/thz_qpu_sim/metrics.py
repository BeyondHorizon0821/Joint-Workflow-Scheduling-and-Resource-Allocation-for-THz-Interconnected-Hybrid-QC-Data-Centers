from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MetricsRecorder:
    total_reward: float = 0.0
    slot_rewards: List[float] = field(default_factory=list)
    dense_delay_rewards: List[float] = field(default_factory=list)
    open_workflows_completed: int = 0
    loop_rounds_completed: int = 0
    terminated_workflows: int = 0
    stopped_loop_workflows: int = 0
    max_round_forced_terminations: int = 0
    return_latencies_s: List[float] = field(default_factory=list)
    round_latencies_s: List[float] = field(default_factory=list)
    forward_latencies_s: List[float] = field(default_factory=list)
    loop_progresses: List[float] = field(default_factory=list)
    open_rewards: List[float] = field(default_factory=list)
    loop_rewards: List[float] = field(default_factory=list)
    return_deadline_violations: int = 0
    round_deadline_violations: int = 0
    total_return_events: int = 0
    total_round_events: int = 0
    released_open_workflows: int = 0
    released_loop_workflows: int = 0
    generated_rounds: int = 0
    generated_payload_bits: List[float] = field(default_factory=list)
    generated_forward_payload_bits: List[float] = field(default_factory=list)
    generated_shots: List[float] = field(default_factory=list)
    generated_n_meas: List[float] = field(default_factory=list)
    generated_circuit_n_qubits: List[float] = field(default_factory=list)
    generated_circuit_depth: List[float] = field(default_factory=list)
    generated_circuit_1q_gates: List[float] = field(default_factory=list)
    generated_circuit_2q_gates: List[float] = field(default_factory=list)
    generated_circuit_param_dim: List[float] = field(default_factory=list)
    generated_circuit_qexec_slots: List[float] = field(default_factory=list)
    generated_circuit_reference_qexec_slots: List[float] = field(default_factory=list)
    generated_circuit_reference_shots: List[float] = field(default_factory=list)
    generated_circuit_fidelity: List[float] = field(default_factory=list)
    generated_circuit_type_counts: Dict[str, int] = field(default_factory=dict)
    generated_kmax: List[float] = field(default_factory=list)
    completed_loop_shots: List[float] = field(default_factory=list)
    completed_loop_payload_bits: List[float] = field(default_factory=list)
    completed_loop_qexec_slots: List[float] = field(default_factory=list)
    completed_loop_reference_shots: List[float] = field(default_factory=list)
    completed_loop_quantum_fidelity: List[float] = field(default_factory=list)
    completed_loop_circuit_type_counts: Dict[str, int] = field(default_factory=dict)
    completed_loop_shots_by_type: Dict[str, Dict[int, int]] = field(default_factory=dict)
    channel_samples: int = 0
    blocked_qpu_samples: int = 0
    total_qpu_channel_samples: int = 0
    trace: List[Dict] = field(default_factory=list)

    def add_slot_reward(self, reward: float) -> None:
        self.total_reward += reward
        self.slot_rewards.append(float(reward))

    def add_dense_delay_reward(self, reward: float) -> None:
        if reward != 0.0:
            self.dense_delay_rewards.append(float(reward))

    def record_workflow_release(self, workflow: Any) -> None:
        if workflow.is_loop:
            self.released_loop_workflows += 1
        else:
            self.released_open_workflows += 1

        self.generated_kmax.append(float(workflow.kmax))
        self.generated_rounds += len(workflow.round_specs)
        for spec in workflow.round_specs:
            self.generated_payload_bits.append(float(spec.b_r_bits))
            self.generated_forward_payload_bits.append(float(spec.b_f_bits))
            self.generated_shots.append(float(spec.shots))
            self.generated_n_meas.append(float(spec.n_meas))
            if getattr(spec, "circuit", None) is not None:
                circuit = spec.circuit
                self.generated_circuit_n_qubits.append(float(circuit.n_qubits))
                self.generated_circuit_depth.append(float(circuit.depth))
                self.generated_circuit_1q_gates.append(float(circuit.n_1q_gates))
                self.generated_circuit_2q_gates.append(float(circuit.n_2q_gates))
                self.generated_circuit_param_dim.append(float(circuit.param_dim))
                self.generated_circuit_qexec_slots.append(float(spec.qexec_slots))
                self.generated_circuit_reference_qexec_slots.append(
                    float(spec.reference_qexec_slots)
                )
                self.generated_circuit_reference_shots.append(float(spec.reference_shots))
                self.generated_circuit_fidelity.append(
                    float(getattr(spec, "quantum_fidelity", 1.0))
                )
                circuit_type = str(circuit.circuit_type)
                self.generated_circuit_type_counts[circuit_type] = (
                    self.generated_circuit_type_counts.get(circuit_type, 0) + 1
                )

    def record_channel_snapshot(self, snapshot: Any) -> None:
        blockage = snapshot.blockage
        self.channel_samples += 1
        self.blocked_qpu_samples += int(sum(int(x) for x in blockage))
        self.total_qpu_channel_samples += len(blockage)

    def record_open_completion(
        self,
        reward: float,
        t_f: Optional[float],
        t_r: float,
        t_round: float,
        violated_r: bool,
        violated_round: bool,
    ) -> None:
        self.open_workflows_completed += 1
        self.terminated_workflows += 1
        self.open_rewards.append(float(reward))
        self.total_return_events += 1
        self.total_round_events += 1
        if t_f is not None:
            self.forward_latencies_s.append(float(t_f))
        self.return_latencies_s.append(float(t_r))
        self.round_latencies_s.append(float(t_round))
        if violated_r:
            self.return_deadline_violations += 1
        if violated_round:
            self.round_deadline_violations += 1

    def record_loop_round(
        self,
        reward: float,
        progress: float,
        shots: int,
        payload_bits: float,
        qexec_slots: int,
        t_f: Optional[float],
        t_r: float,
        t_round: float,
        violated_r: bool,
        violated_round: bool,
        terminated_workflow: bool,
        stopped_early: bool,
        forced_at_kmax: bool,
        circuit_type: Optional[str] = None,
        reference_shots: int = 0,
        quantum_fidelity: float = 1.0,
    ) -> None:
        self.loop_rounds_completed += 1
        self.loop_rewards.append(float(reward))
        self.loop_progresses.append(float(progress))
        self.completed_loop_shots.append(float(shots))
        self.completed_loop_payload_bits.append(float(payload_bits))
        self.completed_loop_qexec_slots.append(float(qexec_slots))
        self.completed_loop_reference_shots.append(float(reference_shots))
        self.completed_loop_quantum_fidelity.append(float(quantum_fidelity))
        if circuit_type is not None:
            circuit_type_key = str(circuit_type)
            shots_key = int(shots)
            self.completed_loop_circuit_type_counts[circuit_type_key] = (
                self.completed_loop_circuit_type_counts.get(circuit_type_key, 0) + 1
            )
            type_shots = self.completed_loop_shots_by_type.setdefault(circuit_type_key, {})
            type_shots[shots_key] = type_shots.get(shots_key, 0) + 1
        self.total_return_events += 1
        self.total_round_events += 1
        if t_f is not None:
            self.forward_latencies_s.append(float(t_f))
        self.return_latencies_s.append(float(t_r))
        self.round_latencies_s.append(float(t_round))
        if violated_r:
            self.return_deadline_violations += 1
        if violated_round:
            self.round_deadline_violations += 1
        if terminated_workflow:
            self.terminated_workflows += 1
        if stopped_early:
            self.stopped_loop_workflows += 1
        if forced_at_kmax:
            self.max_round_forced_terminations += 1

    def maybe_add_trace(self, record: Dict, enabled: bool, max_len: int) -> None:
        if enabled and len(self.trace) < max_len:
            self.trace.append(record)

    def summary(self) -> Dict[str, float]:
        def mean_or_zero(xs: List[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        completed_shot_counts: Dict[int, int] = {}
        for value in self.completed_loop_shots:
            shot_value = int(round(value))
            completed_shot_counts[shot_value] = completed_shot_counts.get(shot_value, 0) + 1

        summary = {
            "total_reward": self.total_reward,
            "mean_slot_reward": mean_or_zero(self.slot_rewards),
            "mean_dense_delay_reward": mean_or_zero(self.dense_delay_rewards),
            "total_dense_delay_reward": sum(self.dense_delay_rewards),
            "open_workflows_completed": float(self.open_workflows_completed),
            "loop_rounds_completed": float(self.loop_rounds_completed),
            "terminated_workflows": float(self.terminated_workflows),
            "stopped_loop_workflows": float(self.stopped_loop_workflows),
            "max_round_forced_terminations": float(self.max_round_forced_terminations),
            "released_open_workflows": float(self.released_open_workflows),
            "released_loop_workflows": float(self.released_loop_workflows),
            "released_workflows": float(
                self.released_open_workflows + self.released_loop_workflows
            ),
            "generated_rounds": float(self.generated_rounds),
            "mean_generated_kmax": mean_or_zero(self.generated_kmax),
            "mean_generated_return_payload_bits": mean_or_zero(self.generated_payload_bits),
            "mean_generated_forward_payload_bits": mean_or_zero(
                self.generated_forward_payload_bits
            ),
            "mean_generated_shots": mean_or_zero(self.generated_shots),
            "mean_generated_n_meas": mean_or_zero(self.generated_n_meas),
            "mean_generated_circuit_n_qubits": mean_or_zero(self.generated_circuit_n_qubits),
            "mean_generated_circuit_depth": mean_or_zero(self.generated_circuit_depth),
            "mean_generated_circuit_1q_gates": mean_or_zero(self.generated_circuit_1q_gates),
            "mean_generated_circuit_2q_gates": mean_or_zero(self.generated_circuit_2q_gates),
            "mean_generated_circuit_param_dim": mean_or_zero(self.generated_circuit_param_dim),
            "mean_generated_circuit_qexec_slots": mean_or_zero(self.generated_circuit_qexec_slots),
            "mean_generated_circuit_reference_qexec_slots": mean_or_zero(
                self.generated_circuit_reference_qexec_slots
            ),
            "mean_generated_circuit_reference_shots": mean_or_zero(
                self.generated_circuit_reference_shots
            ),
            "mean_generated_circuit_fidelity": mean_or_zero(self.generated_circuit_fidelity),
            "mean_completed_loop_shots": mean_or_zero(self.completed_loop_shots),
            "std_completed_loop_shots": (
                (
                    sum(
                        (x - mean_or_zero(self.completed_loop_shots)) ** 2
                        for x in self.completed_loop_shots
                    )
                    / len(self.completed_loop_shots)
                )
                ** 0.5
                if self.completed_loop_shots
                else 0.0
            ),
            "min_completed_loop_shots": min(self.completed_loop_shots)
            if self.completed_loop_shots
            else 0.0,
            "max_completed_loop_shots": max(self.completed_loop_shots)
            if self.completed_loop_shots
            else 0.0,
            "unique_completed_loop_shots": float(
                len({int(round(x)) for x in self.completed_loop_shots})
            ),
            "mean_completed_loop_payload_bits": mean_or_zero(self.completed_loop_payload_bits),
            "mean_completed_loop_qexec_slots": mean_or_zero(self.completed_loop_qexec_slots),
            "mean_completed_loop_reference_shots": mean_or_zero(
                self.completed_loop_reference_shots
            ),
            "mean_completed_loop_quantum_fidelity": mean_or_zero(
                self.completed_loop_quantum_fidelity
            ),
            "mean_blockage_ratio": (
                self.blocked_qpu_samples / self.total_qpu_channel_samples
                if self.total_qpu_channel_samples
                else 0.0
            ),
            "mean_forward_latency_s": mean_or_zero(self.forward_latencies_s),
            "mean_return_latency_s": mean_or_zero(self.return_latencies_s),
            "mean_round_latency_s": mean_or_zero(self.round_latencies_s),
            "mean_loop_progress": mean_or_zero(self.loop_progresses),
            "mean_open_reward": mean_or_zero(self.open_rewards),
            "mean_loop_reward": mean_or_zero(self.loop_rewards),
            "return_deadline_violations": float(self.return_deadline_violations),
            "round_deadline_violations": float(self.round_deadline_violations),
            "total_return_events": float(self.total_return_events),
            "total_round_events": float(self.total_round_events),
            "return_deadline_violation_rate": (
                self.return_deadline_violations / self.total_return_events
                if self.total_return_events
                else 0.0
            ),
            "round_deadline_violation_rate": (
                self.round_deadline_violations / self.total_round_events
                if self.total_round_events
                else 0.0
            ),
        }
        total_completed_loop_shots = max(1, len(self.completed_loop_shots))
        for shots, count in sorted(completed_shot_counts.items()):
            summary[f"completed_loop_shots_count_{shots}"] = float(count)
            summary[f"completed_loop_shots_share_{shots}"] = float(
                count / total_completed_loop_shots
            )
        total_generated_circuit = max(1, sum(self.generated_circuit_type_counts.values()))
        for circuit_type, count in sorted(self.generated_circuit_type_counts.items()):
            summary[f"generated_circuit_type_count_{circuit_type}"] = float(count)
            summary[f"generated_circuit_type_share_{circuit_type}"] = float(
                count / total_generated_circuit
            )
        total_completed_circuit = max(1, sum(self.completed_loop_circuit_type_counts.values()))
        for circuit_type, count in sorted(self.completed_loop_circuit_type_counts.items()):
            summary[f"completed_loop_circuit_type_count_{circuit_type}"] = float(count)
            summary[f"completed_loop_circuit_type_share_{circuit_type}"] = float(
                count / total_completed_circuit
            )
        for circuit_type, shot_counts in sorted(self.completed_loop_shots_by_type.items()):
            total_type_shots = max(1, sum(shot_counts.values()))
            for shots, count in sorted(shot_counts.items()):
                summary[f"completed_loop_shots_count_{circuit_type}_{shots}"] = float(count)
                summary[f"completed_loop_shots_share_{circuit_type}_{shots}"] = float(
                    count / total_type_shots
                )
        return summary
