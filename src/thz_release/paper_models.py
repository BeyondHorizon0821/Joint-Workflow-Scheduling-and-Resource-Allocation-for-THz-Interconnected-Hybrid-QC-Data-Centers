"""Deterministic inference for the paper's 4-QPU classical and quantum actors.

Both actors use exactly the same 174-dimensional observation layout. The
attention and statevector encoders each take 48 inputs per QPU. A stored
critic accompanies each policy for the paper's parameter counts. Action
selection never uses its output.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from thz_qpu_sim.action import SchedulerAction
from thz_qpu_sim.config import SystemConfig
from thz_qpu_sim.workflow import Stage

STAGE_ORDER = [
    Stage.IDLE.value,
    Stage.PRE.value,
    Stage.FWD_TX.value,
    Stage.QEXEC.value,
    Stage.RET_TX.value,
    Stage.POST.value,
    Stage.DECISION.value,
]
CIRCUIT_QPU_FEATURE_DIM = 3
CIRCUIT_FIDELITY_FEATURE_DIM = 1
BASE_QPU_NUMERIC_FEATURE_DIM = 19
QPU_NUMERIC_OFFSET = len(STAGE_ORDER) + 3
QPU_FWD_STAGE_IDX = STAGE_ORDER.index(Stage.FWD_TX.value)
QPU_RET_STAGE_IDX = STAGE_ORDER.index(Stage.RET_TX.value)
QPU_DECISION_STAGE_IDX = STAGE_ORDER.index(Stage.DECISION.value)
QPU_U_RATIO_IDX = QPU_NUMERIC_OFFSET + 2
QPU_FORWARD_BACKLOG_IDX = QPU_NUMERIC_OFFSET + 5
QPU_RETURN_BACKLOG_IDX = QPU_NUMERIC_OFFSET + 6
QPU_ELAPSED_RETURN_IDX = QPU_NUMERIC_OFFSET + 16
QPU_ROUND_SLACK_IDX = QPU_NUMERIC_OFFSET + 18


def _one_hot(value: object, choices: List[object]) -> List[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _clip(value: float, low: float = -5.0, high: float = 5.0) -> float:
    return float(np.clip(value, low, high))


def reference_shots_indices(obs: Dict, cfg: SystemConfig) -> np.ndarray:
    indices = np.full(cfg.n_qpu, cfg.reference_shots_idx, dtype=np.int64)
    for i, q in enumerate(obs["qpu_states"]):
        value = int(q.get("reference_shots") or cfg.reference_shots)
        try:
            indices[i] = cfg.shots_idx_for_value(value)
        except ValueError:
            indices[i] = cfg.reference_shots_idx
    return indices


def qpu_observation_feature_dim(cfg: SystemConfig) -> int:
    circuit_dim = 0
    observe_circuit = bool(
        getattr(cfg, "enable_circuit_workloads", False)
        and getattr(cfg, "rl_observe_circuit_context", True)
    )
    if observe_circuit:
        circuit_dim = CIRCUIT_QPU_FEATURE_DIM
        if bool(
            getattr(cfg, "enable_circuit_fidelity", False)
            and getattr(cfg, "rl_observe_quantum_fidelity", True)
        ):
            circuit_dim += CIRCUIT_FIDELITY_FEATURE_DIM
    return len(STAGE_ORDER) + 3 + BASE_QPU_NUMERIC_FEATURE_DIM + circuit_dim


def _max_circuit_deadline_slots(
    cfg: SystemConfig, max_q: int, max_pre: int, max_post: int
) -> Tuple[int, int]:
    max_shots = max(cfg.shots_choices) if cfg.shots_choices else 1
    max_return_payload = float(cfg.payload_scale_cu * cfg.circuit_max_n_qubits * max_shots)
    max_template_payload = (
        cfg.circuit_ir_bits_per_1q_gate * cfg.circuit_max_gates
        + cfg.circuit_ir_bits_per_2q_gate * cfg.circuit_max_gates
        + cfg.circuit_param_bits * cfg.circuit_max_param_dim
        + 2.0 * cfg.circuit_round_config_bits
    )
    mean_snr_lin = 10.0 ** (float(np.mean(cfg.gamma_ref_db_per_subband)) / 10.0)
    rate_per_subband = cfg.subband_width_hz * math.log2(1.0 + mean_snr_lin)
    total_rate = max(rate_per_subband * cfg.n_subbands * 0.5, 1.0)
    max_return_slots = max(1, int(math.ceil(max_return_payload / (total_rate * cfg.dt))))
    max_forward_slots = max(1, int(math.ceil(max_template_payload / (total_rate * cfg.dt))))

    max_return_deadline = max(
        int(
            math.ceil(
                cfg.circuit_return_deadline_margin_loop
                + cfg.circuit_return_deadline_slack_loop * max_return_slots
            )
        ),
        int(
            math.ceil(
                cfg.circuit_return_deadline_margin_open
                + cfg.circuit_return_deadline_slack_open * max_return_slots
            )
        ),
    )
    max_round_deadline = max(
        int(
            math.ceil(
                cfg.circuit_round_deadline_margin_loop
                + cfg.circuit_round_deadline_slack_loop
                * (max_pre + max_forward_slots + max_q + max_return_slots + max_post)
            )
        ),
        int(
            math.ceil(
                cfg.circuit_round_deadline_margin_open
                + cfg.circuit_round_deadline_slack_open
                * (max_pre + max_forward_slots + max_q + max_return_slots + max_post)
            )
        ),
    )
    return max_return_deadline, max_round_deadline


def observation_dim(cfg: SystemConfig) -> int:
    channel_dim = cfg.n_qpu * cfg.n_subbands * 2 + cfg.n_qpu * 2 + 2
    return channel_dim + cfg.n_qpu * qpu_observation_feature_dim(cfg)


def flatten_observation(obs: Dict, cfg: SystemConfig) -> np.ndarray:
    """Convert the environment dictionary observation into a fixed vector."""
    features: List[float] = []

    snr_db = np.asarray(obs["snr_db"], dtype=np.float32)
    rates_bps = np.asarray(obs["rates_bps"], dtype=np.float32)
    blockage = np.asarray(obs["blockage"], dtype=np.float32)
    fading_db = np.asarray(obs["fading_db"], dtype=np.float32)

    features.extend(np.clip(snr_db / 40.0, -2.0, 2.0).reshape(-1).tolist())
    features.extend((np.log1p(rates_bps) / 30.0).reshape(-1).tolist())
    features.extend(blockage.reshape(-1).tolist())
    features.extend(np.clip(fading_db / 10.0, -2.0, 2.0).reshape(-1).tolist())
    features.extend(
        [
            float(obs["pf_total"]) / max(1.0, cfg.n_subbands * cfg.power_ref_per_subband),
            float(obs["pr_total"]) / max(1.0, cfg.n_subbands * cfg.power_ref_per_subband),
        ]
    )

    max_kmax = max(cfg.kmax_choices) if cfg.kmax_choices else 1
    max_n_meas = max(cfg.n_meas_choices) if cfg.n_meas_choices else 1
    if bool(getattr(cfg, "enable_circuit_workloads", False)):
        max_n_meas = int(cfg.circuit_max_n_qubits)
    max_shots = max(cfg.shots_choices) if cfg.shots_choices else 1
    max_payload = max(1.0, cfg.payload_scale_cu * max_n_meas * max_shots)
    max_pre = max(cfg.pre_slots_open[1], cfg.pre_slots_loop[1], 1)
    max_q = max(cfg.qexec_slots_open[1], cfg.qexec_slots_loop[1], 1)
    if bool(getattr(cfg, "enable_circuit_workloads", False)):
        max_q = max(max_q, int(cfg.circuit_max_qexec_slots))
    max_post = max(cfg.post_slots_open[1], cfg.post_slots_loop[1], 1)
    max_deadline = max(
        cfg.return_deadline_small_open,
        cfg.return_deadline_medium_open,
        cfg.return_deadline_large_open,
        cfg.return_deadline_small_loop,
        cfg.return_deadline_medium_loop,
        cfg.return_deadline_large_loop,
        1,
    )
    max_round_deadline_slots = max_deadline + max_pre + max_q + max_post + 20
    if bool(getattr(cfg, "enable_circuit_workloads", False)):
        circuit_return_deadline, circuit_round_deadline = _max_circuit_deadline_slots(
            cfg,
            max_q=max_q,
            max_pre=max_pre,
            max_post=max_post,
        )
        max_deadline = max(max_deadline, circuit_return_deadline)
        max_round_deadline_slots = max(max_round_deadline_slots, circuit_round_deadline)
    max_round_deadline_s = cfg.dt * max_round_deadline_slots
    max_delta_u = cfg.utility_a * max(1.0, np.log1p(float(max_shots)))

    observe_circuit = bool(
        getattr(cfg, "enable_circuit_workloads", False)
        and getattr(cfg, "rl_observe_circuit_context", True)
    )
    observe_fidelity = bool(
        observe_circuit
        and getattr(cfg, "enable_circuit_fidelity", False)
        and getattr(cfg, "rl_observe_quantum_fidelity", True)
    )

    for q in obs["qpu_states"]:
        features.extend(_one_hot(q["stage"], STAGE_ORDER))
        features.extend(_one_hot(q["workflow_type"], [None, "o", "l"]))

        stop_threshold = float(q["stop_threshold"])
        u_eff = float(q["u_eff"])
        threshold_scale = max(1.0, stop_threshold)

        circuit_threshold = stop_threshold if observe_circuit else 0.0
        circuit_n_meas = float(q["n_meas"]) if observe_circuit else 0.0
        circuit_shots = float(q["shots"]) if observe_circuit else 0.0
        circuit_reference_shots = float(q["reference_shots"]) if observe_circuit else 0.0
        if not observe_circuit:
            circuit_delta_u = 0.0
        elif observe_fidelity:
            circuit_delta_u = float(q["delta_u"])
        else:
            circuit_delta_u = float(q.get("ideal_delta_u", q["delta_u"]))

        numeric = [
            float(q["kmax"]) / max_kmax,
            float(q["current_round_idx"]) / max_kmax,
            _clip(u_eff / threshold_scale, 0.0, 2.0),
            _clip(circuit_threshold / (max_delta_u * max_kmax), 0.0, 5.0),
            float(bool(q["eligible_to_stop"])),
            _clip(float(q["q_f_bits"]) / max_payload, 0.0, 5.0),
            _clip(float(q["q_r_bits"]) / max_payload, 0.0, 5.0),
            float(q["l_pre"]) / max_pre,
            float(q["l_q"]) / max_q,
            float(q["l_post"]) / max_post,
            circuit_n_meas / max_n_meas,
            circuit_shots / max_shots,
            circuit_reference_shots / max_shots,
            _clip(circuit_delta_u / max_delta_u, 0.0, 5.0),
            float(q["return_deadline_slots"]) / max_deadline,
            float(q["round_deadline_slots"]) / max_round_deadline_slots,
            _clip(float(q["elapsed_return_s"]) / max_round_deadline_s, 0.0, 5.0),
            _clip(float(q["elapsed_round_s"]) / max_round_deadline_s, 0.0, 5.0),
            _clip(float(q["slack_round_s"]) / max_round_deadline_s, -5.0, 5.0),
        ]
        features.extend(numeric)
        if observe_circuit:
            circuit_numeric = [
                _clip(float(q.get("reference_b_f_bits", 0.0)) / max_payload, 0.0, 5.0),
                _clip(float(q.get("reference_b_r_bits", 0.0)) / max_payload, 0.0, 5.0),
                float(q.get("reference_qexec_slots", 0)) / max(1.0, float(max_q)),
            ]
            if observe_fidelity:
                circuit_numeric.append(_clip(float(q.get("quantum_fidelity", 1.0)), 0.0, 1.0))
            features.extend(circuit_numeric)

    out = np.asarray(features, dtype=np.float32)
    expected_dim = observation_dim(cfg)
    if out.shape != (expected_dim,):
        raise ValueError(f"Flattened observation has shape {out.shape}, expected {(expected_dim,)}")
    return out


def action_masks(obs: Dict, cfg: SystemConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return masks for compact RL actions.

    tx_mask has shape [n_subbands, n_qpu + 1], where 0 means idle and
    1..n_qpu choose a QPU. stop_mask has shape [n_qpu, 2], with columns
    continue and stop. shots_mask has shape [n_qpu, n_shots].
    """
    tx_mask = np.zeros((cfg.n_subbands, cfg.n_qpu + 1), dtype=np.bool_)
    waiting_tx_qpus: List[int] = []

    for i, q in enumerate(obs["qpu_states"]):
        if q["stage"] in {Stage.FWD_TX.value, Stage.RET_TX.value}:
            waiting_tx_qpus.append(i)

    if waiting_tx_qpus:
        for i in waiting_tx_qpus:
            tx_mask[:, i + 1] = True
    else:
        tx_mask[:, 0] = True

    stop_mask = np.zeros((cfg.n_qpu, 2), dtype=np.bool_)
    stop_mask[:, 0] = True
    for i, q in enumerate(obs["qpu_states"]):
        if q["stage"] == Stage.DECISION.value and q["eligible_to_stop"]:
            stop_mask[i, 1] = True

    shots_mask = np.zeros((cfg.n_qpu, len(cfg.shots_choices)), dtype=np.bool_)
    ref_indices = reference_shots_indices(obs, cfg)
    shots_mask[np.arange(cfg.n_qpu), ref_indices] = True
    if cfg.adaptive_loop_shots:
        for i, q in enumerate(obs["qpu_states"]):
            has_next_loop_round = (
                q["stage"] == Stage.DECISION.value
                and q["workflow_type"] == "l"
                and int(q["current_round_idx"]) < int(q["kmax"])
            )
            if has_next_loop_round:
                shots_mask[i, :] = True

    return tx_mask, stop_mask, shots_mask


def compact_to_scheduler_action(
    tx_choices: np.ndarray,
    stop_choices: np.ndarray,
    shots_choices: np.ndarray,
    power_share_f: np.ndarray,
    power_share_r: np.ndarray,
    obs: Dict,
    cfg: SystemConfig,
) -> SchedulerAction:
    action = SchedulerAction.empty(cfg.n_qpu, cfg.n_subbands)

    for m, choice in enumerate(tx_choices.tolist()):
        if choice <= 0:
            continue
        qpu_id = int(choice) - 1
        if not 0 <= qpu_id < cfg.n_qpu:
            continue
        q_state = obs["qpu_states"][qpu_id]
        if q_state["stage"] == Stage.FWD_TX.value:
            action.x_f[qpu_id, m] = 1
        elif q_state["stage"] == Stage.RET_TX.value:
            action.x_r[qpu_id, m] = 1

    for i, q in enumerate(obs["qpu_states"]):
        if q["stage"] == Stage.DECISION.value:
            action.u_stop[i] = int(stop_choices[i])
            action.shots_idx[i] = int(shots_choices[i])
        else:
            action.u_stop[i] = -1
            action.shots_idx[i] = -1

    action.power_share_f[:] = np.asarray(power_share_f, dtype=np.float32)
    action.power_share_r[:] = np.asarray(power_share_r, dtype=np.float32)
    return action


def _power_active_masks_from_tx(
    tx_choices: np.ndarray, obs: Dict, cfg: SystemConfig
) -> Tuple[np.ndarray, np.ndarray]:
    active_f = np.zeros(cfg.n_qpu, dtype=np.bool_)
    active_r = np.zeros(cfg.n_qpu, dtype=np.bool_)
    for choice in tx_choices.tolist():
        if choice <= 0:
            continue
        qpu_id = int(choice) - 1
        if not 0 <= qpu_id < cfg.n_qpu:
            continue
        q_state = obs["qpu_states"][qpu_id]
        if q_state["stage"] == Stage.FWD_TX.value:
            active_f[qpu_id] = True
        elif q_state["stage"] == Stage.RET_TX.value:
            active_r[qpu_id] = True
    return active_f, active_r


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1.0e9)


class SchedulingNetwork(nn.Module):
    """Common observations, pairwise link features, and autoregressive decoding."""

    def _split_observation(
        self, obs_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = obs_tensor.shape[0]
        n = self.n_qpu
        m = self.n_subbands
        snr = obs_tensor[:, : n * m].view(batch_size, n, m)
        rates_start = n * m
        rates = obs_tensor[:, rates_start : rates_start + n * m].view(batch_size, n, m)
        blockage_start = n * m * 2
        blockage = obs_tensor[:, blockage_start : blockage_start + n].view(batch_size, n, 1)
        fading_start = blockage_start + n
        fading = obs_tensor[:, fading_start : fading_start + n].view(batch_size, n, 1)
        qpu_raw = obs_tensor[:, self.channel_dim :].view(batch_size, n, self.qpu_feature_dim)
        return snr, rates, blockage, fading, qpu_raw

    def _qpu_actor_inputs(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = obs_tensor.shape[0]
        n = self.n_qpu
        snr, rates, blockage, fading, qpu_raw = self._split_observation(obs_tensor)

        local_channel = torch.cat(
            [
                snr.mean(dim=-1, keepdim=True),
                snr.amax(dim=-1, keepdim=True),
                rates.mean(dim=-1, keepdim=True),
                rates.amax(dim=-1, keepdim=True),
                blockage,
                fading,
            ],
            dim=-1,
        )
        fwd_count = qpu_raw[:, :, QPU_FWD_STAGE_IDX].sum(dim=-1, keepdim=True) / max(1, n)
        ret_count = qpu_raw[:, :, QPU_RET_STAGE_IDX].sum(dim=-1, keepdim=True) / max(1, n)
        decision_count = qpu_raw[:, :, QPU_DECISION_STAGE_IDX].sum(dim=-1, keepdim=True) / max(1, n)
        q_f_mean = qpu_raw[:, :, QPU_FORWARD_BACKLOG_IDX].mean(dim=-1, keepdim=True)
        q_r_mean = qpu_raw[:, :, QPU_RETURN_BACKLOG_IDX].mean(dim=-1, keepdim=True)
        u_ratio_mean = qpu_raw[:, :, QPU_U_RATIO_IDX].mean(dim=-1, keepdim=True)
        elapsed_return_mean = qpu_raw[:, :, QPU_ELAPSED_RETURN_IDX].mean(dim=-1, keepdim=True)
        round_slack_min = qpu_raw[:, :, QPU_ROUND_SLACK_IDX].amin(dim=-1, keepdim=True)
        global_context = torch.cat(
            [
                fwd_count,
                ret_count,
                decision_count,
                q_f_mean,
                q_r_mean,
                u_ratio_mean,
                elapsed_return_mean,
                round_slack_min,
            ],
            dim=-1,
        )
        global_context = global_context.unsqueeze(1).expand(-1, n, -1)

        if n == 1:
            qpu_id = torch.zeros(batch_size, n, 1, dtype=obs_tensor.dtype, device=obs_tensor.device)
        else:
            qpu_id_values = torch.linspace(
                0.0, 1.0, n, dtype=obs_tensor.dtype, device=obs_tensor.device
            )
            qpu_id = qpu_id_values.view(1, n, 1).expand(batch_size, -1, -1)

        qpu_input = torch.cat([qpu_raw, local_channel, global_context, qpu_id], dim=-1)
        return qpu_input

    def _pair_features(
        self,
        obs_tensor: torch.Tensor,
        subband_idx: int,
        total_counts: torch.Tensor,
        direction_counts: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = obs_tensor.shape[0]
        n = self.n_qpu
        m = self.n_subbands
        snr, rates, blockage, fading, qpu_raw = self._split_observation(obs_tensor)

        if m == 1:
            subband_id = torch.zeros(
                batch_size, n, 1, dtype=obs_tensor.dtype, device=obs_tensor.device
            )
        else:
            subband_id = torch.full(
                (batch_size, n, 1),
                float(subband_idx) / float(m - 1),
                dtype=obs_tensor.dtype,
                device=obs_tensor.device,
            )
        direction = (qpu_raw[:, :, QPU_RET_STAGE_IDX] - qpu_raw[:, :, QPU_FWD_STAGE_IDX]).unsqueeze(
            -1
        )
        denom = float(max(1, m - 1))
        return torch.cat(
            [
                snr[:, :, subband_idx].unsqueeze(-1),
                rates[:, :, subband_idx].unsqueeze(-1),
                blockage,
                fading,
                subband_id,
                direction,
                total_counts.unsqueeze(-1) / denom,
                direction_counts.unsqueeze(-1) / denom,
            ],
            dim=-1,
        )

    def _tx_logits(self, qpu_h: torch.Tensor, obs_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = obs_tensor.shape[0]
        total_counts = torch.zeros(
            batch_size, self.n_qpu, dtype=obs_tensor.dtype, device=obs_tensor.device
        )
        direction_counts = torch.zeros_like(total_counts)
        logits = [
            self._tx_step_logits(qpu_h, obs_tensor, subband_idx, total_counts, direction_counts)
            for subband_idx in range(self.n_subbands)
        ]
        return torch.stack(logits, dim=1)

    def choose_subbands(self, features, observation, feasible):
        """Decode from low to high frequency, conditioning on earlier assignments."""
        counts = observation.new_zeros(observation.shape[0], self.n_qpu)
        choices = []
        for band in range(self.n_subbands):
            # A QPU's transmission direction is fixed for the entire slot.
            logits = self._tx_step_logits(features, observation, band, counts, counts)
            action = _masked_logits(logits, feasible[:, band, :]).argmax(dim=-1)
            choices.append(action)
            chosen = (action > 0).to(observation.dtype).unsqueeze(-1)
            selected = (action - 1).clamp(min=0)
            counts = counts + F.one_hot(selected, self.n_qpu).to(observation.dtype) * chosen
        return torch.stack(choices, dim=1)


class ClassicalActorCritic(SchedulingNetwork):
    """Separate attention encoders for communication and shot decisions."""

    def __init__(self, obs_dim, n_qpu, n_subbands, shots_values, qpu_feature_dim, hidden_dim=128):
        super().__init__()
        n_shots = len(shots_values)
        self.n_qpu = n_qpu
        self.n_subbands = n_subbands
        self.n_shots = n_shots
        self.qpu_feature_dim = qpu_feature_dim
        self.channel_dim = n_qpu * n_subbands * 2 + n_qpu * 2 + 2
        if obs_dim != self.channel_dim + n_qpu * self.qpu_feature_dim:
            raise ValueError("ClassicalActorCritic received inconsistent observation dimensions")

        self.local_channel_dim = 6
        self.global_context_dim = 8
        self.qpu_input_dim = (
            self.qpu_feature_dim + self.local_channel_dim + self.global_context_dim + 1
        )

        self.qpu_encoder = nn.Sequential(
            nn.Linear(self.qpu_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        attn_heads = 4 if hidden_dim % 4 == 0 else 1
        self.qpu_attention = nn.MultiheadAttention(hidden_dim, attn_heads, batch_first=True)
        self.qpu_norm = nn.LayerNorm(hidden_dim)

        self.decision_encoder = nn.Sequential(
            nn.Linear(self.qpu_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.decision_attention = nn.MultiheadAttention(hidden_dim, attn_heads, batch_first=True)
        self.decision_norm = nn.LayerNorm(hidden_dim)

        self.tx_pair_head = nn.Sequential(
            nn.Linear(hidden_dim + 8, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )
        self.idle_logit = nn.Parameter(torch.zeros(n_subbands))
        self.power_f_head = nn.Linear(hidden_dim, 1)
        self.power_r_head = nn.Linear(hidden_dim, 1)
        self.stop_head = nn.Linear(hidden_dim, 2)
        # The original state dictionary also retains the unused direct shots head.
        self.shots_head = nn.Linear(hidden_dim, n_shots)
        max_shots = max(1.0, float(max(shots_values)))
        normalized = torch.as_tensor(shots_values, dtype=torch.float32) / max_shots
        self.register_buffer("shots_action_values", normalized, persistent=False)
        self.shots_candidate_head = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )

        self.critic_backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)

    def _qpu_actor_features(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = obs_tensor.shape[0]
        qpu_input = self._qpu_actor_inputs(obs_tensor)
        qpu_h = self.qpu_encoder(
            qpu_input.reshape(batch_size * self.n_qpu, self.qpu_input_dim)
        ).view(batch_size, self.n_qpu, -1)
        attn_h, _ = self.qpu_attention(qpu_h, qpu_h, qpu_h, need_weights=False)
        return self.qpu_norm(qpu_h + attn_h)

    def _decision_actor_features(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        batch_size = obs_tensor.shape[0]
        qpu_input = self._qpu_actor_inputs(obs_tensor)
        decision_h = self.decision_encoder(
            qpu_input.reshape(batch_size * self.n_qpu, self.qpu_input_dim)
        ).view(batch_size, self.n_qpu, -1)
        attn_h, _ = self.decision_attention(decision_h, decision_h, decision_h, need_weights=False)
        return self.decision_norm(decision_h + attn_h)

    def _tx_step_logits(self, qpu_h, obs_tensor, subband_idx, total_counts, direction_counts):
        batch_size = obs_tensor.shape[0]
        n = self.n_qpu
        pair_features = self._pair_features(obs_tensor, subband_idx, total_counts, direction_counts)
        tx_input = torch.cat([qpu_h, pair_features], dim=-1)
        qpu_scores = self.tx_pair_head(tx_input.reshape(batch_size * n, -1)).view(batch_size, n)
        idle_logits = self.idle_logit[subband_idx].view(1, 1).expand(batch_size, -1)
        return torch.cat([idle_logits, qpu_scores], dim=-1)

    def forward(self, obs_tensor, tx_mask=None):
        qpu_h = self._qpu_actor_features(obs_tensor)
        decision_h = self._decision_actor_features(obs_tensor)
        if tx_mask is None:
            tx = self._tx_logits(qpu_h, obs_tensor)
        else:
            tx = self.choose_subbands(qpu_h, obs_tensor, tx_mask)
        power_f_alpha = F.softplus(self.power_f_head(qpu_h).squeeze(-1)) + 1.0e-4
        power_r_alpha = F.softplus(self.power_r_head(qpu_h).squeeze(-1)) + 1.0e-4
        stop_logits = self.stop_head(decision_h)
        action_values = self.shots_action_values.to(
            dtype=decision_h.dtype, device=decision_h.device
        )
        action_features = torch.stack(
            [action_values, torch.log(action_values.clamp_min(1.0e-6))], dim=-1
        )
        expanded_h = decision_h.unsqueeze(2).expand(-1, -1, self.n_shots, -1)
        expanded_actions = action_features.view(1, 1, self.n_shots, 2).expand(
            decision_h.shape[0], self.n_qpu, -1, -1
        )
        shots_logits = self.shots_candidate_head(
            torch.cat([expanded_h, expanded_actions], dim=-1)
        ).squeeze(-1)
        return tx, stop_logits, shots_logits, power_f_alpha, power_r_alpha


class ReuploadQuantumCircuit(nn.Module):
    """RY data uploads, trainable RZ-RY-RZ rotations and a CNOT ring.

    The circuit uploads every input coordinate without a learned projection.
    Wire zero is the most significant basis-state bit.
    Each upload uses one layer of variational rotations followed by a CNOT ring.
    """

    def __init__(self, input_dim, n_qubits=8, outputs=None, tail_reuploads=0):
        super().__init__()
        self.input_dim = input_dim
        self.n_qubits = n_qubits
        self.layers = 1
        self.tail_features = 2 if tail_reuploads else 0
        self.tail_reuploads = tail_reuploads
        self.tail_scale = math.pi
        self.input_scale = math.pi / 5
        self.base_uploads = math.ceil(input_dim / n_qubits)
        self.uploads = self.base_uploads + tail_reuploads
        self.angles = nn.Parameter(torch.zeros(self.uploads, self.layers, n_qubits, 3))
        basis = torch.arange(2**n_qubits, dtype=torch.long)
        permutations, signs = [], []
        for wire in range(n_qubits):
            control, target = n_qubits - 1 - wire, n_qubits - 1 - ((wire + 1) % n_qubits)
            permutations.append(basis ^ (((basis >> control) & 1) << target))
            signs.append(1.0 - 2.0 * ((basis >> (n_qubits - 1 - wire)) & 1).float())
        self.outputs = len(signs) if outputs is None else outputs
        if not 1 <= self.outputs <= len(signs):
            raise ValueError("Invalid observable count")
        self.register_buffer("cnot_permutations", torch.stack(permutations), persistent=False)
        self.register_buffer("z_signs", torch.stack(signs[: self.outputs]), persistent=False)

    def _ry(self, state, angle, wire):
        shape = (state.shape[0], 2**wire, 2, 2 ** (self.n_qubits - wire - 1))
        zero, one = state.reshape(shape).unbind(2)
        cosine = torch.cos(angle / 2).reshape(-1, 1, 1)
        sine = torch.sin(angle / 2).reshape(-1, 1, 1)
        return torch.stack((cosine * zero - sine * one, sine * zero + cosine * one), 2).reshape_as(
            state
        )

    def _rz(self, state, angle, wire):
        shape = (state.shape[0], 2**wire, 2, 2 ** (self.n_qubits - wire - 1))
        zero, one = state.reshape(shape).unbind(2)
        phase = torch.polar(torch.ones_like(angle), -angle / 2).reshape(-1, 1, 1)
        return torch.stack((phase * zero, phase.conj() * one), 2).reshape_as(state)

    def statevector(self, inputs, initial_state=None):
        if inputs.ndim != 2 or inputs.shape[-1] != self.input_dim:
            raise ValueError(f"Expected [batch, {self.input_dim}] quantum input")
        dtype = torch.complex128 if inputs.dtype == torch.float64 else torch.complex64
        if initial_state is None:
            basis = torch.arange(2**self.n_qubits, device=inputs.device)
            state = (basis == 0).to(dtype).expand(inputs.shape[0], -1)
        else:
            if initial_state.shape != (inputs.shape[0], 2**self.n_qubits):
                raise ValueError("Initial quantum state shape differs")
            state = initial_state.to(dtype)
        for upload in range(self.uploads):
            for wire in range(self.n_qubits):
                if upload < self.base_uploads:
                    coordinate = upload * self.n_qubits + wire
                    if coordinate < self.input_dim:
                        state = self._ry(state, self.input_scale * inputs[:, coordinate], wire)
                elif wire < self.tail_features:
                    coordinate = self.input_dim - self.tail_features + wire
                    state = self._ry(state, self.tail_scale * inputs[:, coordinate], wire)
            for layer in range(self.layers):
                for wire in range(self.n_qubits):
                    phi, theta, omega = self.angles[upload, layer, wire].unbind()
                    state = self._rz(state, phi, wire)
                    state = self._ry(state, theta, wire)
                    state = self._rz(state, omega, wire)
                for wire in range(self.n_qubits):
                    state = state.index_select(1, self.cnot_permutations[wire])
        return state

    def expectations(self, state, dtype):
        probabilities = state.real.square() + state.imag.square()
        return probabilities @ self.z_signs.to(dtype).T

    def forward(self, inputs, initial_state=None):
        state = self.statevector(inputs, initial_state)
        return self.expectations(state, inputs.dtype)


class QuantumIdleBias(nn.Module):
    """Exact <Z> for independent RY(angle)|0> wires, one per subband."""

    def __init__(self, n_subbands):
        super().__init__()
        self.angles = nn.Parameter(torch.full((n_subbands,), math.pi / 2))

    def forward(self):
        return torch.cos(self.angles)


class QuantumActorCritic(SchedulingNetwork):
    """Measured peer context with coherent continuation for the focused QPU."""

    def __init__(self, obs_dim, n_qpu, n_subbands, shots_values, qpu_feature_dim, hidden_dim=128):
        super().__init__()
        self.n_qpu = n_qpu
        self.n_subbands = n_subbands
        self.n_shots = len(shots_values)
        self.n_qubits = 8
        self.qpu_feature_dim = qpu_feature_dim
        self.channel_dim = n_qpu * n_subbands * 2 + n_qpu * 2 + 2
        self.actor_input_dim = qpu_feature_dim + 6 + 8 + 1
        if obs_dim != self.channel_dim + n_qpu * qpu_feature_dim:
            raise ValueError("Observation dimensions differ")
        self.logit_gain = 10.0
        self.power_gain = 3.0
        context_width = n_qpu * self.n_qubits
        self.comm_state = ReuploadQuantumCircuit(self.actor_input_dim)
        self.comm_score = ReuploadQuantumCircuit(context_width + 8, outputs=1)
        self.comm_power = ReuploadQuantumCircuit(context_width, outputs=2)
        self.comm_idle = QuantumIdleBias(n_subbands)
        self.shots_state = ReuploadQuantumCircuit(self.actor_input_dim)
        self.shots_score = ReuploadQuantumCircuit(context_width + 2, outputs=1, tail_reuploads=2)
        self.critic_backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)
        values = torch.tensor(shots_values, dtype=torch.float32)
        self.register_buffer("shots_action_values", values / values.max(), persistent=False)
        # Represent each QPU first in turn, followed by its peers in index order.
        order = [
            [focus] + [peer for peer in range(n_qpu) if peer != focus] for focus in range(n_qpu)
        ]
        self.register_buffer("focus_order", torch.tensor(order), persistent=False)

    def _context(self, features):
        return features[:, self.focus_order, :].reshape(features.shape[0], self.n_qpu, -1)

    def _tx_step_logits(self, actor_h, obs_tensor, subband_idx, total_counts, direction_counts):
        context = self._context(actor_h)
        pairs = self._pair_features(obs_tensor, subband_idx, total_counts, direction_counts)
        inputs = torch.cat((context, pairs), -1)
        scores = self.comm_score(inputs.reshape(-1, inputs.shape[-1])).reshape(-1, self.n_qpu)
        idle = self.comm_idle()[subband_idx].expand(obs_tensor.shape[0], 1)
        return torch.cat((self.logit_gain * idle, self.logit_gain * scores), dim=-1)

    def _shots_logits(self, inputs, active):
        states = self.shots_state.statevector(inputs)
        features = self.shots_state.expectations(states, inputs.dtype).reshape(
            -1, self.n_qpu, self.n_qubits
        )
        context = self._context(features)
        indices = active.reshape(-1).nonzero().squeeze(-1)
        scores = inputs.new_zeros(inputs.shape[0], self.n_shots)
        if indices.numel():
            # Only QPUs in the decision stage score shot candidates.
            values = self.shots_action_values.to(inputs)
            candidates = torch.stack((values, values.clamp_min(1.0e-6).log()), dim=-1)
            selected = context.reshape(inputs.shape[0], -1).index_select(0, indices)
            scoring_inputs = torch.cat(
                (
                    selected.unsqueeze(1).expand(-1, self.n_shots, -1),
                    candidates.unsqueeze(0).expand(indices.numel(), -1, -1),
                ),
                dim=-1,
            )
            initial = states.index_select(0, indices).unsqueeze(1).expand(-1, self.n_shots, -1)
            results = self.shots_score(
                scoring_inputs.reshape(-1, scoring_inputs.shape[-1]),
                initial.reshape(-1, initial.shape[-1]),
            )
            scores = scores.index_copy(
                0, indices, self.logit_gain * results.reshape(-1, self.n_shots)
            )
        return scores.reshape(-1, self.n_qpu, self.n_shots)

    def forward(self, obs_tensor, tx_mask=None):
        inputs = self._qpu_actor_inputs(obs_tensor).reshape(-1, self.actor_input_dim)
        features = self.comm_state(inputs).reshape(-1, self.n_qpu, self.n_qubits)
        context = self._context(features)
        power = self.comm_power(context.reshape(-1, context.shape[-1])).reshape(-1, self.n_qpu, 2)
        alpha = torch.exp(self.power_gain * power)
        if tx_mask is None:
            tx = self._tx_logits(features, obs_tensor)
        else:
            tx = self.choose_subbands(features, obs_tensor, tx_mask)
        raw = self._split_observation(obs_tensor)[-1]
        shots = self._shots_logits(inputs, raw[:, :, QPU_DECISION_STAGE_IDX] > 0.5)
        stop = obs_tensor.new_zeros(obs_tensor.shape[0], self.n_qpu, 2)
        return tx, stop, shots, alpha[:, :, 0], alpha[:, :, 1]


def model_parameter_report(model: nn.Module) -> Dict[str, int]:
    """Count the full stored state, including inactive heads and the separate critic."""
    total = sum(p.numel() for p in model.parameters())
    critic = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(("critic_backbone.", "value_head."))
    )
    quantum = sum(
        p.numel()
        for module in model.modules()
        if isinstance(module, (ReuploadQuantumCircuit, QuantumIdleBias))
        for p in module.parameters(recurse=False)
    )
    return {
        "actor_parameters": total - critic,
        "qnn_branch_parameters": quantum,
        "critic_parameters": critic,
        "total_trainable_parameters": total,
    }


def _power_shares(alpha: torch.Tensor, active: np.ndarray) -> np.ndarray:
    """Use the Dirichlet mean over the active transmitters in a single direction."""
    shares = np.zeros(alpha.shape[-1], dtype=np.float32)
    indices = np.flatnonzero(active)
    if len(indices) == 1:
        shares[indices[0]] = 1.0
    elif len(indices) > 1:
        selected = torch.as_tensor(indices, dtype=torch.long, device=alpha.device)
        weights = alpha.index_select(0, selected)
        shares[indices] = (weights / weights.sum()).cpu().numpy()
    return shares


class PaperPolicy:
    """One fixed network with the journal observation and action masks."""

    def __init__(self, cfg: SystemConfig, model: SchedulingNetwork):
        self.cfg = cfg
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.parameter_report = model_parameter_report(model)

    @torch.inference_mode()
    def act(self, obs: Dict, deterministic: bool = True) -> SchedulerAction:
        if not deterministic:
            raise ValueError("This evaluation uses deterministic actions.")
        observations = torch.as_tensor(
            flatten_observation(obs, self.cfg), device=self.device
        ).unsqueeze(0)
        tx_mask, stop_mask, shots_mask = (
            torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            for mask in action_masks(obs, self.cfg)
        )
        tx, stop, shots, power_f, power_r = self.model(observations, tx_mask)
        tx_choices = tx.squeeze(0).cpu().numpy()
        active_f, active_r = _power_active_masks_from_tx(tx_choices, obs, self.cfg)
        return compact_to_scheduler_action(
            tx_choices,
            _masked_logits(stop, stop_mask).argmax(dim=-1).squeeze(0).cpu().numpy(),
            _masked_logits(shots, shots_mask).argmax(dim=-1).squeeze(0).cpu().numpy(),
            _power_shares(power_f.squeeze(0), active_f),
            _power_shares(power_r.squeeze(0), active_r),
            obs,
            self.cfg,
        )


def load_policy(weights: str | Path, cfg: SystemConfig, device: str = "cpu") -> PaperPolicy:
    """Load a complete tensor state dictionary from weights/paper/."""
    if (cfg.n_qpu, cfg.n_subbands, observation_dim(cfg), len(cfg.shots_choices)) != (4, 4, 174, 7):
        raise ValueError("Expected the paper's 4-QPU configuration with seven shot choices")
    if not cfg.auto_complete_on_threshold or cfg.enforce_shots_threshold_feasibility:
        raise ValueError("Use automatic completion and the full shot action grid")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    architecture = QuantumActorCritic if "comm_state.angles" in state else ClassicalActorCritic
    model = architecture(
        obs_dim=observation_dim(cfg),
        n_qpu=cfg.n_qpu,
        n_subbands=cfg.n_subbands,
        shots_values=cfg.shots_choices,
        qpu_feature_dim=qpu_observation_feature_dim(cfg),
    )
    model.load_state_dict(state, strict=True)
    return PaperPolicy(cfg, model.to(device))
