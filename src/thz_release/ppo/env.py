"""Native training batch for the journal's matched four-QPU environment.

The policy receives raw observation fields. Circuit rewards, payloads and
deadlines are derived with the reference WorkflowFactory before simulation.
Sampling uses independent native streams, so a seed is reproducible here but
does not specify the identical stream of NumPy draws in the reference env.
"""

from __future__ import annotations

import ctypes as ct
import math
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from thz_qpu_sim.circuit_templates import _eligible_records
from thz_qpu_sim.workflow import (
    CircuitProfile,
    RoundSpec,
    WorkflowFactory,
    round_utility_weight,
    shots_utility_value,
)


# The corresponding C++ structures use only double fields.
class _Option(ct.Structure):
    _fields_ = [
        ("back_bits", ct.c_double),
        ("qexec", ct.c_double),
        ("utility", ct.c_double),
        ("ref_qexec", ct.c_double),
        ("ret_deadline", ct.c_double),
        ("round_deadline", ct.c_double * 4),
    ]


class _Profile(ct.Structure):
    _fields_ = [
        ("cdf", ct.c_double),
        ("width", ct.c_double),
        ("quality", ct.c_double),
        ("reference", ct.c_double),
        ("reference_index", ct.c_double),
        ("threshold", ct.c_double * 3),
        ("forward", ct.c_double * 2),
        ("options", _Option * 7),
    ]


_SCALARS = (
    "p_loop",
    "p01",
    "p10",
    "blockage_loss_db",
    "fading_rho",
    "min_snr_linear",
    "dt",
    "loop_progress_reward",
    "loop_lateness_weight",
    "loop_iteration_cost",
    "loop_completion_reward",
    "loop_target_miss_penalty",
    "timely_open_reward",
    "lambda_r_open",
    "lambda_w_open",
    "kappa_r",
    "kappa_w",
    "stop_eta",
)


class _Params(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in _SCALARS] + [
        ("innovation", ct.c_double),
        ("slot_bandwidth", ct.c_double),
        ("power", ct.c_double * 2),
        ("snr_base_db", ct.c_double * 16),
        ("snr_base", ct.c_double * 16),
        ("decay", ct.c_double * 75),
    ]


def _parameters(cfg):
    if not (
        cfg.n_qpu == cfg.n_subbands == 4
        and cfg.enable_circuit_workloads
        and cfg.enable_circuit_fidelity
        and cfg.circuit_profile_mode == "template_matched_v1"
        and cfg.adaptive_loop_shots
        and not cfg.enforce_shots_threshold_feasibility
        and cfg.auto_complete_on_threshold
        and cfg.cap_loop_progress_at_threshold
        and cfg.loop_reward_mode == "normalized"
        and cfg.circuit_use_type_reference_shots
        and cfg.dense_round_delay_weight == cfg.dense_return_delay_weight == 0
        and list(cfg.kmax_choices) == [15, 20, 25]
        and len(cfg.shots_choices) == 7
        and len(cfg.open_shots_choices) == 4
        and list(cfg.pre_slots_open) == [1, 3]
        and list(cfg.pre_slots_loop)
        == list(cfg.post_slots_open)
        == list(cfg.post_slots_loop)
        == [1, 2]
    ):
        raise ValueError("BatchedEnv supports the four-QPU matched journal scenario only")
    params = _Params(**{name: getattr(cfg, name) for name in _SCALARS})
    params.innovation = cfg.fading_sigma_db * math.sqrt(1 - cfg.fading_rho**2)
    params.slot_bandwidth = cfg.dt * cfg.subband_width_hz
    params.power[:] = [total / cfg.power_ref_per_subband for total in (cfg.pf_total, cfg.pr_total)]
    for q, distance in enumerate(cfg.qpu_distances_m):
        for m, gamma in enumerate(cfg.gamma_ref_db_per_subband):
            db = gamma - 10 * cfg.pathloss_alpha * math.log10(distance)
            db -= cfg.absorption_db_per_m_per_subband[m] * distance
            params.snr_base_db[q * 4 + m] = db
            params.snr_base[q * 4 + m] = 10 ** (db / 10)
    for j, kmax in enumerate(cfg.kmax_choices):
        for k in range(kmax):
            params.decay[25 * j + k] = round_utility_weight(cfg, k + 1, kmax)
    return params


def _profile(cfg, factory, kind, record, loop):
    reference = cfg.circuit_reference_shots(kind)
    circuit = CircuitProfile(
        kind,
        record["n_qubits"],
        record["depth"],
        record["n_1q_gates"],
        record["n_2q_gates"],
        record["param_dim"],
        reference,
        record["template_id"],
    )
    spec = RoundSpec(
        1,
        circuit.n_qubits,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        circuit=circuit,
        utility_horizon=cfg.kmax_choices[0] if loop else 1,
    )
    row = _Profile(
        width=circuit.n_qubits,
        reference=reference,
        reference_index=cfg.shots_idx_for_value(reference),
    )
    if loop:
        for j, kmax in enumerate(cfg.kmax_choices):
            total = sum(
                factory._delta_u(reference, k, reference, kmax=kmax) for k in range(1, kmax + 1)
            )
            row.threshold[j] = cfg.stop_eta * (total * cfg.circuit_nominal_fidelity)
    choices = cfg.shots_choices if loop else cfg.open_shots_choices
    for idx, shots in enumerate(choices):
        spec.pre_slots = spec.post_slots = 1
        factory.apply_shots_to_round(spec, shots, loop)
        row.quality = spec.quantum_fidelity
        option = row.options[idx]
        option.back_bits = spec.b_r_bits
        option.qexec = spec.qexec_slots
        option.ref_qexec = spec.reference_qexec_slots
        option.ret_deadline = spec.return_deadline_slots
        option.utility = shots_utility_value(cfg, shots, spec.reference_shots)
        # Deadlines depend on the sum of pre/post slots, ranging from 2 to 5.
        # For matched templates, both the initial and later forward payloads
        # fit the same one-slot reference estimate.
        for offset in range(4):
            spec.pre_slots = 1 + offset
            option.round_deadline[offset] = factory._circuit_deadline_slots(spec, shots, loop)[1]
    row.forward[0] = spec.b_f_bits
    spec.round_idx = 2
    row.forward[1] = factory._circuit_forward_bits(spec, shots, loop)
    if factory._estimate_tx_slots(row.forward[1]) != factory._estimate_tx_slots(row.forward[0]):
        raise ValueError("Initial and repeated forward reference durations differ")
    return row


def _profiles(cfg, loop):
    factory = WorkflowFactory(cfg, np.random.default_rng(0))
    rows = []
    cumulative = 0.0
    for kind, prob in zip(cfg.circuit_type_choices, cfg.circuit_type_probs):
        groups = _eligible_records(
            kind, loop, cfg.circuit_max_n_qubits, cfg.circuit_max_depth, cfg.circuit_profile_mode
        )
        for group in groups:
            mass = sum(r["sampling_weight"] for r in group)
            for entry in group:
                row = _profile(cfg, factory, kind, entry, loop)
                cumulative += prob * entry["sampling_weight"] / (len(groups) * mass)
                row.cdf = cumulative
                rows.append(row)
    for row in rows:
        row.cdf /= cumulative
    return (_Profile * len(rows))(*rows)


@lru_cache(maxsize=1)
def _library():
    if not shutil.which("g++"):
        raise RuntimeError("Training requires g++ with C++17 support. Install it and retry.")
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="thz_ppo_") as folder:
        so = Path(folder) / "ppo.so"
        exports = Path(folder) / "exports.map"
        exports.write_text("{ global: state_size; setup; advance_system; local: *; };\n")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(source),
                f"-Wl,--version-script={exports}",
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
    lib.state_size.argtypes = [ct.c_size_t, ct.c_size_t]
    lib.state_size.restype = ct.c_size_t
    lib.setup.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_uint64,
        ct.POINTER(_Params),
        ct.POINTER(_Profile),
        ct.c_int,
        ct.POINTER(_Profile),
        ct.c_int,
        ct.c_void_p,
    ]
    lib.advance_system.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    lib.setup.restype = lib.advance_system.restype = None
    return lib


class BatchedEnv:
    """Batched episodes with synchronized resets. All output buffers are reused."""

    def __init__(self, cfg, n_envs, seed):
        self.n_envs = int(n_envs)
        self.steps = int(cfg.steps)
        if self.n_envs <= 0 or self.steps <= 0:
            raise ValueError("n_envs and steps must be positive")
        self._params = _parameters(cfg)
        self._open = _profiles(cfg, False)
        self._loop = _profiles(cfg, True)
        self._lib = _library()
        size = self._lib.state_size(ct.sizeof(_Params), ct.sizeof(_Profile))
        if not size:
            raise RuntimeError("Simulator and table structures disagree")
        self._states = ct.create_string_buffer(size * self.n_envs)
        self._obs = np.empty((self.n_envs, 4, 24), dtype=np.float32)
        self._reward = np.empty(self.n_envs, dtype=np.float64)
        self._done = np.empty(self.n_envs, dtype=np.float32)
        self.reset(seed)

    def reset(self, seed=None):
        self.seed = int(seed) if seed is not None else self.seed + self.n_envs
        self.t = 0
        self._lib.setup(
            self._states,
            self.n_envs,
            self.seed,
            ct.byref(self._params),
            self._open,
            len(self._open),
            self._loop,
            len(self._loop),
            self._obs.ctypes.data,
        )
        return self._obs

    def observe(self):
        return self._obs

    def step(self, owners, powers, shots):
        """Return arrays [batch] for total slot reward and episode termination."""
        if self.t >= self.steps:
            raise RuntimeError("Reset the batch after the episode ends.")
        owners = np.ascontiguousarray(owners, dtype=np.int32)
        powers = np.ascontiguousarray(powers, dtype=np.float32)
        shots = np.ascontiguousarray(shots, dtype=np.int32)
        if not owners.shape == powers.shape == shots.shape == (self.n_envs, 4):
            raise ValueError("BatchedEnv expects inputs of shape [n_envs, 4]")
        self.t += 1
        self._lib.advance_system(
            self._states,
            self.n_envs,
            self.t,
            owners.ctypes.data,
            powers.ctypes.data,
            shots.ctypes.data,
            self._obs.ctypes.data,
            self._reward.ctypes.data,
        )
        self._done.fill(self.t == self.steps)
        return self._reward, self._done
