"""Check the PPO release without a GPU or a full training run."""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from thz_release.config import make_config
from thz_release.ppo import PPOActor, load_actor
from thz_release.ppo.algorithm import export, fit_scaler, gae
from thz_release.ppo.env import BatchedEnv
from thz_release.ppo.inputs import features
from thz_release.ppo.model import ScalarCritic

ROOT = Path(__file__).resolve().parents[1]


class TestPPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(61823)

    def test_released_weights(self):
        manifest = json.loads((ROOT / "results/ppo/checkpoints.json").read_text())
        self.assertEqual(len(manifest["checkpoints"]), 4)
        for item in manifest["checkpoints"]:
            path = ROOT / item["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"])
            model = load_actor(path)
            self.assertEqual(sum(t.numel() for t in model.parameters()), 26904)
            self.assertFalse(model.training)

    @torch.no_grad()
    def test_joint_likelihood_and_band_masks(self):
        actor = PPOActor()
        x = torch.randn(7**4, 4, 24)
        x[..., 0] = torch.tensor(list(itertools.product(range(7), repeat=4)))
        action, recorded, old_logp = actor(x)
        logp, entropy = actor(x, recorded=recorded)
        self.assertTrue(torch.equal(logp, old_logp))
        self.assertTrue(torch.isfinite(entropy).all())
        waiting = (x[..., 0] == 2) | (x[..., 0] == 4)
        bands = action[:, :4].long()
        self.assertTrue(torch.all((bands == -1) == ~waiting.any(-1, keepdim=True)))
        self.assertTrue(torch.all(waiting.gather(-1, bands.clamp_min(0)) | (bands == -1)))
        self.assertTrue(torch.all((action[:, -4:] >= 0) & (action[:, -4:] < 7)))

    def test_scalar_returns_and_terminal_bootstrap(self):
        # At lambda=1 the critic cancels from the finite-horizon return.
        rewards = torch.randn(1000, 8, dtype=torch.float64)
        done = torch.zeros_like(rewards)
        done[-1] = 1
        values = torch.randn(1001, 8, dtype=torch.float64)
        values[-1] = 1e8
        _, target = gae(rewards, done, values, 0.997, 1.0)
        reference = rewards.clone()
        for t in reversed(range(999)):
            reference[t] += 0.997 * reference[t + 1]
        torch.testing.assert_close(target, reference, atol=1e-10, rtol=0)
        with self.assertRaises(ValueError):
            gae(rewards.unsqueeze(-1).expand(-1, -1, 4), done, values, 0.997, 0.96)

    @unittest.skipUnless(shutil.which("g++"), "Training simulator requires g++")
    @torch.no_grad()
    def test_episode_and_actor_export(self):
        cfg = make_config()
        env = BatchedEnv(cfg, 8, 450000000)
        actor = PPOActor()
        critic = ScalarCritic()
        args = SimpleNamespace(envs=16, seed=27401, length=100, device="cpu")
        mean, scale = fit_scaler(actor, critic, cfg, args)
        deployed = PPOActor()
        export(actor, deployed, mean, scale)
        x = torch.as_tensor(env.observe())
        self.assertEqual(critic(x).shape, (8,))
        ins = features(x)
        for source, exported in ((actor.comm, deployed.comm), (actor.shots, deployed.shots)):
            torch.testing.assert_close(source(ins), exported(ins), atol=1e-5, rtol=0)
        for t in range(cfg.steps):
            inputs = torch.as_tensor(env.observe())
            actions = tuple(v.numpy() for v in deployed.predict(inputs))
            reward, done = env.step(*actions)
            self.assertEqual(reward.shape, (8,))
            self.assertEqual(done.shape, (8,))
            self.assertTrue((done == int(t == cfg.steps - 1)).all())
        with self.assertRaises(RuntimeError):
            env.step(*actions)


if __name__ == "__main__":
    unittest.main()
