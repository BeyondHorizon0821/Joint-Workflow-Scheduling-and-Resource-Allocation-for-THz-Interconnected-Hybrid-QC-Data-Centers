"""Lightweight regression tests for the paper and the PPO release."""

import json
import unittest
from dataclasses import asdict

import torch

from thz_qpu_sim.circuit_templates import load_catalog
from thz_release import compare, paper
from thz_release.config import make_config
from thz_release.paths import RESULTS, WEIGHTS
from thz_release.verify import check_manifest, check_results


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_registry(self):
        check_manifest()
        check_results()
        self.assertEqual(len(load_catalog()["records"]), 358)
        with self.assertRaises(ValueError):
            load_catalog("unsupported")
        env = json.loads(json.dumps(asdict(make_config())))
        del env["seed"]
        self.assertEqual(env, paper.ENVIRONMENT)

    def test_paper_actor_parameter_counts(self):
        for name, actor, quantum in [("joint", 230545, 0), ("quantum", 676, 676)]:
            size = paper.load_policy(name).parameter_report
            self.assertEqual(size["actor_parameters"], actor)
            self.assertEqual(size["qnn_branch_parameters"], quantum)
            self.assertEqual(size["critic_parameters"], 39041)

    def test_first_episode(self):
        case = next(c for c in paper.CASES if c["suite"] == "main" and c["label"] == "joint")
        first = paper.run_episode((case, case["seed"], case["config"]["steps"]))
        records = map(json.loads, (RESULTS / "paper/episodes.jsonl").read_text().splitlines())
        ref = next(
            r
            for r in records
            if r["suite"] == "main" and r["label"] == "joint" and r["seed"] == case["seed"]
        )
        self.assertAlmostEqual(
            first["metrics"]["total_reward"], ref["metrics"]["total_reward"], places=7
        )

    def test_ppo_checkpoint(self):
        policy = "ppo_5400"
        rows = compare.batch(("paper", policy, WEIGHTS / "ppo" / (policy + ".pt"), [139000000]))
        self.assertEqual(rows[0][:3], ("paper", policy, 139000000))
        self.assertTrue(rows[0][3] > 0)


if __name__ == "__main__":
    unittest.main()
