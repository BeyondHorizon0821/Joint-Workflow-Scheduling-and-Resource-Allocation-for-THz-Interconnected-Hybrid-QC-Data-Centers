# Joint Workflow Scheduling and Resource Allocation for Terahertz-Interconnected Hybrid Quantum–Classical Data Centers

[Paper · arXiv:2612.01241v1](https://arxiv.org/abs/2612.01241v1) · [Paper results](results/paper/) · [PPO training](results/ppo/) · [中文说明](README.zh-CN.md)

**Lutong Zhou, Wen Zhou, and Chong Han**

This repository simulates four quantum processing units (QPUs) sharing a 5 GHz terahertz link. A scheduler assigns four subbands, allocates transmit power, and selects measurement shots for iterative quantum workloads. The simulator uses 358 circuit templates and a 1 ms slot.

## Main result

On the same 120 episodes as the paper, the updated PPO model achieved a slightly higher mean reward. Its gain over Spread rose from **19.81% to 20.18%**, a difference of **0.37 percentage points**.

| Policy | Mean reward | Gain over Spread | Checkpoint |
|---|---:|---:|---|
| Spread | 2,945.92 | Reference | [Scheduling rule](src/thz_qpu_sim/policies.py) |
| Joint actor from the paper | 3,529.53 | +19.81% | [joint.pt](weights/paper/joint.pt) |
| Updated PPO at 5,400 updates | 3,540.41 | +20.18% | [ppo_5400.pt](weights/ppo/ppo_5400.pt) |

The paper results can be reproduced by evaluating the supplied checkpoints. **Training code is provided only for the updated PPO main experiment.** The paper and the update use separate actor architectures and weights. The numbers above are observed means on paired episodes. The gain is calculated as the ratio of mean rewards minus one.

## Quick start

Use Python 3.10 or newer. Run all commands in the repository root. CPU evaluation only needs NumPy and PyTorch. Matplotlib is included in the following setup for plotting.

```bash
git clone https://github.com/BeyondHorizon0821/Joint-Workflow-Scheduling-and-Resource-Allocation-for-THz-Interconnected-Hybrid-QC-Data-Centers.git thz-qpu
cd thz-qpu
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots]"
python -m thz_release.verify
```

The [tested versions](requirements-tested.txt) are provided for exact comparisons. The release was tested with Python 3.10, NumPy 2.2.6 and PyTorch 2.5.1. All data and weights are included. Circuit compilation, a quantum device and external data downloads are unnecessary for evaluation.

To inspect the numerical results immediately, rebuild the tables from the bundled episode records.

```bash
python -m thz_release.tables
python -m thz_release.compare --summarize-only
python -m thz_release.plot
```

## Reproduce the paper

Start with the 120-episode comparison or add `--episodes 2` for a short run. The full paper suite comprises 39 cases and 2,580 episodes, each lasting 1,000 slots. Set `--workers` according to the CPU cores available.

```bash
python -m thz_release.paper --suite main --workers 8 --out runs/main-paper
python -m thz_release.paper --suite all --workers 8 --out runs/paper
python -m thz_release.plot runs/paper --out runs/figures
```

| Suite | What it evaluates | Reference outputs |
|---|---|---|
| `main` | Spread, communication only, shots only and the joint actor | [Fig. 5a](results/paper/figure_5a.csv) · [Table III](results/paper/table_III.csv) · [Table IV](results/paper/table_IV.csv) |
| `quantum` | Classical and 676-parameter quantum actors on 60 matched episodes per policy | [Fig. 5b](results/paper/figure_5b.csv) · [Table V](results/paper/table_V.csv) |
| `rho` | Progress-decay factors from 0.1 through 0.9 with the corresponding checkpoints | [Table VI](results/paper/table_VI.csv) |
| `blockage` | Channel blockage at four transition probabilities | [Fig. 7](results/paper/figure_7.csv) |

[Fig. 6](results/paper/figure_6.csv) shows the analytical reference-utility curves. The quantum actor runs as a PyTorch statevector simulation and takes longer than the classical policies. The [experiment guide](results/paper/README.md) explains the ablations, sweep aggregation and actor parameter counts.

## Train and evaluate PPO

The [training entry point](src/thz_release/ppo/train.py) starts from random weights. It uses one system reward per slot, one scalar critic and one joint PPO likelihood ratio for the communication and measurement decisions. Each episode terminates at slot 1,000.

Training requires Linux and a C++17-capable `g++` to compile the batched simulator. Use a CUDA-enabled PyTorch build for the GPU run. Each training command creates a new output directory.

```bash
python -m thz_release.ppo.train --device cuda:0 --out runs/main
python -m thz_release.compare --set paper --checkpoint runs/main/step5400.pt --workers 8 --out runs/retrained
```

The main run uses seed 27401 and 512 parallel environments. It samples 100 slots per update for 5,400 updates, or 276,480,000 training slots. The deployed actor has 26,904 parameters. The [training record](results/ppo/README.md) includes the learning-rate schedule, validation trace, and a CPU smoke test.

![PPO validation reward for the main run and both schedules](results/ppo/validation.png)

The following command evaluates all four released PPO checkpoints and Spread on four seed blocks. The fixed endpoint at update 5,400 and the separate validation-selected model at update 5,340 are both included. See [evaluation results](results/evaluation/README.md) for the full comparison.

```bash
python -m thz_release.compare --set all --workers 8 --out runs/ppo
python -m thz_release.verify --paper-run runs/paper --ppo-run runs/ppo
python -m unittest discover -s tests -v
```

The exact check compares the regenerated episode files and result tables with the release. Different numerical libraries or hardware can change floating-point decisions. Keep each run in its own directory.

## Repository map

| Path | Contents |
|---|---|
| [configs/](configs/) | Environment, episode seeds, checkpoint assignments and hashes |
| [src/thz_qpu_sim/](src/thz_qpu_sim/) | Communication channel, workloads, circuit catalog, metrics and Spread |
| [src/thz_release/](src/thz_release/) | Evaluation, paper actors, aggregation, plotting and integrity checks |
| [src/thz_release/ppo/](src/thz_release/ppo/) | PPO actor, critic, training loop and batched simulator |
| [weights/paper/](weights/paper/) · [weights/ppo/](weights/ppo/) | 18 paper checkpoints and four PPO checkpoints |
| [results/](results/) | Episode records, numerical tables, validation curves and run metadata |
| [tests/](tests/) | Simulator, action, export and reproducibility tests |

## Citation

```bibtex
@article{zhou2026joint,
  title   = {Joint Workflow Scheduling and Resource Allocation for Terahertz-Interconnected Hybrid Quantum--Classical Data Centers},
  author  = {Zhou, Lutong and Zhou, Wen and Han, Chong},
  journal = {arXiv preprint arXiv:2612.01241},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.01241v1}
}
```
