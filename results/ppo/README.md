# PPO training records

The main run starts from random weights with seed 27401. It uses one scalar reward for the entire system at each slot, a single value estimate, one generalized advantage estimate and one jointly clipped policy ratio. The actor receives current observations only. The simulator terminates each episode at slot 1,000.

## Reproduce the published files

Run these commands from the repository root in the installed environment. Training uses Linux and a C++17-capable `g++`. The first call compiles the batch simulator into a temporary directory. Each run needs a new output directory. A short smoke test can use `--updates 2 --envs 16 --valid-envs 8 --device cpu`, which changes the sample batch.

```bash
python -m thz_release.ppo.train --out runs/main --device cuda:0
python -m thz_release.ppo.train --out runs/decay --device cuda:0 \
  --schedule extended-decay --seed 27402
```

| Released actor | Training output | How it was chosen |
|---|---|---|
| [ppo_1800.pt](../../weights/ppo/ppo_1800.pt) | `runs/main/step1800.pt` | Original training budget |
| [ppo_3600.pt](../../weights/ppo/ppo_3600.pt) | `runs/main/step3600.pt` | Twice the original budget |
| [ppo_5400.pt](../../weights/ppo/ppo_5400.pt) | `runs/main/step5400.pt` | Final fixed endpoint |
| [ppo_validation_5340.pt](../../weights/ppo/ppo_validation_5340.pt) | `runs/decay/step5340.pt` | Largest validation mean across the six runs after update 1,800 |

Each file contains the 26,904 actor parameters in a CPU tensor state dict. The code folds the fixed observation standardization into the first linear layers before saving. The scheduler needs no additional normalization files.

All six runs use 512 parallel training environments and 100 slots per PPO update. Each run collects a separate 51,200-slot random-policy batch to estimate observation moments. The moments use only the observations. The random seeds for this batch come from the training range. The default 5,400 updates use 276,480,000 training slots. The three fixed checkpoints come from one uninterrupted trajectory. Setting `--updates` to a smaller number stops a run early while preserving the schedule.

The default `fixed-tail` schedule decays the learning rates and entropy coefficient through update 1,800 and then holds them at 0.00018 for the actor, 0.0007 for the critic and 0.0006 for entropy. The `extended-decay` schedule spans 5,400 updates. Both use a discount of 0.997, GAE decay of 0.96, PPO clipping of 0.2 and four epochs each for policy and value updates. Use seeds 27401, 27402 and 27403 with each schedule to repeat all six runs.

## Verify and interpret the records

- [checkpoints.json](checkpoints.json) lists hyperparameters, counts, validation scores and SHA-256 hashes of the distributed files.
- [learning.jsonl](learning.jsonl) contains all 5,400 updates of the main run. `mean_slot_reward` comes from stochastic training samples. `validation.mean` reports the greedy total reward per 1,000-slot episode.
- [validation.csv](validation.csv) records initialization and all 90 validation points of each run. Validation uses 256 episodes starting at seed 430000000, measured every 60 updates in the C++ training simulator. Comparing updates 1,860 through 5,400 across six trajectories gives 360 validation candidates. The reference Spread mean on this validation set is 2966.0351.
- Test comparisons use the Python simulator with separate episode seeds. The training simulator uses its own random-number streams. Validation and test scores can therefore differ.
- The reference runs used PyTorch 2.5.1 with CUDA 12.1 and RTX 4090 GPUs. Different PyTorch builds, hardware or CPU sampling can change the numerical trajectory. Compare state tensors for a matched environment. Re-serialized file hashes may differ.

Recreate the figure with the optional plotting dependencies installed.

```bash
python -m thz_release.ppo.plot
```

![Measured PPO validation curves](validation.png)
