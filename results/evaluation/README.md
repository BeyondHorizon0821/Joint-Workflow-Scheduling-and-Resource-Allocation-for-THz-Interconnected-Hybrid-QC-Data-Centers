# PPO evaluation

[Episode data](episodes.csv) · [Summary and 95% intervals](summary.csv) · [Training history](../ppo/) · [Protocol](../../configs/ppo.json)

The fixed checkpoints at 1,800, 3,600 and 5,400 updates belong to one training trajectory with seed 27401. The separate validation choice at update 5,340 comes from seed 27402 with the extended learning-rate schedule. Its validation mean was highest among 360 late checkpoints. Both the fixed endpoint and the validation choice are included to keep the comparisons explicit.

| Episode block | First seed | Episodes | Spread reward | 1,800 | 3,600 | 5,400 | Validation choice |
|---|---:|---:|---:|---:|---:|---:|---:|
| `paper` | 139000000 | 120 | 2945.92 | +19.54% | +19.39% | +20.18% | +19.05% |
| `previous` | 831000000 | 480 | 2970.15 | +19.37% | +19.82% | +20.64% | +19.65% |
| `independent` | 915000000 | 1200 | 2975.01 | +18.83% | +19.46% | +20.12% | +19.07% |
| `confirmation` | 951000000 | 2000 | 2953.03 | +19.17% | +19.91% | +20.48% | +19.49% |

Each gain uses the Spread mean in the same row. The 2,000-episode block was added to confirm the fixed-trajectory comparison after the 1,200-episode study. Each file records 1,000-slot episodes in the original Python simulator. The release includes 19,000 policy-episode records across the five policies.

## Comparing to the paper

The paper uses a separate network for the joint actor. On the 120 shared episodes, the fixed 5,400-update endpoint achieved a mean of 3,540.41 compared with 3,529.53 for the paper weights. The paired difference is +10.89 reward units, with a 95% percentile bootstrap interval of −21.26 to +44.00. The improvement in the README describes the observed mean. The other three blocks compare the PPO checkpoints with Spread.

## How to reproduce

Run the following commands in the repository root after [installation](../../README.md#quick-start).

```bash
python -m thz_release.compare --set all --workers 8 --out runs/ppo
python -m thz_release.verify --ppo-run runs/ppo
```

Use `--set paper` for the original 120 scenarios. To evaluate a newly trained model, add `--checkpoint runs/main/step5400.pt`. This evaluates it alongside Spread. Use `python -m thz_release.compare --summarize-only` to regenerate all summary rows from the bundled CSV.

Intervals in [summary.csv](summary.csv) use 10,000 paired resamples of episode seeds with bootstrap seed 92801. They quantify episode variability for each fixed checkpoint. Validation curves in the [training directory](../ppo/) show variability across training seeds.
