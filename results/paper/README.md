# Paper experiments

The [experiment registry](../../configs/paper/cases.json) lists every policy, checkpoint, configuration override and seed block. [environment.json](../../configs/paper/environment.json) contains the common simulator settings. The [model manifest](../../configs/paper/models.json) maps each weight file to its architecture and SHA-256 digest.

## Main comparison

All four policies use seeds 139000000 through 139000119, with 1,000 slots per episode. Each row reuses the same workload and channel seed as its paired baseline.

| Policy | Communication | Shot selection | Mean reward | Gain |
|---|---|---|---:|---:|
| Spread | Cyclic assignment, equal power shares per direction | Task reference | 2,945.92 | Reference |
| Communication only | Learned | Task reference | 3,279.46 | +11.32% |
| Shots only | Spread | Learned | 3,155.00 | +7.10% |
| Joint | Learned | Learned | 3,529.53 | +19.81% |

Both ablations use the corresponding branch of [joint.pt](../../weights/paper/joint.pt). The evaluator replaces the other branch at inference. [Table III](table_III.csv) reports mean latencies, completion counts and deadline violations. Completed workflows exclude forced terminations at the iteration cap. [Table IV](table_IV.csv) pools counts of completed iterative rounds by circuit family before computing the shot proportions.

## Quantum actor

The comparison uses a separate 60-episode block beginning at 170000000. The quantum actor obtains 3,156.30 mean reward and the classical actor obtains 3,560.28, with Spread at 2,948.51. Use [Fig. 5b](figure_5b.csv) to compare policies within that block.

| Network | Classical actor parameters | Quantum angles | Critic | Total |
|---|---:|---:|---:|---:|
| Classical | 230,545 | 0 | 39,041 | 269,586 |
| Quantum | 0 | 676 | 39,041 | 39,717 |

[Table V](table_V.csv) counts the parameters of the supplied networks. The actor count excludes the critic. Statevector simulation runs on a classical CPU. Parameter count alone does not measure inference time.

## Parameter sweeps

| Study | Settings | Checkpoint mapping |
|---|---|---|
| [Progress decay](table_VI.csv) | 0.1 through 0.9, normalization at 0.85 | One per value through 0.6, three per value for 0.7, 0.8 and 0.9 |
| [Blockage](figure_7.csv) | p01 of 0.01, 0.02, 0.04 and 0.08 with p10 fixed at 0.15 | [blockage.pt](../../weights/paper/blockage.pt) at all four settings |

Each sweep case uses 60 episodes. When there are three policies, the reported reward is the arithmetic mean of their separate means. Each row uses its own matched Spread denominator. The progress-decay experiment uses setting-specific policies. [Fig. 6](figure_6.csv) follows the analytical remaining utility fraction `(rho**k - rho**20) / (1 - rho**20)` for rounds 0 through 20.

## Reproduction

Run the following from the repository root after [installation](../../README.md#quick-start).

```bash
python -m thz_release.paper --suite all --workers 8 --out runs/paper
python -m thz_release.verify --paper-run runs/paper
python -m thz_release.plot runs/paper --out runs/figures
```

The [episode archive](episodes.jsonl) contains one record per suite, label and seed. The tables can be rebuilt without model inference by running `python -m thz_release.tables`. The plot command recreates the numerical panels in Figures 5–7 from their CSVs.
