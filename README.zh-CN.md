# Joint Workflow Scheduling and Resource Allocation for Terahertz-Interconnected Hybrid Quantum–Classical Data Centers

[论文 arXiv:2612.01241v1](https://arxiv.org/abs/2612.01241v1) · [English](README.md) · [论文结果](results/paper/) · [PPO 训练记录](results/ppo/)

本项目研究太赫兹互联的量子与经典混合数据中心。四台 QPU 共享 5 GHz 带宽，调度器在 1 ms 的时隙中分配四个子带与发射功率，并为迭代任务选择测量次数（shots）。仿真器内置 358 条电路模板。

## 主结果

在与论文相同的 120 个评测场景中，更新后的 PPO 模型取得了略高的平均 reward。相对 Spread 的提升由 **19.81% 增至 20.18%**，增加 **0.37 个百分点**。

| 方法 | 平均 reward | 相对 Spread 提升 | 权重 |
|---|---:|---:|---|
| Spread | 2945.92 | 基准 | [调度规则](src/thz_qpu_sim/policies.py) |
| 论文联合调度模型 | 3529.53 | 19.81% | [joint.pt](weights/paper/joint.pt) |
| 更新后的 PPO 模型，第 5400 次更新 | 3540.41 | 20.18% | [ppo_5400.pt](weights/ppo/ppo_5400.pt) |

**仓库只提供更新后 PPO 主实验的训练流程。** 论文结果由随仓库提供的 18 份固定权重复评。两版使用不同的 actor 架构和权重。以上数值是同一批场景上的实测均值。

## 环境与快速核验

建议使用 Python 3.10，运行命令时位于仓库根目录。CPU 评估使用 NumPy 和 PyTorch，绘图使用 Matplotlib。无需额外下载数据或使用量子硬件。

```bash
git clone https://github.com/BeyondHorizon0821/Joint-Workflow-Scheduling-and-Resource-Allocation-for-THz-Interconnected-Hybrid-QC-Data-Centers.git thz-qpu
cd thz-qpu
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots]"
python -m thz_release.verify
```

如需快速查看结果，下面的命令直接从已保存的逐局数据重建表格、置信区间和图形。生成文件默认写入 `runs/`。

```bash
python -m thz_release.tables
python -m thz_release.compare --summarize-only
python -m thz_release.plot
```

## 从权重复评论文

```bash
python -m thz_release.paper --suite main --workers 8 --out runs/main-paper
python -m thz_release.paper --suite all --workers 8 --out runs/paper
python -m thz_release.plot runs/paper --out runs/figures
```

| 参数 | 内容 | 对应论文 |
|---|---|---|
| `main` | Spread、只优化通信、只优化 shots、联合优化 | 图 5a、表 III 和表 IV |
| `quantum` | 经典 actor 和 676 参数量子 actor 的同场景比较 | 图 5b、表 V |
| `rho` | 进度衰减系数 0.1 至 0.9 的参数扫描 | 表 VI |
| `blockage` | 四档信道阻塞概率 | 图 7 |

全套共 39 个实验配置、2580 局，每局 1000 个时隙。图 6 为由公式计算的参考进度曲线。量子 actor 采用 PyTorch 状态向量模拟，耗时较长。可在评测命令中添加 `--episodes 2` 先跑小样本。各组对应的权重和随机种子见[配置清单](configs/paper/cases.json)。

## 从头训练 PPO

训练需 Linux 和支持 C++17 的 `g++`。GPU 训练需要对应的 CUDA 版 PyTorch。每次训练使用新的输出目录。

```bash
python -m thz_release.ppo.train --device cuda:0 --out runs/main
python -m thz_release.compare --set paper --checkpoint runs/main/step5400.pt --workers 8 --out runs/retrained
```

主模型从随机初始化开始，训练种子为 27401。每时隙用一个系统总奖励，使用标量 critic、统一的 GAE 和联合 PPO 概率比。512 个环境并行采样，每次更新 100 个时隙，共 5400 次更新，即 2.7648 亿个训练时隙。部署 actor 共 26,904 个参数。

[训练记录](results/ppo/README.md)提供具体超参数、验证曲线和 CPU 短程测试方法。[评测结果](results/evaluation/README.md)分别列出主模型各阶段和独立验证选模的结果。

![PPO 验证曲线](results/ppo/validation.png)

## 完整复评和测试

```bash
python -m thz_release.compare --set all --workers 8 --out runs/ppo
python -m thz_release.verify --paper-run runs/paper --ppo-run runs/ppo
python -m unittest discover -s tests -v
```

校验命令逐文件检查重建的逐局数据和表格。不同数值库和硬件可能影响浮点决策。测试版本见 [requirements-tested.txt](requirements-tested.txt)，引用格式见 [English README](README.md#citation)。
