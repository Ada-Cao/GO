# 实验入口、统计修正与可选训练改动

模型由 `checkpoint` 选择；数据分区、恶意客户端池、共享选人序列、学习率、epoch 数、聚合器和投毒比例由原生配置链读取。本次核查确认，先前默认启用的尾批次合并和按任务重设种子会改变实际训练过程，不能仅作为不改变训练语义的修复。

## 当前默认与可选改动

- CIFAR-10 攻击与恢复阶段默认 `client_config.min_train_batch_size=null`，保留原生 DataLoader 和尾批次处理。设置为16可显式启用合并，例如 `[64, 2]` 变为 `[66]`。该选项改变 SGD 步数、梯度、BatchNorm 状态，还改用独立采样 generator，属于训练消融开关。当前 seed-0 分区有32个客户端会合并尾批次。
- 默认 `client_config.reseed_each_round=False`，保留 worker 随机流的原始推进方式。设置为 True 可按训练 seed、绝对轮次、客户端 ID 派生稳定种子，使同一任务不依赖 worker 随机历史。它也改变批次顺序和数据增强，应作为独立的训练消融开关。
- 后门测试 loss 和 A3FL 搜索日志按有效样本数加权。仅目标类的测试批次会跳过，没有任何可评估样本时明确报错，避免 NaN。ASR 的统计分母没有改变。
- A3FL 日志补充 `adaptation_term`（已乘系数的适配项）与 `objective_loss`，便于区分基础触发 loss 和完整目标；未修改目标函数或优化预算。
- `psutil` 为可选资源统计依赖，无需单独安装。不可用或无法读取内存时打印 `RAM: N/A`，统计接口返回 `None`，继续正常训练；当前 Ray 自带的内部版本也可提供统计。

`cifar10_a3fl_pretrain.yaml` 继续显式关闭新采样和任务种子选项，保留生成现有纯净模型的预训练语义。现有 round-2000 checkpoint 不需要重新训练或替换。统计和日志修正不依赖这两个可选训练开关。

## 验证

新增回归检查覆盖：尾批次边界、全部样本只出现一次、验证集不受训练合并影响、不同 worker 随机历史下局部更新精确重放、不同轮次使用不同随机流，以及后门 loss 对测试 batch 边界不敏感。

运行全部测试：

```bash
python -m unittest discover -s tests -v
```

显式测试可选的尾批次合并：脚本独立加载 `baseline_checkpoint_path` 指向的纯净模型，进行 CPU 良性局部训练，不运行攻击，也不改变默认开关：

```bash
python experiments/verify_training_stability.py --output /tmp/backfed_stability_check.json
```

该脚本检查100个客户端的50000个训练样本均被保留，再对三个双样本尾批次客户端，用同一批缓存数据增强对照原采样和合并采样；验证前后校验 checkpoint 摘要。

## 重新运行攻击与恢复

在项目目录激活原有训练环境后，每次只指定攻击类型和日志文件：

```bash
bash experiments/run_attack.sh neurotoxin logs/neurotoxin_fixed.log
bash experiments/run_attack.sh a3fl logs/a3fl_fixed.log
```

脚本直接运行原生 `--config-name cifar10`，不使用额外的 `cifar10_attack.yaml`。配置沿用 BackFed 原有继承结构，完整的其他攻击与防御模块均保留：

- `config/cifar10.yaml`：数据集、模型、checkpoint、训练轮数、客户端数量、资源、良性训练、稳定性与日志设置。
- `config/atk_config/cifar10_multishot.yaml`：攻击窗口、恶意客户端选取、投毒比例、触发器参数，以及 A3FL、Neurotoxin 等攻击模块的完整参数。
- `config/base.yaml` 和 `config/atk_config/base_attack.yaml`：通过 defaults 继承的通用优化器、攻击与防御模块默认配置。

脚本只选择两个原生方法字段：A3FL 为 `data_poison_method=a3fl / model_poison_method=base`，Neurotoxin 为 `data_poison_method=pattern / model_poison_method=neurotoxin`，并设置对应的输出目录标签；其余实验参数全部从上述配置链读取。从配置选定的 round-2000 checkpoint 开始，运行100轮攻击和1000轮恢复。

当前默认加载自己预训练的2000轮模型。在 `config/cifar10.yaml` 中配置实际加载文件与校验方式：

```yaml
checkpoint: ${baseline_checkpoint_path}
checkpoint_validation: clean_baseline
expected_checkpoint_round: 2000
```

`clean_baseline` 校验模型的干净预训练来源与数据分区。日志及每次运行的 `initial_checkpoint_reference.json` 会记录来源、路径、SHA256 和校验模式。

需要用框架自带的旧格式模型做对照时，修改同一文件：

```yaml
checkpoint: checkpoints/CIFAR10_unweighted_fedavg_0.5/resnet18_round_2000_dir_${alpha}.pth
checkpoint_validation: legacy
```

旧格式缺少预训练来源与分区元数据，`legacy` 模式允许加载，保留实际记录轮次检查和模型权重严格匹配。标记为 `clean_attack_baseline` 的新模型始终检查来源和分区，即使配置为 `legacy`。

`baseline_checkpoint_path` 保留为 `checkpoints/CIFAR10_a3fl_aligned_seed_${seed}/resnet18_round_2000_dir_${alpha}.pth`，用于干净预训练导出与默认加载；切换对照实验输入时不改预训练导出位置。原来的两参数启动指令保持不变。

终端和指定日志同步显示完整输出，父目录自动创建；相对日志路径以调用脚本时的目录为准。日志文件必须为新文件，避免覆盖已有结果。模型、CSV 和实际运行配置仍由 Hydra 保存到 `outputs/a3fl_attack/` 或 `outputs/neurotoxin_attack/` 下的运行时间目录。脚本失败时会返回训练程序的非零退出码。

旧入口 `a3fl_paper_baselines.sh` 已改名为 `run_attack.sh`，日常不再需要传入 `METHODS`、`SEEDS`、`CHECKPOINT` 等环境变量。激活原训练环境即可，默认使用可见 GPU 0；环境已有的 `CUDA_VISIBLE_DEVICES` 仍会保留。需要调整实验参数时编辑原生配置文件，而不是扩展启动指令。预训练继续使用独立的 `cifar10_a3fl_pretrain.yaml`。

服务器运行 A3FL 时需先同步本次改动的源码和配置，继续使用服务器已有的正确模型。不要从修复前的攻击结束模型中途切换，以免同一条曲线混用两种训练设置。

本次已验证：相同模型和缓存批次下，新旧良性训练函数给出完全一致的参数与 BatchNorm 状态；启用尾批次合并则改变局部更新。两个可选训练开关现已默认关闭。seed、数据分区、恶意池和选人协议仍与1201实验不同，恢复原生批次与 RNG 语义不等于完整复现旧曲线；各因素对 ASR 的贡献仍需同一攻击结束快照上的恢复阶段消融。
