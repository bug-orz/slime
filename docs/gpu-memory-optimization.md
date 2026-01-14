# GPU 显存优化指南 (GPU Memory Optimization Guide)

本文档介绍如何解决训练过程中的 GPU 显存溢出 (Out of Memory, OOM) 问题。

## 问题诊断

### 典型的 OOM 错误信息

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.83 GiB.
GPU 0 has a total capacity of 79.10 GiB of which 5.07 GiB is free.
```

### OOM 的常见原因

1. **batch size 过大** - 每个 micro-batch 占用的显存超过 GPU 容量
2. **max-tokens-per-gpu 设置过高** - 动态批处理时每个 GPU 处理的 token 数太多
3. **显存碎片化** - 同一 GPU 上运行多个进程导致显存碎片
4. **未启用 gradient checkpointing** - 激活值占用大量显存
5. **长序列** - 输入/输出序列过长

## 解决方案（按优先级排序）

### 1. 降低 `max-tokens-per-gpu` ⭐⭐⭐⭐⭐

**最有效的方法！** 这是控制显存使用的最直接参数。

```bash
# 原始配置
--max-tokens-per-gpu 9216

# 优化配置（逐步尝试）
--max-tokens-per-gpu 4608   # 减半
--max-tokens-per-gpu 3072   # 如果还有问题
--max-tokens-per-gpu 2048   # 最保守的设置
```

**工作原理：**
- 使用动态批处理时 (`--use-dynamic-batch-size`)，此参数限制每个 GPU 处理的最大 token 数
- 降低此值会增加梯度累积步数，但不影响最终训练效果
- 只会稍微降低训练速度，但能显著减少显存使用

### 2. 启用 Gradient Checkpointing ⭐⭐⭐⭐⭐

**强烈推荐！** 用计算换显存。

```bash
--gradient-checkpointing
```

**效果：**
- 显存节省：30-50%
- 速度影响：降低 20-30%
- 适用场景：几乎所有训练任务

### 3. 降低 `global-batch-size` ⭐⭐⭐⭐

减少全局 batch size 会增加梯度累积步数。

```bash
# 原始配置
--global-batch-size 64

# 优化配置
--global-batch-size 32   # 减半
--global-batch-size 16   # 如果还有问题
```

**注意：**
- 不影响最终训练效果（有效 batch size 相同）
- 增加训练步数，可能稍微降低速度
- 配合 `max-tokens-per-gpu` 调整效果最佳

### 4. 启用 CUDA Cache 清理 ⭐⭐⭐

在每次 backward 前清理 CUDA cache。

```bash
--clear-cache-before-backward
```

**效果：**
- 显存节省：5-10%
- 速度影响：<5%
- 有助于减少显存碎片

### 5. 降低 SGLang 显存占用 ⭐⭐⭐

调整 rollout 引擎的显存使用。

```bash
# 原始配置
--sglang-mem-fraction-static 0.75

# 优化配置
--sglang-mem-fraction-static 0.65  # 或 0.60
```

**适用场景：**
- 使用 `--colocate` 时（rollout 和 training 共享 GPU）
- 为训练预留更多显存

### 6. 启用 CPU Offloading ⭐⭐

将部分数据和计算卸载到 CPU。

```bash
--fsdp-cpu-offload
```

**效果：**
- 显存节省：可以训练更大的模型
- 速度影响：降低 50-100%（显著变慢）
- 适用场景：显存严不足时的最后手段

### 7. 设置 PyTorch 显存分配器

通过环境变量优化显存分配。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512
```

**效果：**
- 减少显存碎片
- 提高显存使用效率

## 推荐配置组合

### 配置 1：保守型（几乎不会 OOM）

```bash
TRAIN_BACKEND_ARGS=(
   --train-backend fsdp
   --gradient-checkpointing          # 启用
   --clear-cache-before-backward     # 启用
)

PERF_ARGS=(
   --use-dynamic-batch-size
   --max-tokens-per-gpu 2048         # 很保守
)

ROLLOUT_ARGS=(
   --global-batch-size 16            # 减小
   --sglang-mem-fraction-static 0.60 # 减小
)
```

### 配置 2：平衡型（推荐）

```bash
TRAIN_BACKEND_ARGS=(
   --train-backend fsdp
   --gradient-checkpointing          # 启用
   --clear-cache-before-backward     # 启用
)

PERF_ARGS=(
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4608         # 适中
)

ROLLOUT_ARGS=(
   --global-batch-size 32            # 适中
   --sglang-mem-fraction-static 0.65 # 适中
)
```

### 配置 3：激进型（最快速度）

```bash
TRAIN_BACKEND_ARGS=(
   --train-backend fsdp
   --gradient-checkpointing          # 启用
   # 不启用 clear-cache-before-backward
)

PERF_ARGS=(
   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216         # 较高
)

ROLLOUT_ARGS=(
   --global-batch-size 64            # 较高
   --sglang-mem-fraction-static 0.75 # 较高
)
```

## 示例脚本

参考 `scripts/run-qwen3-4B-fsdp-memory-optimized.sh` 获取完整的显存优化配置。

## 调试技巧

### 1. 监控显存使用

训练时添加以下参数查看详细显存信息：

```bash
--dump-details /path/to/dump
```

### 2. 记录显存历史

```bash
--record-memory-history
--memory-snapshot-path snapshot.pickle
```

然后使用 PyTorch 的 memory profiler 分析：

```python
import pickle
import torch

with open('snapshot.pickle', 'rb') as f:
    snapshot = pickle.load(f)

# 分析显存使用
```

### 3. 使用 nvidia-smi 监控

在另一个终端运行：

```bash
watch -n 1 nvidia-smi
```

## 常见问题

### Q: 降低 max-tokens-per-gpu 会影响训练效果吗？

**A:** 不会。只要 `global-batch-size` 保持不变，最终的训练效果完全一致。降低 `max-tokens-per-gpu` 只会增加梯度累积步数，对收敛没有影响。

### Q: gradient checkpointing 为什么能节省显存？

**A:** 正常训练时，前向传播的所有激活值都会保存在显存中，用于反向传播计算梯度。Gradient checkpointing 只保存部分激活值，在反向传播时重新计算需要的激活值，用计算时间换显存空间。

### Q: 为什么 GPU 上有这么多进程？

**A:** 这通常是由于：
1. Ray 启动了多个 worker 进程
2. SGLang rollout 引擎占用了部分 GPU
3. 之前的训练任务没有正确清理

运行以下命令清理：

```bash
pkill -9 python
pkill -9 ray
pkill -9 sglang
ray stop --force
```

### Q: 如何选择合适的 max-tokens-per-gpu？

**A:** 经验公式：

```
max-tokens-per-gpu ≈ (可用显存 GB) * 800 / (模型大小 B)

示例：
- 4B 模型，80GB GPU: 80 * 800 / 4 = 16000
- 4B 模型，40GB GPU: 40 * 800 / 4 = 8000
```

从保守值开始（如 4608），逐步增加直到出现 OOM，然后回退到安全值。

## 紧急处理流程

如果训练过程中遇到 OOM：

1. **立即降低 max-tokens-per-gpu**
   ```bash
   --max-tokens-per-gpu 2048
   ```

2. **确保启用 gradient checkpointing**
   ```bash
   --gradient-checkpointing
   ```

3. **降低 global-batch-size**
   ```bash
   --global-batch-size 16
   ```

4. **清理 GPU 进程**
   ```bash
   pkill -9 python; ray stop --force
   ```

5. **如果还不行，启用 CPU offload**
   ```bash
   --fsdp-cpu-offload
   ```

## 性能影响总结

| 优化方法 | 显存节省 | 速度影响 | 推荐度 |
|---------|---------|---------|--------|
| 降低 max-tokens-per-gpu | ⭐⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐⭐ |
| Gradient checkpointing | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 降低 global-batch-size | ⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐ |
| Clear cache before backward | ⭐⭐ | ⭐ | ⭐⭐⭐ |
| 降低 sglang-mem-fraction | ⭐⭐ | - | ⭐⭐⭐ |
| CPU offload | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |

⭐ 越多表示影响越大

## 参考资料

- [PyTorch Memory Management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [FSDP Best Practices](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- Slime 配置示例: `scripts/run-qwen3-4B-fsdp-memory-optimized.sh`
