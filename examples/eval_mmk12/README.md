# MMK12 数据集评估指南

这个目录包含了在 MMK12-RL-test 数据集上评估 Qwen2.5-VL-7B-Instruct 模型的完整脚本。

## 📁 文件说明

- `mmk12_eval.yaml` - 评估配置文件
- `eval_mmk12.sh` - 评估启动脚本
- `../../scripts/convert_parquet_to_jsonl.py` - 数据格式转换脚本
- `../../scripts/models/qwen2.5-vl-7B.sh` - 模型架构配置

## 🚀 快速开始

### 步骤 1: 转换数据格式

SLIME 需要 JSONL 格式的数据集，需要先将 Parquet 转换为 JSONL：

```bash
# 首先查看 Parquet 文件的结构
python3 scripts/convert_parquet_to_jsonl.py \
    --input /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet \
    --output /tmp/test.jsonl \
    --dry-run

# 根据输出的字段名，指定正确的 prompt 和 label 字段
# 例如，如果字段名是 'question' 和 'answer'：
python3 scripts/convert_parquet_to_jsonl.py \
    --input /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet \
    --output /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.jsonl \
    --prompt-key question \
    --label-key answer

# 如果有图像字段（VL 模型）：
python3 scripts/convert_parquet_to_jsonl.py \
    --input /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet \
    --output /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.jsonl \
    --prompt-key question \
    --label-key answer \
    --image-key image_path
```

### 步骤 2: 配置评估参数

编辑 `mmk12_eval.yaml` 根据需要调整参数：

```yaml
eval:
  defaults:
    n_samples_per_eval_prompt: 4    # 每个问题生成的答案数量
    temperature: 0.6                 # 采样温度
    top_p: 0.95                      # Top-p 采样
    max_response_len: 8192          # 最大响应长度
```

### 步骤 3: 配置评估脚本

编辑 `eval_mmk12.sh` 根据你的环境调整以下参数：

```bash
# GPU 配置
NUM_GPUS=8                                    # 可用 GPU 数量
--rollout-num-gpus-per-engine 1              # 每个推理引擎使用的 GPU 数
--tensor-model-parallel-size 1               # 张量并行度（如果模型很大可以增加）

# 批处理配置
--rollout-batch-size 8                       # Rollout 批次大小
--max-tokens-per-gpu 4096                    # 每个 GPU 的最大 token 数

# 内存配置
--sglang-mem-fraction-static 0.85            # SGLang 使用的显存比例
```

### 步骤 4: 运行评估

```bash
cd /home/user/slime
chmod +x examples/eval_mmk12/eval_mmk12.sh
./examples/eval_mmk12/eval_mmk12.sh
```

## ⚙️ 高级配置

### 调整并行度

如果你的 GPU 内存不足，可以降低并行度：

```bash
# 在 eval_mmk12.sh 中修改：
--rollout-num-gpus-per-engine 1      # 每个引擎 1 个 GPU
--rollout-batch-size 4               # 减小批次大小
--max-tokens-per-gpu 2048            # 减少每个 GPU 的 token 数
```

如果有多个 GPU 且模型很大，可以增加张量并行：

```bash
--tensor-model-parallel-size 2       # 使用 2 个 GPU 并行
--rollout-num-gpus-per-engine 2      # 相应调整引擎 GPU 数
```

### 启用 WandB 日志

在 `eval_mmk12.sh` 中取消注释 WandB 配置：

```bash
WANDB_ARGS=(
   --use-wandb
   --wandb-project mmk12-eval
   --wandb-group qwen2.5-vl-7b
   --wandb-key ${WANDB_KEY}
)
```

然后设置环境变量：
```bash
export WANDB_KEY=your_wandb_api_key
./examples/eval_mmk12/eval_mmk12.sh
```

### 仅评估模式（不训练）

当前脚本配置为最小化训练，主要用于评估：

```bash
--num-rollout 1                      # 最小 rollout 数
--eval-interval 1                    # 每个 rollout 都评估
--skip-eval-before-train             # 跳过训练前的初始评估
```

如果你想完全跳过训练，只做评估，可以：
1. 设置 `--num-rollout 0`（如果支持）
2. 或者只运行一次 rollout 然后手动停止

## 📊 查看评估结果

评估结果会输出到：
1. **控制台输出** - 实时显示评估指标
2. **WandB Dashboard** - 如果启用了 WandB，在 dashboard 上查看详细指标
3. **Ray Dashboard** - 访问 http://localhost:8265 查看任务状态

评估指标包括：
- 平均奖励分数
- 截断率（truncation rate）
- 每个数据集的详细统计

## 🔧 故障排查

### 问题 1: 数据格式错误

**错误**: `KeyError: 'prompt'` 或 `KeyError: 'label'`

**解决**: 检查转换脚本的字段映射是否正确
```bash
# 先查看原始数据结构
python3 scripts/convert_parquet_to_jsonl.py \
    --input /mnt/data/yyh/datasets/mmk12/MMK12-RL-test.parquet \
    --output /tmp/test.jsonl \
    --dry-run
```

### 问题 2: GPU 内存不足

**错误**: `CUDA out of memory`

**解决**:
1. 减少批次大小: `--rollout-batch-size 4`
2. 减少最大 token 数: `--max-tokens-per-gpu 2048`
3. 增加内存释放: `--sglang-mem-fraction-static 0.7`
4. 增加张量并行: `--tensor-model-parallel-size 2`

### 问题 3: 模型加载失败

**错误**: 模型配置不匹配

**解决**:
检查模型路径是否正确，并确认模型架构配置。如果 Qwen2.5-VL 的架构与 Qwen2.5 不同，需要调整 `scripts/models/qwen2.5-vl-7B.sh` 中的参数。

### 问题 4: Vision-Language 模型特殊处理

如果模型需要处理图像输入，可能需要：
1. 自定义 rollout 函数处理图像数据
2. 使用 `--eval-function-path` 指定自定义评估函数
3. 确保数据集包含图像路径或图像数据

## 📝 数据集格式要求

转换后的 JSONL 文件格式：

```jsonl
{"prompt": "问题内容", "label": "正确答案"}
{"prompt": "问题内容", "label": "正确答案"}
```

如果有图像（VL 模型）：
```jsonl
{"prompt": "问题内容", "label": "正确答案", "image": "/path/to/image.jpg"}
```

## 🔗 相关文档

- [SLIME 使用指南](../../docs/en/get_started/usage.md)
- [评估配置说明](../../docs/en/get_started/usage.md#evaluation)
- [多任务评估示例](../eval_multi_task/README.md)

## 💡 提示

1. **首次运行**: 建议先用小批次测试，确保配置正确
2. **内存优化**: 如果内存紧张，优先调整 `--sglang-mem-fraction-static` 和批次大小
3. **性能监控**: 使用 Ray Dashboard 监控资源使用情况
4. **结果验证**: 检查评估输出的奖励分数是否合理

## 📧 需要帮助？

如果遇到问题：
1. 检查日志输出中的详细错误信息
2. 参考 SLIME 官方文档
3. 在 GitHub Issues 中搜索类似问题
