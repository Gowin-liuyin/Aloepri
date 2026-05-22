# AloePri Paper-Aligned Project

这是从原仓库拆出来的独立项目副本。主入口不再按历史阶段编号组织，而是按论文机制组织：

- `offline_obfuscation`: 离线模型混淆与论文对齐 checkpoint 导出
- `private_inference`: 在线 token 混淆推理与输出恢复
- `release`: 标准部署发布包
- `evaluation`: correctness 与 privacy attack 评测

原仓库文件没有被移动或修改。新项目已经可以作为独立文件夹移动；源码和内部实现都位于本目录内。

## 目录

```text
paper_aligned_project/
  README.md
  pyproject.toml
  src/                         # 新项目源码主表面
    aloepri/                   # 论文机制模块化实现
    security_qwen/             # Qwen 隐私评测实现
  scripts/
    offline_obfuscation/       # 论文对齐 checkpoint 导出
    release/                   # release bundle 导出与推理
    evaluation/                # correctness / privacy 评测
  tests/                       # 原测试副本
```

更完整的逐文件说明见 `docs/FULL_PROJECT_ARCHITECTURE.md`。

## 推荐流程

### Qwen

```bash
python scripts/offline_obfuscation/export_qwen_checkpoint.py \
  --export-dir artifacts/qwen/paper_consistent_checkpoint \
  --materialize

python scripts/release/export_qwen_bundle.py \
  --export-dir artifacts/qwen/release_bundle \
  --materialize

python scripts/release/infer_bundle.py \
  --bundle-dir artifacts/qwen/release_bundle \
  --profile default \
  --prompt "请用一句话介绍你自己。"
```

### Llama-3.2-3B-Instruct

```bash
cd /home/nss-d/confounding_reasoning
conda activate aloepri

CUDA_VISIBLE_DEVICES=0 python scripts/offline_obfuscation/export_llama_checkpoint.py \
  --model-dir /home/nss-marker/dcy/code/ModelSplit/models/Llama-3.2-3B-Instruct \
  --export-dir artifacts/llama_3_2_3b_instruct/paper_consistent_checkpoint \
  --device cuda \
  --dtype bfloat16 \
  --alpha-e 0.02 \
  --alpha-h 0.01

python scripts/release/export_llama_bundle.py \
  --source-dir artifacts/llama_3_2_3b_instruct/paper_consistent_checkpoint \
  --export-dir artifacts/llama_3_2_3b_instruct/release_bundle \
  --materialize

CUDA_VISIBLE_DEVICES=0 python scripts/release/infer_bundle.py \
  --bundle-dir artifacts/llama_3_2_3b_instruct/release_bundle \
  --profile default \
  --prompt "请用一句话介绍你自己。" \
  --max-new-tokens 32 \
  --dtype bfloat16
```

`export_llama_checkpoint.py` 默认混淆全部 decoder layers。只有需要限制前 N 层时才传 `--num-layers N`。

如果需要在 CPU 上验证流程，可使用：

```bash
python scripts/offline_obfuscation/export_llama_checkpoint.py \
  --model-dir /home/nss-marker/dcy/code/ModelSplit/models/Llama-3.2-3B-Instruct \
  --export-dir artifacts/llama_3_2_3b_instruct/paper_consistent_checkpoint \
  --device cpu \
  --dtype float32 \
  --alpha-e 0.02 \
  --alpha-h 0.01

python scripts/release/export_llama_bundle.py \
  --source-dir artifacts/llama_3_2_3b_instruct/paper_consistent_checkpoint \
  --export-dir artifacts/llama_3_2_3b_instruct/release_bundle \
  --materialize
```

## 实现层说明

新入口只使用论文语义命名。迁移过来的底层实现已经放入 `src/aloepri/_implementation/`，它是本项目内部实现包，不依赖原仓库目录。

| 新语义 | 当前入口 |
| --- | --- |
| paper-consistent checkpoint | `src/aloepri/checkpoints/` |
| release bundle | `src/aloepri/release/` |
| standard checkpoint export | `src/aloepri/pipelines/` |
| internal implementation | `src/aloepri/_implementation/` |

## 验证

```bash
python -m pytest tests/test_aloepri_qwen_adapter.py tests/test_aloepri_llama_adapter.py tests/test_keymat.py
```
