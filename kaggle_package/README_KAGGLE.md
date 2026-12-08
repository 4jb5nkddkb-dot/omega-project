# Omega Gated - Kaggle 训练包

## 🚀 5 分钟上手

### 1. 准备 Kaggle Dataset (存检查点)
```bash
# 本地
cd checkpoints
kaggle datasets init -p omega-gated-checkpoints
# 编辑生成的 dataset-metadata.json (填 id, title)
kaggle datasets create -p . -m "initial s600 checkpoint"
```

### 2. 创建 Kaggle Notebook
1. 打开 https://www.kaggle.com/code 新建 Notebook
2. **Settings → Accelerator → GPU T4×2** (或 P100)
3. **Settings → Add Data → 选你的 `omega-gated-checkpoints` Dataset**
4. 上传 `train_kaggle.ipynb` (File → Import Notebook)

### 3. 修改两个路径
```python
# train_kaggle.ipynb 第 2 个 cell
CKPT_DIR = '/kaggle/input/omega-gated-checkpoints'  # 改成你的 dataset 名称
```

### 4. Run All
点击 **Run All**，约 15-20 分钟跑完 300 步。

### 5. 自动保存回 Dataset
训练结束后自动运行 `kaggle datasets version`，需在 Notebook 设置里加 Kaggle API Token (Settings → Secrets → KAGGLE_KEY/KAGGLE_USERNAME)。

---

## 📁 目录结构
```
kaggle_package/
├── requirements-kaggle.txt      # pip install -r
├── kaggle_dataset_metadata.json # dataset 元数据
├── train_kaggle.ipynb           # 直接上传的 Notebook
└── README_KAGGLE.md             # 本文档
```

---

## 🔧 常见问题

| 问题 | 解决 |
|------|------|
| `FileNotFoundError: /kaggle/input/...` | 检查 Dataset 名称、Settings→Add Data 是否挂载 |
| `CUDA out of memory` | 减小 batch size (`--batch 4`)、加 `--amp` |
| `ModuleNotFoundError` | 确保第一个 cell 完整跑完安装依赖 |
| 训练中断 | Kaggle 30h 限制，用 `--resume` 续跑 |

---

## 📊 预期结果 (s600 → s900)

| 指标 | 目标 | s600 基线 |
|------|------|-----------|
| Gate Probing (推理域 g) | > 0.6 | 0.0000 |
| Loop 12/12 | ≥ 12/12 | 3/12 |
| Q-Probe | ≥ 16/17 | 3/17 |
| Causal Q0 | ≥ 4/7 | 1/7 |

---

## 📦 包含文件
```
kaggle_package/
├── requirements-kaggle.txt      # CUDA torch + deps
├── kaggle_dataset_metadata.json # 数据集元数据模板
├── train_kaggle.ipynb           # 直接上传跑
└── README_KAGGLE.md             # 本文档
```
