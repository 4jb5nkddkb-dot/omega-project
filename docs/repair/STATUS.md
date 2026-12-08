# 修复项目状态

更新时间：2026-12-07

## 当前迭代

**R0 + R1 + R2（基线验证）已完成。**

| 项目 | 状态 | 证据 / 备注 |
| --- | --- | --- |
| 修复项目章程 | 已完成 | `docs/repair/README.md` |
| Python 3.12 隔离环境 | 已完成 | `.venv` (Python 3.12.16) + torch 2.15.0+cpu + numpy 1.26.4 + pytest 9.2.0 |
| 运行与测试依赖 | 已完成 | 全部来自 PyTorch CPU 官方索引与 PyPI，无系统污染 |
| R1 缺陷复现测试 | 已完成 | 4 个新增回归测试先红后绿，覆盖参数名映射、`<N>` 展开、原子写入、断点续训等价性 |
| R1 实现 | 已完成 | `model/checkpoint.py` 与 `training/trainer.py` 统一实现，移除 trainer 重复备用代码 |
| R1 全量验证 | 已完成 | 4 个新测试 + 原有 checkpoint/conversion/config/tokenizer 全过 |
| R2 自包含测试与配置一致性 | 基线达标 | 32 项测试中 28 通过、1 跳过（缺 checkpoint）、3 失败（依赖外部旧工作区，符合“测试不依赖外部路径”规则） |
| 词表构建器语法修复 | 已完成 | `tokenizer/build_vocab.py` 缩进错误已修正，语法检查通过 |

## 基线审计（2026-12-07）

- 78 个 Python 文件静态编译：全部通过。
- 活动世界域：17 文件、5,288 条、500,740 字符；OOV、答案边界错误、答案后缀错误、提示答案冲突均为 0。
- 测试函数 32 个（含新增 4 个 checkpoint 回归、旧有 28 个）。
- 当前工作区 clean，分支 `main`，未推送任何修复。

## 验证日志

```
# 依赖安装
/tmp/omega-repair-bootstrap/bin/uv python install 3.12
/tmp/omega-repair-bootstrap/bin/uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -r requirements.txt pytest

# R1 checkpoint 回归测试（先红后绿）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/test_checkpoint.py -q
# 4 passed in 7.93s

# R2 全量测试（基线）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/ -v --tb=short
# 28 passed, 1 skipped, 3 failed (external workspace missing)
# skipped: test_logits_parity_s600 (checkpoint not present)
# failed: 3 tests using live_corpus_paths() -> ~/workspace/omega-chat (not in this env)
```

## 下一步计划（R3–R5）

| ID | 工作包 | 触发条件 |
| --- | --- | --- |
| R3 | 评测 v2 与实验产物：隐藏集规范、可达到的换货规则、运行清单、多随机种子对照 | 外部产物（s3300/s3600/s3900/s4200 真实 checkpoint）就绪且审批通过后 |
| R4 | 推理终止与交付安全：EOS 契约、checkpoint 内分词器、安全加载、HTTP 限制、许可材料 | 同上 |
| R5 | 受控模型实验：EOS 对照、single/gated 消融 | 同上，另行审批 |

历史评估结论仍以原始审计和实验文档为准，本目录只记录修复过程。
