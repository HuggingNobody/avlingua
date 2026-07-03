# AVLingua

**把预训练音视频编码器接入大语言模型的多模态框架**——一条链路统一「视听问答、视频描述与多模态指令跟随」。

[![CI](https://github.com/HuggingNobody/avlingua/actions/workflows/ci.yml/badge.svg)](https://github.com/HuggingNobody/avlingua/actions/workflows/ci.yml)
[![CodeQL](https://github.com/HuggingNobody/avlingua/actions/workflows/codeql.yml/badge.svg)](https://github.com/HuggingNobody/avlingua/actions/workflows/codeql.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-orange.svg)](https://github.com/astral-sh/ruff)

AVLingua 把音频编码器（如 Whisper / BEATs）与视频编码器（如 CLIP-ViT / VideoMAE）
产出的特征，经由**投影器 / 适配层**映射进大语言模型的词嵌入空间，再把这些
模态 token 织进多模态提示词，交给 LLM 完成生成式的视听理解任务。

整套推理链路是：

```
原始信号 ──▶ 模态编码器 ──▶ 投影器 ──▶ 多模态提示词 ──▶ 语言模型 ──▶ 文本
 (音/视频)     (T, D_enc)     (M, D_llm)    <video><audio>…        (回答/描述)
```

