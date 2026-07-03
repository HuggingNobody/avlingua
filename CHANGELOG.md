# 更新日志

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 规范，
版本号采用 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.3.0] - 2026-07-03

### Added
- Q-Former 查询重采样投影器（可学习查询 + 多头交叉注意力）。
- 跨模态对比对齐模块 `alignment`：InfoNCE、余弦相似度矩阵、Recall@K、median rank。
- 解码栈支持 top-k / top-p / 温度 / 重复惩罚。
- 命令行 `avlingua`：`demo` / `caption` / `info` 子命令。

### Changed
- `MockLLM` 改为按「非空白字符」计数 token，正确支持中文截断。
- 描述子里加入量化指纹，使生成结果随输入内容变化。

## [0.2.0] - 2026-07-03

### Added
- 线性与 MLP 投影器，统一 `BaseProjector` 接口。
- 多模态提示词组装：`<audio>` / `<video>` 占位符展开。
- 视频抽帧策略（均匀 / 帧率 / 关键帧）与合成数据工具。
- 评测指标：BLEU、ROUGE-L、CIDEr、精确匹配、token-F1。

### Changed
- 配置对象支持 JSON 读写，可选 YAML。

## [0.1.0] - 2026-07-03

### Added
- 项目骨架、NumPy 数值算子与 mock 音视频编码器。
- 确定性 mock 语言模型后端，打通端到端推理链路。

[Unreleased]: https://github.com/HuggingNobody/avlingua/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/HuggingNobody/avlingua/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/HuggingNobody/avlingua/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/HuggingNobody/avlingua/releases/tag/v0.1.0
