# 贡献指南

感谢你对 AVLingua 的兴趣！本项目希望保持「核心零重依赖、可离线跑通、
组件可插拔」的取舍，欢迎在此基础上补充新的编码器、投影器、指标或后端。

## 开发环境

```bash
git clone https://github.com/HuggingNobody/avlingua.git
cd avlingua
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## 提交前自检

```bash
ruff check src tests      # 静态检查
ruff format src tests     # 代码格式化
mypy                      # 类型检查
pytest --cov=avlingua     # 单测 + 覆盖率
```

CI 会在 Python 3.10–3.12 上重复以上检查，请确保本地全部通过再发 PR。

## 代码约定

- 核心模块**只允许依赖 NumPy**；任何 torch / transformers 相关代码都要放进
  `llm/torch_backend.py` 之类的可选模块，并用延迟 import 包裹。
- 新增编码器/投影器/后端时，请继承对应基类并补充镜像测试。
- 公开函数写清晰的中文 docstring；仅在「为什么」不直观时才加行内注释。
- 保持提交粒度小、聚焦单一改动。

## 提 Bug / 需求

请使用 issue 模板，尽量给出最小可复现片段与运行环境信息。

## 行为准则

参与本项目即表示你同意遵守 [行为准则](CODE_OF_CONDUCT.md)。
