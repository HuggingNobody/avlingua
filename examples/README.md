# 示例

以下示例全部使用离线的 mock 后端，`pip install -e .` 后即可直接运行，
无需 GPU、torch 或联网。

| 文件 | 演示内容 |
| --- | --- |
| [`01_video_caption.py`](01_video_caption.py) | 视频描述：Q-Former 投影器 + 生成 |
| [`02_av_qa.py`](02_av_qa.py) | 视听问答：视觉/听觉侧重不同的提问 |
| [`03_instruction_following.py`](03_instruction_following.py) | 指令跟随 + BLEU/ROUGE-L 评测闭环 |
| [`04_custom_projector.py`](04_custom_projector.py) | 自定义投影器（继承 `BaseProjector`） |

运行：

```bash
python examples/01_video_caption.py
python examples/03_instruction_following.py
```

> 说明：mock 后端的语义质量有限（它从特征统计里读出 grounded 描述子），
> 主要用于打通链路、教学与测试。要获得真实的视听理解质量，请安装
> `avlingua[torch]` 并在配置里指定预训练编码器与 LLM。
