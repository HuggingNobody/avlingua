# 用法

## 安装

```bash
pip install avlingua              # 纯 NumPy 核心
pip install "avlingua[torch]"     # 追加 torch + transformers 后端
```

## 端到端推理

```python
from avlingua import AVLinguaConfig, AVLinguaModel, GenerationConfig
from avlingua.data import synth_sample

model = AVLinguaModel.from_config(AVLinguaConfig())
sample = synth_sample(seed=0)

# 视频描述
print(model.caption(sample))

# 视听问答
print(model.answer(sample, "画面里发生了什么？"))

# 显式控制解码
cfg = GenerationConfig(max_new_tokens=48, greedy=True)
print(model.generate(sample, "请概括内容。", cfg).text)
```

## 选择投影器

```python
from avlingua.config import ProjectorConfig

# 长视频建议用 Q-Former，把逐帧特征压成固定 32 个 token
config = AVLinguaConfig(projector=ProjectorConfig(kind="qformer", num_query_tokens=32))
model = AVLinguaModel.from_config(config)
```

## 单模态

```python
import numpy as np
from avlingua import AVLinguaConfig, AVLinguaModel, AVSample
from avlingua.config import EncoderConfig

# 只用音频
config = AVLinguaConfig(video=None, audio=EncoderConfig(dim=256))
model = AVLinguaModel.from_config(config)
model.answer(AVSample(audio=np.zeros(16000), audio_sr=16000.0), "有什么声音？")
```

## 分步调用

```python
sample = synth_sample(seed=1)
segment = model.encode(sample)         # 各模态 (T, D) 特征
projected = model.project(segment)     # 各模态 (M, D_llm) token
print(projected["video"].shape)
```

## 配置读写

```python
config = AVLinguaConfig()
config.save("model.json")
restored = AVLinguaConfig.load("model.json")   # .yaml 需安装 PyYAML
```

