# API 参考

以下列出稳定的公开接口。`from avlingua import ...` 可直接导入带 ★ 的符号。

## 顶层模型

### ★ `AVLinguaModel`

```python
AVLinguaModel(audio_encoder, video_encoder, projector, llm, tokenizer=None)
```

- `from_config(config: AVLinguaConfig) -> AVLinguaModel`：按配置装配。
- `encode(sample: AVSample) -> EncodedSegment`：编码各模态。
- `project(segment) -> dict[str, ndarray]`：投影到 LLM 空间。
- `generate(sample, instruction, config=None) -> GenerationOutput`：端到端生成。
- `caption(sample, config=None) -> str`：视频描述。
- `answer(sample, question, config=None) -> str`：视听问答。

### ★ `AVSample`

```python
AVSample(audio=None, audio_sr=16000.0, video=None, video_fps=1.0)
```

一次推理的输入；音频为一维波形，视频为 `(T,H,W)` 或 `(T,H,W,C)`。

## 配置

### ★ `AVLinguaConfig`

字段：`audio: EncoderConfig | None`、`video: EncoderConfig | None`、
`projector: ProjectorConfig`、`llm: LLMConfig`、`generation: GenerationConfig`。

方法：`to_dict()` / `from_dict()` / `save(path)` / `load(path)`。

### ★ `EncoderConfig` / `ProjectorConfig` / `LLMConfig`

- `EncoderConfig(name="mock", dim=256, params={})`
- `ProjectorConfig(kind="mlp", num_query_tokens=32, hidden_dim=None, num_heads=4)`
- `LLMConfig(backend="mock", hidden_dim=384, model_name=None)`

## 编码器

- ★ `MockAudioEncoder(output_dim=256, window_seconds=0.5, hop_seconds=0.25, seed=0)`
- ★ `MockVideoEncoder(output_dim=256, grid=4, fps=1.0, seed=1)`
- `BaseEncoder.encode(signal, sample_rate) -> ModalityFeatures`

## 投影器

- ★ `LinearProjector(input_dim, output_dim, seed=0)`
- ★ `MLPProjector(input_dim, output_dim, hidden_dim=None, seed=0)`
- ★ `QFormerProjector(input_dim, output_dim, num_query_tokens=32, num_heads=4, ffn_mult=4, seed=0)`
- 均实现 `project(features: (T, D_in)) -> (M, D_out)`。
- `mean_pool(features, num_segments)` / `attentive_pool(features, query)`

## 提示词

- `PromptBuilder(tokenizer=None).build(template, modality_embeddings) -> MultimodalPrompt`
- `MultimodalPrompt.num_modality_tokens` / `modality_embeddings()`

## 生成

### ★ `GenerationConfig`

```python
GenerationConfig(max_new_tokens=64, temperature=0.7, top_k=0,
                 top_p=1.0, repetition_penalty=1.0, greedy=True, seed=0)
```

### ★ `GenerationOutput`

字段：`text`、`finish_reason`、`num_prompt_tokens`、`num_generated_tokens`。

其他：`sample_next_token(logits, config, generated=(), rng=None)`、
`apply_repetition_penalty(logits, generated, penalty)`。

## 语言模型

- ★ `MockLLM(hidden_dim=384).generate(prompt, config) -> GenerationOutput`
- `TorchCausalLLM(model_name="gpt2", hidden_dim=768)`（需 `[torch]`）

## 对齐与检索

- ★ `info_nce_loss(audio_emb, video_emb, temperature=0.07) -> float`
- `cosine_similarity_matrix(a, b)` / `recall_at_k(sim, k)` / `median_rank(sim)`
- ★ `RetrievalReport.from_similarity(sim)`

## 指标

`bleu`、`rouge_l`、`cider`、`exact_match`、`token_f1`、`tokenize`。

## 数据

`synth_audio`、`synth_video`、`synth_sample`、`read_manifest`、`AVExample`。

## 抽帧

`uniform_indices`、`fps_indices`、`keyframe_indices`、`sample_frames`。
