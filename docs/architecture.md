# 架构

AVLingua 把「生成式视听理解」抽象成一条**单向数据流**，每一环都是可替换的
组件：

```
┌──────────┐   ┌──────────┐   ┌───────────┐   ┌──────────────┐   ┌────────┐
│  原始信号  │──▶│  编码器   │──▶│   投影器   │──▶│  多模态提示词  │──▶│  语言模型 │──▶ 文本
│ 音频/视频  │   │ (T,D_enc)│   │ (M,D_llm) │   │ <video><audio>│   │  生成     │
└──────────┘   └──────────┘   └───────────┘   └──────────────┘   └────────┘
```

## 分层

### 1. 编码器 `avlingua.encoders`

把原始波形 / 帧序列映射成定长的特征序列 `ModalityFeatures(T, D)`，并附带
逐步时间戳。离线核心提供确定性的 `MockAudioEncoder` / `MockVideoEncoder`：

- 音频：滑窗 → 对数能量谱统计 → 固定随机基投影；
- 视频：逐帧网格均值 + 梯度边缘统计 → 固定随机基投影。

真实场景把它们替换为 Whisper / BEATs / CLIP-ViT / VideoMAE 等预训练编码器，
只要输出同样的 `(T, D)` 结构即可。

### 2. 投影器 `avlingua.projectors`

模态适配层，把 `D_enc` 维特征映射进 LLM 的 `D_llm` 词嵌入空间。三种实现：

| 投影器 | 输出长度 | 特点 |
| --- | --- | --- |
| `LinearProjector` | T | 最轻量，逐 token 线性映射 |
| `MLPProjector` | T | `Linear→GELU→Linear`，拟合更强 |
| `QFormerProjector` | M（固定） | 可学习查询 + 交叉注意力，压缩长序列 |

前两者保留逐帧 token；Q-Former 把变长序列重采样成固定数目的查询 token，
对长视频更省 LLM 上下文。

### 3. 提示词组装 `avlingua.prompt`

LLM 只接受一维序列，因此需要把文本与模态嵌入交织：模板里的 `<audio>` /
`<video>` 占位符被替换成对应的嵌入块，其余文字照常保留。`PromptBuilder`
产出 `MultimodalPrompt`，其中每一段要么是文本，要么是某模态的嵌入。

### 4. 语言模型 `avlingua.llm`

- `MockLLM`：离线确定性后端，从模态嵌入里读出描述子（活跃度、能量、
  时序变化）并按任务模板组织成中文回复。输出**依赖输入内容**且可复现。
- `TorchCausalLLM`（可选）：把嵌入拼进 `inputs_embeds`，交给 HuggingFace
  因果 LM 生成，复用统一的解码配置。

### 5. 解码栈 `avlingua.generation`

与后端无关的采样逻辑：温度缩放、top-k / top-p 截断、重复惩罚、贪心/随机。

## 顶层编排 `avlingua.model.AVLinguaModel`

`AVLinguaModel` 把上述组件串起来，暴露三个层次的 API：

- 分步：`encode()` → `project()`；
- 端到端：`generate(sample, instruction, config)`；
- 便捷任务：`caption()` / `answer()`。

`AVLinguaModel.from_config(AVLinguaConfig)` 根据配置装配整条链路。

## 旁路组件

- `avlingua.alignment`：接入 LLM 之前用 InfoNCE 做跨模态对齐，并提供检索评测。
- `avlingua.sampling`：长视频抽帧策略。
- `avlingua.metrics`：BLEU / ROUGE-L / CIDEr / QA 指标。
- `avlingua.data`：合成数据与 JSONL 清单读取。
