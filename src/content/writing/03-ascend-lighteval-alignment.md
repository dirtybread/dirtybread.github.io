---
title: "把 lighteval 搬进昇腾 MindSpeed-LLM：为什么同一份权重能差出 3 分甚至 13 分？"
date: 2027-01-02
series: "昇腾训练与评测"
seriesNo: "01"
tags: ["昇腾NPU", "模型评测", "lighteval", "MindSpeed-LLM", "LPT调度"]
summary: "从 EleutherAI lm-evaluation-harness 与 Hugging Face lighteval 的经典 Log-Likelihood 评测范式出发，复盘把这套方法搬进昇腾 MindSpeed-LLM 免转权重评测（model-test）时踩中的四大水土不服——包括 v0.9.2 vs v0.13.1 格式暗改、strip_text 吞尾空格导致 3% 偏差、acc_norm 分母一刀切再丢 2.3 分、ROTARY_BASE 差十倍及 8 卡 LPT 动态队列将两份权重评测从 1,233s 压至 555s。"
---

训练 143M 参数的双语小模型时，我们很快遇到一个比调参更磨人的问题：**到底该信哪一个分数？**

一开始，同样一份 checkpoint 在 GPU 上用 Hugging Face `lighteval` 跑 ARC-Easy 是 53 分，在昇腾 NPU 上用早期自写脚本跑出来只有 40 分；好不容易对齐到 `lighteval 0.9.2` 的框架逻辑，同一份退火前夕的 `iter_0038146` 权重，GPU 测 HellaSwag `acc_norm` 是 **37.11%**，NPU 自己算出来却只有 **34.85%** 甚至 34% 出头；到了后期 8 月冲榜，同一份 `ckpt746k` 跑 ArithMark，NPU 报 **39.2%**、GPU 报 **37.9%**，复合指数直接偏出 3 分。

每次怀疑“是不是昇腾 NPU 算子精度有问题”，最后拆到源码行级对账才发现：**绝大多数几分到十几分的悬崖差，都不是硬件的问题，而是把开源评测标准搬进自家训练框架时悄悄丢掉的细节。**

这篇文章按完整排查顺序摊开讲清楚：**我们最初参考了哪套开源评测设计**、**把它搬进昇腾免转权重框架后带来了什么好处与四处水土不服**、**可直接复现的空格迁移与长度归一化对照代码 + 8 卡 LPT 调度甘特图**，以及**跨硬件对账必须守住的四条边界**。

---

## 一、当初为什么这样设计？——参考的开源评测范式

立项初期，MindSpeed-LLM 自带的默认评测脚本（如 `evaluate_qwen3_0point6b_ptd.sh`）主打的是**生成式评测**：把题干和 few-shot 示例拼好，让模型自回归吐文本再用正则提取答案。但实际用在 143M 预训练基座（Base Model）上很快走不通：

1. **Base 模型不会乖乖只吐一个字母**：未经指令微调的基座只学过续写网页，看到一道选择题，经常顺着题干继续往下出题或闲聊，生成式评测极易掉到个位数甚至 0%；
2. **每 5,000 步转一次权重 I/O 太重**：如果要直接跑社区工具，每次都得先把 Megatron 分片权重转成 HuggingFace 格式再传到评测环境，高频训练期间光转存和拷贝就足以拖慢整个迭代节奏。

因此，我们参考了业内最成熟的两套开源评测标准，准备把它们的计算逻辑**直接搬进昇腾 Megatron 评测入口（`model-test`）**，做到不转权重、原地直测：

- **EleutherAI `lm-evaluation-harness` & Hugging Face [`lighteval`](https://github.com/huggingface/lighteval)（`0-shot Log-Likelihood + acc_norm`）**：对选择题不靠自由生成，而是把题干 `context` 分别拼接每个候选选项（continuation），跑一次前向计算每个选项的条件对数似然 $\sum \log P(t_i \mid \text{context}, t_{<i})$，再按选项长度做归一化（`acc_norm`），选归一化后概率最高的那一项；
- **SmolLM / FineWeb 评测协议**：对 1B 以下小语言模型在常识与知识基准（HellaSwag、ARC、PIQA、OBQA、WinoGrande）上统一采用 **0-shot**，避免 few-shot 示例挤占小模型上下文窗口并诱发机械模仿偏置（仅保留 GSM8K 等需格式示范的多步数学任务用 few-shot）。

当初的算盘非常清晰：**复刻 `lighteval 0.9.2` 的题干模板、分词拼接与归一化公式，再加上多卡并行跑多个 checkpoint，就能在昇腾集群上原汁原味复现社区榜单分数。**

---

## 二、搬进昇腾 `model-test` 之后：什么真香，什么水土不服？

### 哪些设计直接落地成功了？（好处）

- **免转权重彻底跑通，早期 13 分假低分一次性纠偏**：把 `lighteval 0.9.2` 的 prompt 模板、空格迁移、whole-text 分词和 BOS 注入逐行对齐后，ARC-Easy 从早期脚本的 **40 分直接校正回与 GPU 一致的 53 分**，训练期间每 5,000 步即可直接出基准分；
- **白盒与多维基准一起接上了**：同一个 Megatron 原生加载入口上，陆续接入了 UltraX 10 项基准（ARC-C/E、CSQA、HellaSwag、MMLU、OBQA、PIQA、SIQA、WinoGrande、SciQ）、WikiText-2 `Byte-PPL`（删掉无意义的 `acc`）和 BLiMP 语法对。

### 哪些地方一搬进本地环境就水土不服？（四个真实踩坑）

| 复用的开源设计 / 假设 | 原本的预期 | 在本地环境里踩到的真实翻车 | 定位到的根因与修正 |
| --- | --- | --- | --- |
| **照着本地最新 `lighteval v0.13.1` 改任务格式** | 对齐最新官方版本，分数应该能从 34.94% 回到 37% | 切完新格式重跑 HellaSwag，**分数不增反降，直接跌回约 25% 随机猜测** | `v0.13.1` 默认切成了 `[" A", " B", " C", " D"]` 单字母 MCF 格式，143M Base 几乎全选先验高频字母 A；退回 `v0.9.2` 完整续写（continuation）格式 |
| **复用常规文本清理写 `_hellaswag_preprocess`** | 把文本前后空白和连续点号清理干净更规范 | 同为 continuation 格式，NPU 跑 `iter_0038146` 比 GPU `lighteval 0.9.2` **矮了近 3 个点** | `lighteval 0.9.2` 默认 `strip_text=False`，保留了题干尾空格并迁移为选项前导空格（`▁ending` vs `ending` token 完全不同！） |
| **写一个统一的 `_compute_acc_norm` 供所有任务调用** | 既然都叫 `acc_norm`，所有选择题按同一公式除长度即可 | 修完尾空格后，NPU（`34.85%`）仍比 GPU（`37.11%`）**少 2.3 个百分点** | `lighteval 0.9.2` 里 HellaSwag 用 `ignore_first_space=False`，而 ARC/PIQA/OBQA 用 `ignore_first_space=True` |
| **默认加载配置 + 按“1 卡 = 1 ckpt”串行派发 8 卡** | 评测参数抄官方默认值、8 卡轮询分配即可 | `ckpt746k` ArithMark 报 `39.2%` vs GPU `37.9%`；只测 2 个 ckpt 时 **6 张卡全程空转**，单卡耗时 1,233s | 评测脚本误设 `ROTARY_BASE=1,000,000`（训练实际是 `100,000`）；调度拆成 `(ckpt, benchmark)` + LPT 队列，2 ckpt 耗时 **1,233s → 555s** |

下面把最容易坑人、最隐蔽的三个技术根因逐一拆开，给出可运行复现的代码和实测数据。

---

## 三、四个真凶拆解与可复现代码实操

### 真凶 1 & 2：为什么少了 1 个空格、差了 1 个分母，HellaSwag 就掉了近 3 分？

在复刻 `lighteval 0.9.2` 的 `hellaswag_harness` 时，我们先后踩了两次和“空格”有关的坑。把整条链路画出来，你一眼就能看出为什么这两个 bug 极难靠肉眼发现：

1. **第一层（预处理 `strip_text` 吞掉尾空格）**：
   HellaSwag 原始样本会把题干拼成 `"activity: ctx_a ctx_b "`（注意末尾保留了一个空格），而选项 `ending` 本身不带前导空格。
   - **`lighteval v0.9.2` 默认参数**：`hellaswag_preprocess(text)` 的默认参数是 `truncate_dots=False, strip_text=False`。进入 `space migration` 步骤时，系统检测到 `context` 末尾有 1 个空格，于是把它移到每个 `choice` 前面，变成 `" ending"`。送进 SentencePiece 分词器后，带前导空格的词会被编成词首 token **`▁ending`**。
   - **自研初版 `_hellaswag_preprocess`**：顺手写成了 `truncate_dots=True, strip_text=True`，把题干尾空格洗掉了！结果 `space migration` 搬了个寂寞（`n_sp=0`），选项成了无空格的 `"ending"`。在 SentencePiece 词表里，**`"▁ending"` 和 `"ending"` 往往是两个完全不同的 token ID**，模型对拼错了边界的序列算出来的条件概率自然全盘偏移。

2. **第二层（`ignore_first_space=False` vs `True` 的分母错位）**：
   把 `strip_text` 改回 `False` 之后再跑 `0724-en-wiki-34k`，第 38,000 步的 `acc_norm` 依然只有 **34.85%**，离 GPU `lighteval 0.9.2` 的 **37.11%** 还是差了 2.3 个点！
   逐行对比 `lighteval v0.9.2` 的 metric 定义才发现，虽然都叫 `acc_norm`，底层却分成了两个函数：

| 基准任务 | `lighteval v0.9.2` 实际指标 | `ignore_first_space` 参数 | 分母定义 |
| --- | --- | :---: | --- |
| **HellaSwag** | `loglikelihood_acc_norm` | **`False`** | `len(choice_text)`（包含前导空格） |
| **ARC-Easy / ARC-Challenge** | `acc_norm_nospace` | `True` | `len(choice_text) - 1`（去掉前导空格） |
| **PIQA / OpenBookQA** | `acc_norm_nospace` | `True` | `len(choice_text) - 1`（去掉前导空格） |

   为什么只差 `1` 个字符长度，就能让两三百道题预测翻转？因为 HellaSwag 的 4 个续写选项长度差距很大：**对长度为 10 个字符的短选项，`len - 1` 让分母缩小成原来的 `9/10`（归一化后等价于把负对数概率放大 `1.111×`）；而对长度为 50 个字符的长选项，只放大 `1.020×`！** 两边缩放倍率不同，直接改变了长短选项的相对排序。

把 `loglikelihood_eval.py` 改成按任务分派后，我们在相同权重 **`iter_0038146`** 上单独复测 HellaSwag，结果立刻和 GPU 严丝合缝对齐：
- 修复前（`iter 38000`）：`acc_norm = 34.85%`
- 修复后（`iter 38146`）：`acc = 31.56%`，**`acc_norm = 37.13%`**（对比 GPU `lighteval 0.9.2` 实测 `acc = 31.55%`，`acc_norm = 37.11%`）。

#### 可直接运行的 Python 复现演示：空格迁移与 `ignore_first_space` 如何翻题

下面这段独立 Python 脚本不依赖任何 NPU/GPU 或权重，直接演示：
1. `strip_text=True` 与 `False` 如何改变 `space migration` 的边界；
2. 完全相同的条件对数似然下，`ignore_first_space=True`（`acc_norm_nospace`）和 `False`（`acc_norm`）是如何因为长短选项缩放倍率不同而翻转最终选项的；
3. 实际生产代码 `loglikelihood_eval.py` 的统一分派写法。

```python
from typing import List, Tuple

def hellaswag_preprocess_and_migrate(
    context: str,
    choices: List[str],
    strip_text: bool = False,
) -> Tuple[str, List[str]]:
    """复刻 lighteval v0.9.2 的空格迁移逻辑：strip_text=True 会破坏词首空格。"""
    if strip_text:
        context = context.strip()
        choices = [c.strip() for c in choices]

    # 统计 context 末尾连续空格，并迁移到每个 choice 头部
    stripped_ctx = context.rstrip(" ")
    n_trailing_spaces = len(context) - len(stripped_ctx)
    if n_trailing_spaces > 0:
        prefix = " " * n_trailing_spaces
        migrated = [prefix + c if not c.startswith(" ") else c for c in choices]
        return stripped_ctx, migrated
    return context, choices

def compute_acc_norm(
    choice_logprobs: List[float],
    choices: List[str],
    ignore_first_space: bool = True,
) -> List[float]:
    """对应 model-test loglikelihood_eval.py 中的字符长度归一化逻辑。"""
    normalized = []
    for lp, choice_text in zip(choice_logprobs, choices):
        if ignore_first_space and choice_text.startswith(" "):
            char_len = max(len(choice_text) - 1, 1)
        else:
            char_len = max(len(choice_text), 1)
        normalized.append(lp / char_len)
    return normalized

def eval_subject_acc_norm(
    subject_name: str,
    choice_logprobs: List[float],
    choices: List[str],
) -> List[float]:
    """生产修复写法：HellaSwag 用 False，ARC/PIQA/OBQA 用 True。"""
    ifs = "hellaswag" not in subject_name.lower()
    return compute_acc_norm(choice_logprobs, choices, ignore_first_space=ifs)

if __name__ == "__main__":
    raw_ctx = "Baking: She opens the oven door "
    raw_choices = ["and puts it.", "and carefully slides the baking tray onto the middle rack."]

    bad_ctx, bad_ch = hellaswag_preprocess_and_migrate(raw_ctx, raw_choices, strip_text=True)
    ok_ctx, ok_ch = hellaswag_preprocess_and_migrate(raw_ctx, raw_choices, strip_text=False)
    print("strip_text=True :", repr(bad_ctx), "->", [repr(x) for x in bad_ch])
    print("strip_text=False:", repr(ok_ctx), "->", [repr(x) for x in ok_ch])

    # 同一组 logprob：-10.5 (含空格 13 字符) 与 -48.0 (含空格 59 字符)
    lps = [-10.5, -48.0]
    norm_false = eval_subject_acc_norm("hellaswag", lps, ok_ch)   # HellaSwag: len=13 vs 59 -> 选 0
    norm_true = eval_subject_acc_norm("arc_easy", lps, ok_ch)     # nospace: len=12 vs 58 -> 翻转为选 1
    print("HellaSwag (ignore_first_space=False):", [round(v, 4) for v in norm_false], "-> pick:", norm_false.index(max(norm_false)))
    print("Nospace   (ignore_first_space=True) :", [round(v, 4) for v in norm_true],  "-> pick:", norm_true.index(max(norm_true)))
```

---

### 真凶 3：`ROTARY_BASE` 十倍偏差与跨硬件 BF16 精度差

到了 8 月冲刺 `Haidass1.5-143M`（`ckpt746k`）时，我们在 NPU 与 GPU 上对照同一批测试集，又抓到一个隐蔽的参数漂移：
- **表面现象**：NPU `model-test` 跑出 ArithMark **39.2%**，GPU 脚本测出 **37.9%**，连带复合指数 IntIndex 差出 3 分。
- **逐项对账结果**：
  1. 先查出 GPU 辅助脚本有 pairwise 分词缺失 BOS 与空格偏移问题（类似问题在 ARC-Easy 上可造成最高 13% 偏差）；
  2. 再核对训练脚本与 HuggingFace `config.json`，发现模型实际训练用的 RoPE 基频是 **`rotary_base = 100,000`**，而 `model-test/config.py` 沿用了 Qwen3 官方默认值 **`1,000,000`（整整差了 10 倍）**！
- **修正后精确归因**：把 `ROTARY_BASE` 改回 `100,000` 重跑后，NPU 实测 **`37.3%`** vs GPU **`37.9%`**——原本 1.3 个百分点的差值被干净拆成了两部分：**0.7% 来自 `ROTARY_BASE` 配置错误 + 0.6% 来自 NPU 与 GPU 之间 BF16 融合算子/并行累加顺序的正常浮点差异**。

顺带一提，在 ArithMark 这类**数字逐位切分**的基准上（我们的 `v3_64k` 词表下有 54.6% 的题目第一名和第二名选项 logprob 差距 `< 0.5`），哪怕只是更改 `eval_batch_size` 改变批内 padding 长度与矩阵分块，BF16 尾数误差也足以造成 **±1 个百分点**的翻题波动。因此对比不同 checkpoint 时，必须锁死相同的 `eval_batch_size`（例如统一 `BS=16`）。

---

### 真凶 4：8 张卡跑评测，为什么最后都在等一套语法题？

功能全部对齐之后，另一个工程瓶颈立刻冒了出来：**慢，而且卡在空转。**

旧版调度脚本的做法极其朴素：按 checkpoint 数量用 round-robin 分给 8 张 NPU，**1 张卡领 1 个 checkpoint，顺序跑完所有 6 个 benchmark**。实测单卡不和训练争抢（`batch=32`）下，各任务的耗时分布严重倾斜：

| Benchmark | 单卡耗时 | 占单 ckpt 总耗时比例 |
| --- | ---: | ---: |
| **BLiMP**（67K items） | **536 秒** | **43.5%** |
| **WikiText-2**（316K tokens） | **466 秒** | **37.8%** |
| **HellaSwag** | 154 秒 | 12.5% |
| **ARC-Easy** | 47 秒 | 3.8% |
| **PIQA** | 19 秒 | 1.5% |
| **ArithMark** | 11 秒 | 0.9% |
| **单 ckpt 串行合计** | **1,233 秒（~20.5 分钟）** | **100.0%** |

`BLiMP + WikiText-2` 两个大任务就吃掉了 **81.3%** 的时间。如果一次只评测 2 个 checkpoint，旧版调度让 NPU 0 和 NPU 1 各自苦跑 1,233 秒，**剩下的 6 张卡全程 0% 负载围观**；而每一个 benchmark 在底层本来就是一次独立的单卡 `torchrun` 调用，每次都会自己加载模型，拆分并不会增加模型加载次数。

于是我们把任务池拆细成 `(ckpt, benchmark)` 二元组，8 张 NPU 共享一个线程安全的 `queue.Queue`，并按经典的 **LPT（Longest Processing Time，最长耗时优先）** 排序出队——最重的 `BLiMP (536s)` 和 `WikiText-2 (466s)` 最先占住不同 NPU，短任务 `HellaSwag / ARC / PIQA / ArithMark` 自动填进剩余空闲卡的缝隙：

<figure class="chart-figure" aria-label="2 个 checkpoint 在 8 张 NPU 上采用旧版按 ckpt 分配与新版 LPT 队列的耗时甘特图对比">
  <div class="chart-title">2 个 ckpt × 6 项评测在 8 张 NPU 上的并行甘特图：1,233s → 555s（2.22× 提速）</div>
  <svg viewBox="0 0 740 310" role="img" style="width:100%;height:auto;display:block;">
    <defs>
      <style>
        .t-sec { fill: var(--text-heading); font: 600 13px var(--font-sans); }
        .t-npu { fill: var(--text-muted); font: 11px var(--font-mono); }
        .t-bar { fill: #ffffff; font: 600 10px var(--font-mono); }
        .b-blimp { fill: #c44b2b; rx: 2; }
        .b-wt2 { fill: #d98a1c; rx: 2; }
        .b-hs { fill: #106353; rx: 2; }
        .b-small { fill: #3b7a9e; rx: 2; }
        .b-idle { fill: var(--bg-elevated); stroke: var(--border-strong); stroke-dasharray: 3 3; rx: 2; }
        .div-line { stroke: var(--border-strong); stroke-width: 1; }
      </style>
    </defs>

    <!-- Top: Old per-ckpt serial -->
    <text class="t-sec" x="16" y="22">旧方案：1 卡 = 1 ckpt 串行（总耗时 1,233s，NPU 2–7 全程闲置）</text>
    <text class="t-npu" x="16" y="47">NPU 0 (ckpt1)</text>
    <rect class="b-blimp" x="120" y="34" width="235" height="16"/>
    <text class="t-bar" x="237" y="46" text-anchor="middle">BLiMP 536s</text>
    <rect class="b-wt2" x="357" y="34" width="204" height="16"/>
    <text class="t-bar" x="459" y="46" text-anchor="middle">WT2 466s</text>
    <rect class="b-hs" x="563" y="34" width="67" height="16"/>
    <text class="t-bar" x="596" y="46" text-anchor="middle">HS</text>
    <rect class="b-small" x="632" y="34" width="34" height="16"/>
    <text class="t-npu" x="674" y="46">1,233s</text>

    <text class="t-npu" x="16" y="70">NPU 1 (ckpt2)</text>
    <rect class="b-blimp" x="120" y="57" width="235" height="16"/>
    <text class="t-bar" x="237" y="69" text-anchor="middle">BLiMP 536s</text>
    <rect class="b-wt2" x="357" y="57" width="204" height="16"/>
    <text class="t-bar" x="459" y="69" text-anchor="middle">WT2 466s</text>
    <rect class="b-hs" x="563" y="57" width="67" height="16"/>
    <rect class="b-small" x="632" y="57" width="34" height="16"/>
    <text class="t-npu" x="674" y="69">1,233s</text>

    <text class="t-npu" x="16" y="93">NPU 2–7</text>
    <rect class="b-idle" x="120" y="80" width="546" height="16"/>
    <text class="t-npu" x="393" y="92" text-anchor="middle">6 张卡 100% 空转等待 20.5 分钟</text>

    <line class="div-line" x1="16" y1="112" x2="720" y2="112"/>

    <!-- Bottom: New LPT queue -->
    <text class="t-sec" x="16" y="135">新方案：(ckpt, benchmark) 队列 + LPT 最长耗时优先（实测总耗时 555s）</text>

    <text class="t-npu" x="16" y="159">NPU 0</text>
    <rect class="b-blimp" x="120" y="146" width="235" height="16"/>
    <text class="t-bar" x="237" y="158" text-anchor="middle">ckpt1 · BLiMP (536s)</text>

    <text class="t-npu" x="16" y="180">NPU 1</text>
    <rect class="b-blimp" x="120" y="167" width="235" height="16"/>
    <text class="t-bar" x="237" y="179" text-anchor="middle">ckpt2 · BLiMP (536s)</text>

    <text class="t-npu" x="16" y="201">NPU 2</text>
    <rect class="b-wt2" x="120" y="188" width="204" height="16"/>
    <text class="t-bar" x="222" y="200" text-anchor="middle">ckpt1 · WikiText2 (466s)</text>

    <text class="t-npu" x="16" y="222">NPU 3</text>
    <rect class="b-wt2" x="120" y="209" width="204" height="16"/>
    <text class="t-bar" x="222" y="221" text-anchor="middle">ckpt2 · WikiText2 (466s)</text>

    <text class="t-npu" x="16" y="243">NPU 4</text>
    <rect class="b-hs" x="120" y="230" width="67" height="16"/>
    <text class="t-bar" x="153" y="242" text-anchor="middle">HS1</text>
    <rect class="b-small" x="189" y="230" width="21" height="16"/>
    <rect class="b-small" x="212" y="230" width="8" height="16"/>
    <text class="t-npu" x="228" y="242">~220s</text>

    <text class="t-npu" x="16" y="264">NPU 5</text>
    <rect class="b-hs" x="120" y="251" width="67" height="16"/>
    <text class="t-bar" x="153" y="263" text-anchor="middle">HS2</text>
    <rect class="b-small" x="189" y="251" width="21" height="16"/>
    <rect class="b-small" x="212" y="251" width="6" height="16"/>
    <text class="t-npu" x="226" y="263">~212s</text>

    <text class="t-npu" x="16" y="285">NPU 6–7</text>
    <text class="t-npu" x="120" y="285">接力吃掉剩余小任务（PIQA / ArithMark 等），整体收尾压到 555s</text>
  </svg>
  <figcaption>LPT 队列消除单卡串行尾延迟后，两份权重评测端到端从 1,233 秒降到 555 秒（2.22×）；若再叠加调大 eval_batch_size 与子采样，整体评测速度提升 6–7×。</figcaption>
</figure>

#### 可直接复用的 LPT 调度器核心代码

下面这段极简 Python 代码即可验证 8 卡 LPT 队列的派发逻辑（按默认耗时权重表降序入队，并支持先对每个任务创建独立 `/tmp/eval_<ckpt>_<task>` 软链接目录避免写冲突）：

```python
import heapq
import queue
from typing import Dict, List, Tuple

# 默认单卡耗时先验（秒），仅用于 LPT 排序优先级
DEFAULT_TASK_WEIGHT_SEC: Dict[str, int] = {
    "blimp": 536,
    "wikitext2": 466,
    "hellaswag": 154,
    "arc_easy": 47,
    "arc_challenge": 47,
    "piqa": 19,
    "arithmark": 11,
}

def build_lpt_queue(
    checkpoints: List[str],
    benchmarks: List[str],
    weights: Dict[str, int] = DEFAULT_TASK_WEIGHT_SEC,
) -> "queue.Queue[Tuple[str, str, int]]":
    """生成 (ckpt, benchmark, est_sec) 细粒度 LPT 队列，最慢任务先发。"""
    tasks = [
        (ckpt, bm, weights.get(bm, 60))
        for ckpt in checkpoints
        for bm in benchmarks
    ]
    tasks.sort(key=lambda item: item[2], reverse=True)
    q: "queue.Queue[Tuple[str, str, int]]" = queue.Queue()
    for t in tasks:
        q.put(t)
    return q

def simulate_makespan(q: "queue.Queue[Tuple[str, str, int]]", num_npus: int = 8) -> int:
    """模拟多卡动态抢占队列的最大完成时间（Makespan）。"""
    heap = [(0, rank) for rank in range(num_npus)]
    heapq.heapify(heap)
    while not q.empty():
        ckpt, bm, cost = q.get_nowait()
        t_cur, rank = heapq.heappop(heap)
        heapq.heappush(heap, (t_cur + cost, rank))
    return max(t for t, _ in heap)

if __name__ == "__main__":
    ckpts = ["iter_0685000", "iter_0690000"]
    bms = ["blimp", "wikitext2", "hellaswag", "arc_easy", "piqa", "arithmark"]
    q = build_lpt_queue(ckpts, bms)
    print("2-ckpt serial single-NPU sum:", 2 * sum(DEFAULT_TASK_WEIGHT_SEC[b] for b in bms), "s")
    print("2-ckpt 8-NPU LPT ideal makespan:", simulate_makespan(q, num_npus=8), "s")
```

---

## 四、写在最后：跨环境评测对账的四条严谨边界

1. **`ignore_first_space=False` 不可全局盲改**：HellaSwag 在 `lighteval v0.9.2` 下用的是带前导空格的 `loglikelihood_acc_norm`，而 ARC、PIQA、OpenBookQA 用的是 `acc_norm_nospace`（`True`）。切勿为了追 HellaSwag 而把所有任务一并改成 `False`，也不能把 `v0.13.1` 的 MCF 字母得分和 `v0.9.2` 的 continuation 得分混在同一张折线图里。
2. **必须区分“硬件浮点波动”与“模型能力提升”**：同一份权重在昇腾 NPU 与 GPU 上的 BF16 差异实测约 **0.5%–0.6%**；而像 ArithMark 这样过半题目胜负差 `< 0.5` 的基准，连改 `eval_batch_size` 都会带来 `±1 pp` 抖动。只要你汇报的是 `0.3–0.5` 个百分点的消融结论，就必须锁定同一硬件、同一框架、同一 `eval_batch_size`。
3. **LPT 的 `555s` 前提是“任务独立起停 + 无训练卡争抢”**：拆成 `(ckpt, benchmark)` 没增加加载损耗，是因为每次评测本来就是独立的单卡启动命令；另外当 8 张卡上同时跑着训练任务时，争抢曾把 BLiMP 单项从 536s 拖慢到 1,106s（2.1×），报速度提升时必须标注是否独占 NPU。
4. **对齐口径只是“让尺子准确”，不代替反泄露检查**：即便 NPU 和 GPU 分数小数点后两位完全对齐，如果训练集里混进了与测试集重叠的样本，两边的尺子只会一起给出“对齐后的假高分”。口径对齐之后，仍需要用测试集 Exact + Substring 扫描做一遍彻底的数据反泄露验零。
