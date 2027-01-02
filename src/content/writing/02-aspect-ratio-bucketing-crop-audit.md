---
title: "复用 NovelAI / PixArt-α 比例分桶做文生图数据筛选：为什么“最多裁掉 6%”在训练时变成了 10.36%？"
date: 2027-01-01
series: "多模态工程排障"
seriesNo: "01"
tags: ["文生图", "比例分桶", "数据预处理", "GPIC", "MindSpeed-MM"]
summary: "从 NovelAI、SDXL 与 PixArt-α 的经典 Aspect-Ratio Bucketing 分桶思路出发，复盘把 10 个比例桶与“裁剪面积损失 ≤6%”筛选规则落到近亿级 GPIC 文生图在线管线时遇到的水土不服——拆解线性 vs 对数选桶差、32 像素步长取整如何把 500×796 样张从 5.78% 变成 10.36% 裁剪，并给出可直接复用的像素对齐筛选代码与三帧示意图。"
---

训练文生图模型时，几乎所有人都会跳过早期暴力 `CenterCrop(1:1)` 的坑，转而采用 **Aspect-Ratio Bucketing（比例分桶）**。

最初把近亿级图文数据（GPIC-Full，原始建档 9,997 万条）接入 MindSpeed-MM 在线训练管线时，我也直接沿用了业界这套标准做法：上游按 10 个比例桶筛选出“原图宽高 `≥ 256` 且理想中心裁剪面积损失 `≤ 6%`”的 **93,262,755 条**干净子集，下游在线训练索引再按分桶把图片送进 VAE 和单流/多流主干。

按直觉，既然上游已经卡死了 `≤ 6%` 的裁剪上限，训练时按同样的桶名缩放和中心裁剪，实际裁掉的画面面积应该也差不多。但真正抽了 10,000 条记录在 CPU 预处理管线上实跑一轮后，结果直接打脸：**有 510 条样本实际裁掉了 6% 以上，18 条超过 10%，极端样本达到 10.36%。**

这篇文章按完整的工程排查顺序写清楚：**最初参考了哪些经典分桶思路**、**把它们复用进近亿级在线文生图管线时什么好用、什么水土不服**、**一张 `500×796` 的图是如何一步步变成 10.36% 裁剪的**，以及最后落地的**统一几何模块、像素对齐重筛代码与严格边界**。

---

## 一、当初为什么这样设计？——参考的三条经典分桶思路

在写任何分桶和筛选代码之前，我们主要参考了开源社区在扩散模型（Diffusion / Flow Matching）里已经被反复验证过的三条工程脉络：

1. **NovelAI（Aspect Ratio Bucketing）**：最早把“按长宽比离散分桶”在文生图大规模训练里跑通。核心直觉很朴素——强行把横图或竖图裁成 `1:1` 正方形，经常把人物头顶、脚部或边缘主体裁掉，模型久而久之就会学会“生成缺胳膊少腿的构图”。把相近比例的图片放进同一个桶里组批，既能保留多比例构图，又不用为单张图垫大量无意义的 padding。
2. **[SDXL（Podell et al., 2023）](https://arxiv.org/abs/2307.01952)**：进一步把分辨率分桶和图像编码器步长结合起来，要求桶的宽高能被下采样步长整除，并在条件注入里配合裁剪坐标，提醒大家“缩放与裁剪的几何信息会直接影响生成构图完整性”。
3. **PixArt-α 与 Lance 多模态训练链路**：把多比例分桶推进到“训练前预处理门禁 + 在线数据读取”。上游先按目标比例桶算一次中心裁剪面积损失（比如卡在 `≤ 6%`），把极端细长或构图会严重受损的图提前剔除；下游训练侧则基于同一组比例名称，按目标面积（如 `256p` 即总像素约 $256^2$）做缩放和中心裁剪。

顺着这三套成熟经验，我最初的接入思路非常干净：

- **上游筛选不动原图**：只输出一份经过“原始宽高 `≥ 256` + 理想比例桶中心裁剪 `≤ 6%`”校验的 Parquet 发布清单（共 **93,262,755** 条保留、**6,712,868** 条排除）；
- **下游在线管线零拷贝接管**：不复制原图，也不离线预编码 `.pt` 特征，而是写一个数据源适配器，把 Parquet 清单导入 Lance 的 SQLite 在线索引，训练时再由 `DataLoader` 读取原图、缩放裁剪并在线送入 VAE。

为什么一定要走在线索引，而不是把特征先算好？此前在多模态离线 `.pt` 方案里，把 BF16 ViT 与 VAE embedding 存盘，**1.08B tokens 就吃掉了 2 TB 硬盘**（BLIP 膨胀 14.2 倍、JourneyDB 膨胀 3.2 倍），按 20B tokens 算需要 **40 TB**，存储根本扛不住。用在线索引只存原图引用与元数据时，1 亿条级的元数据开销可控得多。

---

## 二、复用经典方案落到我们场景：什么真香，什么水土不服？

把“上游比例分桶筛选 + 下游在线分桶预处理”拼在一起跑通 10,000 条样本检查后，这套组合拳立刻显现出了鲜明的两面性。

### 哪些设计直接复用成功了？（好处）

- **10 桶覆盖了绝大多数真实长宽比**：在常见的 6 桶（`21:9, 16:9, 4:3, 1:1, 3:4, 9:16`）基础上补齐 `3:2, 2:3, 3:1, 1:3` 之后，上游 9,326 万条记录精准落入 9 个非空桶中，仅 `3:2`（4,346 万）和 `2:3`（964 万）两档就占了半壁江山：

| 比例桶（宽∶高） | 上游筛选保留记录数 | 占比 |
| --- | ---: | ---: |
| `3:2` | 43,467,321 | 46.61% |
| `4:3` | 22,819,811 | 24.47% |
| `2:3` | 9,646,793 | 10.34% |
| `3:4` | 8,468,779 | 9.08% |
| `16:9` | 4,519,825 | 4.85% |
| `1:1` | 3,130,660 | 3.36% |
| `9:16` | 996,235 | 1.07% |
| `21:9` | 208,290 | 0.22% |
| `1:3` | 5,041 | < 0.01% |
| `3:1` | 0 | 0.00% |
| **合计** | **93,262,755** | **100.00%** |

- **只导入成员清单就能无缝接上分布式采样**：通过 `ReleaseReader` 流式读取 Parquet 并写入 `records` 表和来源审计表，不需要把图预先裁成小文件，也完全复用了下游按 token 预算的 Feistel 确定性组批与断点续训游标。

### 哪些经典假设一落到真实管线就水土不服？（坏处）

| 复用的经典做法 | 原本的预期 | 落到我们场景里的实际翻车 | 最终修正方向 |
| --- | --- | --- | --- |
| **两边都配了同一份 10 桶名称** | 上游分进 `3:2`，下游自然也进 `3:2` | 上游用对数比值距离、下游用线性差值距离；`566×400` 图上游进 `3:2`，训练端进 `4:3` | 抽出共享几何模块，全链路只调同一个选桶函数 |
| **按“理想比例”卡 `≤ 6%` 裁剪损失** | 上游说 `≤ 6%`，实际训练裁剪也差不多 | 训练目标尺寸按 **32 像素步长**取整；`500×796` 从 `5.78%` 跳到 **`10.36%`** | 直接按真实 `256p + stride=32` 目标框和缩放取整重算裁剪 |
| **用“短边 `≥ 256`”兼顾“纯 T2I 索引”** | 既能防模糊又能复用通用建库脚本 | `480×224` 被短边门槛误杀，其实够覆盖宽图 `256p`；建库脚本默认 `--i2t-every 4` 悄悄掺入理解样本 | 用 `width >= target_w and height >= target_h` 替代一刀切短边；显式 `--i2t-every 0` |

下面把最隐蔽的两处几何错位摊开算清楚。

#### 错位 1：选桶距离公式不同，`566×400` 在两边进了不同的桶

很多人写分桶时容易忽略距离定义。对于一张 `566×400`（原始长宽比 `1.415`）的图片：
- **上游筛选（对数比值距离）**：比较 $\lvert \ln(\text{src\_ar} / \text{bucket\_ar}) \rvert$。到 `3:2 (1.5)` 的距离是 `0.0583`，到 `4:3 (1.333)` 的距离是 `0.0594`，所以它被分进了 **`3:2`**。
- **训练侧旧实现（线性差值距离）**：比较 $\lvert \text{src\_ar} - \text{bucket\_ar} \rvert$。到 `4:3` 的差是 `0.0817`，到 `3:2` 的差是 `0.0850`，于是训练时它被放进了 **`4:3`**。

因为旧版训练索引表里没有把上游的 `bucket` 传给运行时解码器，编码器在训练阶段按原图宽高重算了一遍，导致同一批数据两边的分桶归属对不上。

#### 错位 2：理想比例不是真实像素——步长 32 取整本身就能吃掉 6.67%

更致命的是 **“理想比例”和“步长取整像素框”之间的差距**。

在多模态/文生图管线里，当我们说 `256p`（或 `192p`），指的不是短边固定等于 256，而是**目标像素面积约等于 $256^2 = 65536$**，并且目标宽和高都必须能被 `VAE 下采样倍数 × DiT patch 大小` 整除。在 Lance 这套配置里，这个联合步长 `stride = 32`（16 倍 VAE 下采样 × patch 2）。

你可以直接心算一个极端清晰的反例：拿一张比例**完美等于 `3:2`** 的图片（例如 `1500×1000`，理想裁剪损失严格为 `0%`），送进 `192p, stride=32` 管线：
1. 找最接近 $\sqrt{192^2 \times 1.5} \approx 235.15$ 且是 32 倍数的宽，得到 `224`；
2. 对应高约为 $224 / 1.5 \approx 149.33$，取最近的 32 倍数得到 `160`；
3. 最终目标框是 **`224×160`**（长宽比变成 `1.40`，不再是 `1.50`）。

把一张完美 `3:2` 的图缩放到覆盖 `224×160`，缩放后是 `240×160`，再中心裁剪掉两边多余的 16 像素，仅**步长取整这一步就产生了 `1 - 224 / 240 = 6.67%` 的裁剪损失**——它自己就已经超过了 6% 的筛选线！

---

## 三、真实翻车追踪：一张 `500×796` 原图怎样从 5.78% 跳到 10.36%？

回到前面说的那批 `256p` 验证数据，我们从 10,000 条样本中把超出最严重的边界样本拎了出来，其中代表性的极值就是一张 **`500×796`** 的竖图。它的两段几何命运画出来一目了然：

<figure class="chart-figure" aria-label="500x796 图片在理想 2:3 桶与 Lance 256p 步长 32 实际裁剪下的三帧对比">
  <div class="chart-title">同一张 500×796 原图：上游判定 5.78%（通过） vs 训练实际裁掉 10.36%（越界）</div>
  <svg viewBox="0 0 740 280" role="img" style="width:100%;height:auto;display:block;">
    <defs>
      <style>
        .box-orig { fill: var(--bg-elevated); stroke: var(--border-strong); stroke-width: 1.5; }
        .box-keep { fill: rgba(16, 99, 83, 0.16); stroke: #106353; stroke-width: 2; }
        .box-warn { fill: rgba(196, 75, 43, 0.18); stroke: #c44b2b; stroke-width: 2; }
        .box-crop { fill: rgba(196, 75, 43, 0.25); stroke: #c44b2b; stroke-dasharray: 4 3; stroke-width: 1.2; }
        .t-head { fill: var(--text-heading); font: 600 13px var(--font-sans); }
        .t-sub { fill: var(--text-muted); font: 11.5px var(--font-mono); }
        .t-bad { fill: #c44b2b; font: 600 12px var(--font-mono); }
        .t-ok { fill: #106353; font: 600 12px var(--font-mono); }
        .arrow { stroke: var(--text-muted); stroke-width: 1.5; fill: none; }
      </style>
    </defs>

    <!-- Frame 1: Original 500x796 -->
    <text class="t-head" x="115" y="24" text-anchor="middle">1. 原始输入图像</text>
    <rect class="box-orig" x="65" y="42" width="100" height="159" rx="2"/>
    <text class="t-sub" x="115" y="120" text-anchor="middle">500 × 796</text>
    <text class="t-sub" x="115" y="138" text-anchor="middle">ratio = 0.628</text>
    <text class="t-sub" x="115" y="226" text-anchor="middle">满足宽高均 ≥ 256</text>
    <text class="t-sub" x="115" y="245" text-anchor="middle">上游匹配最近桶：2:3</text>

    <!-- Arrow 1 -> 2 -->
    <line class="arrow" x1="185" y1="120" x2="230" y2="120"/>
    <polygon points="230,116 238,120 230,124" fill="var(--text-muted)"/>

    <!-- Frame 2: Ideal 2:3 crop (500x750) -->
    <text class="t-head" x="355" y="24" text-anchor="middle">2. 上游理想 2:3 筛选</text>
    <rect class="box-crop" x="305" y="42" width="100" height="159" rx="2"/>
    <rect class="box-keep" x="305" y="46.5" width="100" height="150" rx="1"/>
    <text class="t-sub" x="355" y="116" text-anchor="middle">保留 500 × 750</text>
    <text class="t-sub" x="355" y="134" text-anchor="middle">上下共裁 46 px</text>
    <text class="t-ok" x="355" y="226" text-anchor="middle">裁剪损失 = 1 - 750/796</text>
    <text class="t-ok" x="355" y="245" text-anchor="middle">= 5.78%（≤ 6% 放行）</text>

    <!-- Arrow 2 -> 3 -->
    <line class="arrow" x1="425" y1="120" x2="470" y2="120"/>
    <polygon points="470,116 478,120 470,124" fill="var(--text-muted)"/>

    <!-- Frame 3: Actual 256p stride-32 (224x357 -> 224x320) -->
    <text class="t-head" x="595" y="24" text-anchor="middle">3. 训练 256p 步长 32 实际裁剪</text>
    <rect class="box-crop" x="545" y="42" width="100" height="159" rx="2"/>
    <rect class="box-warn" x="545" y="50.5" width="100" height="142.5" rx="1"/>
    <text class="t-sub" x="595" y="108" text-anchor="middle">缩至 224 × 357</text>
    <text class="t-sub" x="595" y="126" text-anchor="middle">裁至 224 × 320</text>
    <text class="t-sub" x="595" y="144" text-anchor="middle">(bucket 实框 0.70)</text>
    <text class="t-bad" x="595" y="226" text-anchor="middle">实际裁剪 = 1 - 320/357</text>
    <text class="t-bad" x="595" y="245" text-anchor="middle">= 10.36%（严重越界）</text>
  </svg>
  <figcaption>三帧算术对照：理想 2:3 比例（0.667）与步长 32 取整后的 224×320 目标框（比例 0.700）之间多出了一截比例漂移，把原本压在 6% 线内的样本直接推过 10%。</figcaption>
</figure>

把这笔账逐行算开：
1. **理想筛选阶段**：按 `2:3` 算，宽度 500 对应的理想高度是 $500 \times 1.5 = 750$，面积保留率 $750 / 796 \approx 94.22\%$，裁掉 **`5.78%`**，贴着 6% 红线顺利入库。
2. **实际训练预处理阶段**：`256p` 下目标像素约为 $256^2 = 65,536$，步长 32 取整后，`2:3` 桶的实际目标尺寸落在了 **`224×320`**（像素面积 $71,680$，真实长宽比已经从 $0.667$ 漂移到了 **$0.700$**）。
3. **缩放与取整**：预处理做保比例缩放覆盖目标框，缩放倍率 $\max(224/500, 320/796) = 0.448$。宽变成 `224`，高变成 `round(796 * 0.448) = round(356.608) = 357`。
4. **中心裁剪**：从 `224×357` 中心裁到 `224×320`，实际丢弃的面积比例是：
   $$1 - \frac{224 \times 320}{224 \times 357} = 1 - \frac{320}{357} \approx 10.364\%$$

### 10,000 条样本 CPU 预处理真实体检结果

为了摸清这不是孤例还是普遍现象，我们按 9 个非空桶的比例分配配额，从筛选版抽取前 **10,000 条**真实记录，构建纯 T2I SQLite 索引（`--i2t-every 0`，每条 `75–392` tokens）并跑通完整 CPU 图像解码与生产版 `_transform`：

| 指标（`n = 10,000`，按桶配额前缀） | 实测结果 |
| --- | ---: |
| 实际裁剪面积损失 · 均值 | **4.26%** |
| 实际裁剪面积损失 · 中位数 | 4.76% |
| P95 / P99 分位数 | **6.16%** / **8.83%** |
| 最大实际裁剪损失 | **10.36%**（`0.103641`） |
| 超过 6% 阈值的样本数 | **510 条（5.10%）** |
| 超过 10% 阈值的样本数 | **18 条（0.18%）** |

结论很明确：大多数样本确实控制在 6% 左右，但**把上游的“理想 6%”直接当成训练时的硬上限是错的**。

---

## 四、可复现的统一几何代码、像素级重筛逻辑与实测对照

既然问题出在“上游筛选按理想比例算，训练预处理按 32 步长目标像素和 `round` 取整算”，最干净的解法不是硬改训练尺寸，而是**把训练侧的真实几何函数直接抽成唯一真相源（Single Source of Truth），让上游筛选和下游建库调用完全同一段代码**。

### 1. 统一几何与像素对齐筛选函数（可直接运行验证）

下面这段 Python 代码整合自实际修复后的共享几何模块 `lance_bucket_geometry.py` 与像素级过滤判据，直接运行即可复现前文的 `566×400`、`1500×1000@192p` 和 `500×796@256p` 三个算例：

```python
import math
from typing import Tuple

# 统一扩展后的 10 个比例桶（宽:高）
ASPECT_RATIOS: Tuple[Tuple[int, int], ...] = (
    (21, 9), (16, 9), (3, 2), (4, 3), (1, 1),
    (3, 4), (2, 3), (9, 16), (3, 1), (1, 3),
)

def bucket_size(
    width: int,
    height: int,
    resolution: int = 256,
    stride: int = 32,
    use_log_distance: bool = False,
) -> Tuple[int, int]:
    """按目标面积 resolution^2 与步长 stride 计算实际训练目标宽高。"""
    ratio = width / height
    if use_log_distance:
        target_ratio = min(
            (w / h for w, h in ASPECT_RATIOS),
            key=lambda r: abs(math.log(ratio / r)),
        )
    else:
        target_ratio = min(
            (w / h for w, h in ASPECT_RATIOS),
            key=lambda r: abs(r - ratio),
        )

    width_a = round((resolution * resolution * target_ratio) ** 0.5 / stride) * stride
    height_a = round((width_a / target_ratio) / stride) * stride
    height_b = round((resolution * resolution / target_ratio) ** 0.5 / stride) * stride
    width_b = round((height_b * target_ratio) / stride) * stride

    candidates = (
        (max(stride, width_a), max(stride, height_a)),
        (max(stride, width_b), max(stride, height_b)),
    )
    return min(
        candidates,
        key=lambda item: (
            abs(item[0] / item[1] - target_ratio),
            abs(item[0] * item[1] - resolution * resolution),
        ),
    )

def check_lance_crop_policy(
    width: int,
    height: int,
    resolution: int = 256,
    stride: int = 32,
    max_crop_pct: int = 6,
    require_no_upsample: bool = True,
) -> dict:
    """对齐真实 _transform 缩放取整与中心裁剪的筛选判据（纯宽高元数据计算，无需解码原图）。"""
    target_w, target_h = bucket_size(width, height, resolution=resolution, stride=stride)
    scale = max(target_w / width, target_h / height)
    resized_w = round(width * scale)
    resized_h = round(height * scale)

    no_upsample_ok = (width >= target_w and height >= target_h) if require_no_upsample else True
    # 使用精确整数比较替代浮点除法，避免 0.06 边界误差（例如保留恰好 6.00% 的样本）
    crop_ok = (100 * target_w * target_h) >= ((100 - max_crop_pct) * resized_w * resized_h)
    actual_loss = 1.0 - (target_w * target_h) / (resized_w * resized_h)

    return {
        "keep": no_upsample_ok and crop_ok,
        "no_upsample_ok": no_upsample_ok,
        "crop_ok": crop_ok,
        "target_size": (target_w, target_h),
        "resized_size": (resized_w, resized_h),
        "actual_crop_loss": round(actual_loss, 6),
    }

if __name__ == "__main__":
    print("566x400 (linear vs log):",
          bucket_size(566, 400, 256, 32, use_log_distance=False),
          bucket_size(566, 400, 256, 32, use_log_distance=True))
    print("Exact 3:2 @192p:", check_lance_crop_policy(1500, 1000, resolution=192, stride=32))
    print("500x796 @256p:", check_lance_crop_policy(500, 796, resolution=256, stride=32))
    print("480x224 @256p:", check_lance_crop_policy(480, 224, resolution=256, stride=32))
```

注意代码里两个容易被忽略但非常实用的工程细节：
- **整数比较**：`100 * target_w * target_h >= 94 * resized_w * resized_h` 比 `actual_loss <= 0.06` 稳得多，不会因为 IEEE-754 浮点表示误差把恰好 `6.00%` 的样本误删；
- **放过“短边 `< 256` 但够覆盖宽图桶”的图片**：例如 `480×224` 这类横图在 `256p` 宽桶里目标框是 `384×160`，它其实满足不放大条件（`no_upsample_ok=True`，能否留用取决于裁剪率，比如更贴近 `2.4` 比例的 `480×208` 实测裁剪仅 `3.61%`）；实测全量抽样中就有 24 条短边低于 256 的样本通过了像素对齐新规。按 `width >= target_w and height >= target_h` 判断，比硬卡 `min(W, H) >= 256` 更贴合训练真实需求。

### 2. 纯 T2I 在线索引构建时的另一条必查参数

在将筛选版写入 SQLite 在线索引时，如果只做纯文生图（T2I），务必显式传入 `--i2t-every 0` 并用校验脚本打开 `--require-pure-t2i`。因为在线索引脚本的默认参数是 `--i2t-every 4`——每 4 条记录会自动额外派生 1 条 I2T（图生文）虚拟样本，不关掉的话纯 T2I 训练集里会平白多出约四分之一的图文理解样本。

### 3. 从未筛选原库重跑 10,000 条随机对照：到底差多少？

发现问题后，我们没有在旧的“已筛 9,326 万子集”上做二次叠加过滤（因为旧规则还会误杀部分在真实目标框下本来合格的图片），而是直接回到未经裁剪筛选的原始全量建档快照（**99,975,623 条**），用固定随机种子 `seed=20261016` 无放回均匀抽样 **10,000 条**，在完全对齐 `256p + stride=32 + 禁止上采样 + 实际裁剪 ≤ 6%` 的新策略下重跑了一遍筛选与真实 CPU 预处理验证：

| 对照维度（`n = 10,000` 全量无放回随机抽样） | 旧“理想比例 + 短边≥256”规则 | 新“256p 步长 32 像素对齐”规则 |
| --- | ---: | ---: |
| 保留样本数 | 9,344 条（93.44%） | **9,167 条（91.67%）** |
| 其中仅旧规则保留（实际越界或需放大） | **408 条** | 0 条 |
| 其中仅新规则保留（含 24 条短边 <256 的宽/长图） | 0 条 | **231 条** |
| 剔除原因明细（新规则） | — | 812 条实际裁剪 > 6%；21 条需要上采样 |
| 保留集跑真实 CPU `_transform` 均值 / P95 / 最大值 | — | 4.06% / 5.04% / **5.88%** |
| 保留集跑真实 CPU `_transform` **超过 6% / 10%** | — | **0 条 / 0 条** |

把新规则保留的 **9,167 条**送入在线编码模拟（覆盖全部分布非空的 9 个桶并校验随机 latent 组装），每一档桶的估算 token 与实际组装 token 100% 吻合，`above_6pct` 和 `above_10pct` 全部归零。因为筛选计算只依赖原图宽高，不需要打开原图解码也不需要 NPU 算力，全量重发主要成本只是 Parquet 元数据读写（旧策略全量重发在 8 worker 下约 27 分钟）。

---

## 五、写在最后：四条必须守住的严谨边界

1. **首次排查的 `5.10%` 超标率不可外推为全量精确比例**：前文发现 510 条超 6%、18 条超 10% 的那批 10,000 条样本，是按桶配额抽取的确定性前缀，不是全量随机抽样；后续在 `99,975,623` 全量快照上用无放回随机抽样（`seed=20261016`）的 10,000 条才是全局无偏估计（9,167 条保留，Wilson 95% 置信区间 `[91.11%, 92.20%]`）。
2. **本轮全量验证只覆盖 CPU 数据预处理与组批一致性**：包含原图 SHA-256 核验、完整解码、真实缩放裁剪、token 估算以及 8-rank 断点恢复，**不包含 VAE 重建失真与下游扩散模型生图指标（GenEval / DPG / FID）变化**。
3. **像素对齐筛选强绑定“目标分辨率 + 联合步长”**：`91.67%` 的保留率与“零超 6%”的保证只在 **`256p + stride=32 + 禁止上采样`** 条件下成立。当训练进入 `512p` 阶段，或者底层换成了 `patch=1`（`stride=16`）的架构时，所有目标框宽高都要重新算，不能拿 `256p` 筛出来的清单直接声称在 `512p` 下依然满足裁剪上限。
4. **永远核对“元数据宽高”与“真实解码宽高”及 EXIF 方向**：筛选阶段为了省 I/O 只读取了建档时的 `width` / `height` 字段，只有在预处理校验里实际解码原图并执行 `ImageOps.exif_transpose`，才能兜住少数旋转方向标记错误导致的宽高颠倒样本。
