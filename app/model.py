"""INT8 缺陷分类器的内置两层线性模型与校准样本。

本模块只使用 NumPy，不依赖任何外部模型文件或网络资源：
- ``W1, b1``：首层线性层（输入特征 -> 隐层激活）
- ``W2, b2``：二层线性层（反量化后的首层激活 -> 缺陷类别输出）
- ``X``：内置的 4 条产线校准样本（与题目 /docs 演示使用的四条样本一致）

校准量化流程（严格按需求实现）：
    h   = X @ W1.T + b1                # 首层浮点输出
    c   = clip(h, -T, T)               # 按部署人员设定的裁剪阈值 T 裁剪
    s1  = T / 127                      # 首层对称 INT8 尺度
    q   = clip(round(c / s1), -127, 127)
    hq  = q * s1                       # 反量化，作为二层输入
    y   = hq @ W2.T + b2               # 二层浮点输出
    s2  = max|y| / 127                 # 二层尺度：全批输出最大绝对值 / 127
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INT8_MAX = 127
INT8_MIN = -127  # 题目规定对称量化区间为 -127～127（不使用 -128）

# 固定随机种子，保证每次启动得到完全相同的模型与样本，自测结果可复现。
MODEL_SEED = 20261205

FEATURE_NAMES = [
    "area",        # 缺陷面积
    "length",      # 长度
    "width",       # 宽度
    "aspect",      # 长宽比
    "perimeter",   # 周长
    "texture",      # 纹理能量
    "contrast",    # 局部对比度
    "edge_density",  # 边缘密度
]

CLASS_NAMES = ["scratch", "dent", "crack"]

# 四条内置校准样本（特征顺序见 FEATURE_NAMES，数值为归一化后的产线统计量）。
CALIBRATION_X = np.array(
    [
        [1.20, 3.40, 0.80, 4.25, 5.10, 0.62, 1.10, 0.88],  # 狭长划痕
        [2.60, 1.50, 2.10, 0.71, 4.30, 0.41, 0.95, 0.35],  # 圆形凹坑
        [0.90, 4.10, 0.55, 7.45, 6.20, 0.78, 1.42, 0.97],  # 细长裂纹
        [3.10, 2.20, 1.90, 1.16, 5.80, 0.55, 1.28, 0.61],  # 混合缺陷
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class TwoLayerLinearModel:
    """两层线性模型及其元信息。"""

    w1: np.ndarray  # (H, D)
    b1: np.ndarray  # (H,)
    w2: np.ndarray  # (K, H)
    b2: np.ndarray  # (K,)
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    seed: int

    @property
    def input_dim(self) -> int:
        return self.w1.shape[1]

    @property
    def hidden_dim(self) -> int:
        return self.w1.shape[0]

    @property
    def output_dim(self) -> int:
        return self.w2.shape[0]

    def layer1_float(self, x: np.ndarray) -> np.ndarray:
        """首层浮点前向：``x @ W1.T + b1``，单样本或批量均可。"""
        x = np.asarray(x, dtype=np.float64)
        return x @ self.w1.T + self.b1

    def layer2_float(self, h_dequant: np.ndarray) -> np.ndarray:
        """二层浮点前向：``h_dequant @ W2.T + b2``。"""
        h_dequant = np.asarray(h_dequant, dtype=np.float64)
        return h_dequant @ self.w2.T + self.b2


def build_model(seed: int = MODEL_SEED) -> TwoLayerLinearModel:
    """用固定种子构造内置两层线性模型（每次进程启动结果一致）。"""
    rng = np.random.default_rng(seed)
    d_in = len(FEATURE_NAMES)
    h_dim = 6
    k_out = len(CLASS_NAMES)
    w1 = rng.normal(loc=0.0, scale=0.85, size=(h_dim, d_in))
    b1 = rng.normal(loc=0.0, scale=0.35, size=(h_dim,))
    w2 = rng.normal(loc=0.0, scale=0.95, size=(k_out, h_dim))
    b2 = rng.normal(loc=0.0, scale=0.25, size=(k_out,))
    return TwoLayerLinearModel(
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        feature_names=tuple(FEATURE_NAMES),
        class_names=tuple(CLASS_NAMES),
        seed=seed,
    )


def quantize_layer1(h_float: np.ndarray, threshold: float) -> tuple[np.ndarray, float, np.ndarray]:
    """首层：阈值定尺度 -> 裁剪 -> 对称 INT8 量化 -> 反量化。

    返回 ``(h_dequant, scale1, q_int)``。
    """
    if threshold <= 0:
        raise ValueError("首层裁剪阈值必须为正数")
    scale1 = threshold / INT8_MAX
    clipped = np.clip(h_float, -threshold, threshold)
    q = np.rint(clipped / scale1).astype(np.int64)
    q = np.clip(q, INT8_MIN, INT8_MAX)
    h_dequant = q.astype(np.float64) * scale1
    return h_dequant, float(scale1), q


def layer2_scale(y_batch: np.ndarray) -> float:
    """二层尺度：全批二层输出最大绝对值 / 127。"""
    y_batch = np.asarray(y_batch, dtype=np.float64)
    return float(np.abs(y_batch).max() / INT8_MAX)


def full_calibration_reference(model: TwoLayerLinearModel, x: np.ndarray, threshold: float) -> dict:
    """一次性算完整批校准，作为 API 增量结果的对照基准（自测用）。"""
    h = model.layer1_float(x)
    hq, s1, q = quantize_layer1(h, threshold)
    y = model.layer2_float(hq)
    s2 = layer2_scale(y)
    return {
        "threshold": float(threshold),
        "scale_layer1": s1,
        "scale_layer2": s2,
        "layer1_float": h,
        "layer1_clipped": np.clip(h, -threshold, threshold),
        "layer1_q": q,
        "layer1_dequant": hq,
        "layer2_output": y,
        "max_abs_layer2": float(np.abs(y).max()),
    }
