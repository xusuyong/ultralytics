"""
signalseq_pooling.py — SignalSeqHead 的空间感知池化 (替换原来的全局 GAP/GMP)

用法: 把本文件里的 4 个池化类 + build_pool + SignalSeqHead 粘进 ultralytics/nn/modules/head.py,
替换原来的 SignalSeqHead (ChanNorm1d / ResTCNBlock 沿用你现有的)。

pool 取值 (用于做消融):
  "gap"    原行为: 全局平均 + 全局最大。               输出维度 2C
  "center" 固定中心加权: 加权平均 + 加权最大。          输出维度 2C
  "radial" 按到中心的距离分 K 个同心环做平均 (推荐)。   输出维度 K*C, 对旋转/翻转不敏感
  "attn"   可学习的注意力池化, 以中心加权为先验初始化。  输出维度 heads*C

yaml 写法 (parse_model 会在最后追加 ch 列表, 所以 pool/n_rings 必须排在 ch 之前):
  - [[4, 6, 9], 1, SignalSeqHead, [nc, 128, 128, "radial", [4, 4, 3]]]
n_rings 可以是整数, 也可以是每个 tap 一个值: 128 输入下 P3/P4/P5 的特征图是 16x16/8x8/4x4,
4x4 只有 3 种不同半径, 环数设成 3, 否则前两个环会重合。

注意: 编写时没有在 torch 环境下运行过, 请先跑 test_signalseq_pooling.py。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _radius_map(h: int, w: int, device, dtype) -> torch.Tensor:
    """特征图每个位置到图中心的归一化距离, 图边缘中点 = 1 (半幅), 角 = 1.414。返回 (h*w,)。"""
    ys = (torch.arange(h, device=device, dtype=dtype) - (h - 1) / 2) / (h / 2)
    xs = (torch.arange(w, device=device, dtype=dtype) - (w - 1) / 2) / (w / 2)
    return (ys[:, None] ** 2 + xs[None, :] ** 2).sqrt().reshape(-1)


class GapGmpPool(nn.Module):
    """原行为: 全局平均 + 全局最大, (N,C,h,w) -> (N,2C)。作为消融基线。"""

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)


class CenterPool(nn.Module):
    """固定的中心加权池化: 权重 w(r) = exp(-0.5 * (r / sigma) ** power)。
    power=2 是高斯; power=4 是"平顶"(半径内近似 1, 之外快速下降)。
    注意: 线路圈在半径 r0 处而不在中心, sigma 必须盖住环半径, 否则会把要看的环一起压掉。"""

    def __init__(self, sigma: float = 0.9, power: float = 4.0):
        super().__init__()
        self.sigma, self.power = float(sigma), float(power)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        n, c, h, w = f.shape
        wt = torch.exp(-0.5 * (_radius_map(h, w, f.device, f.dtype) / self.sigma) ** self.power)  # (hw,)
        flat = f.flatten(2)                                                                        # (N,C,hw)
        avg = (flat * wt).sum(-1) / wt.sum().clamp(min=1e-6)
        mx = (flat * wt).amax(-1)
        return torch.cat([avg, mx], 1)


class RadialPool(nn.Module):
    """同心环池化: 按到图中心的距离把特征图软分成 K 个环, 每个环内求平均, 拼接成 (N, K*C)。
    - 保留"半径"信息: 线路圈落在哪个环、是否同心, 都体现在各环的响应差异上。
    - 对 rot90 / 翻转严格不变, 和你训练时的 XY 增强一致。
    - 最外面的环承接边缘邻孔, 后面的线性层可以学着忽略它。
    软分配(高斯)而不是硬分箱, 是因为 4x4 这种小特征图硬分箱会退化。"""

    def __init__(self, n_rings: int = 4, r_hi: float = 1.2):
        super().__init__()
        self.n_rings = int(n_rings)
        self.register_buffer("centers", torch.linspace(0.0, r_hi, self.n_rings), persistent=False)
        self.sigma = 0.5 * r_hi / max(self.n_rings - 1, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        n, c, h, w = f.shape
        r = _radius_map(h, w, f.device, f.dtype)                                                  # (hw,)
        wt = torch.exp(-0.5 * ((r[None, :] - self.centers[:, None].to(f.dtype)) / self.sigma) ** 2)  # (K,hw)
        wt = wt / wt.sum(-1, keepdim=True).clamp(min=1e-6)
        return torch.matmul(wt, f.flatten(2).transpose(1, 2)).flatten(1)                          # (N,K*C)


class AttnPool(nn.Module):
    """可学习的注意力池化, 以"平顶中心加权"为先验: logit = 1x1 卷积 + log 先验, 再对位置做 softmax。
    初始时卷积权重接近 0, 等价于中心加权平均; 训练中网络可以自己调整该看哪里。
    heads 个头各自取一份加权特征, 拼接成 (N, heads*C)。"""

    def __init__(self, c: int, heads: int = 4, r0: float = 0.9, power: float = 4.0):
        super().__init__()
        self.att = nn.Conv2d(c, heads, 1)
        nn.init.normal_(self.att.weight, std=1e-3)   # 小随机数, 打破各头对称
        nn.init.zeros_(self.att.bias)
        self.r0, self.power = float(r0), float(power)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        n, c, h, w = f.shape
        prior = -0.5 * (_radius_map(h, w, f.device, f.dtype) / self.r0) ** self.power   # (hw,) log 先验, 与 CenterPool(sigma=r0) 一致
        a = (self.att(f).flatten(2) + prior).softmax(-1)                            # (N,heads,hw)
        return torch.matmul(a, f.flatten(2).transpose(1, 2)).flatten(1)             # (N,heads*C)


def build_pool(kind: str, c: int, n_rings: int) -> tuple[nn.Module, int]:
    """返回 (池化模块, 输出维度)。"""
    kind = str(kind).lower()
    if kind == "gap":
        return GapGmpPool(), 2 * c
    if kind == "center":
        return CenterPool(), 2 * c
    if kind == "radial":
        return RadialPool(n_rings), n_rings * c
    if kind == "attn":
        return AttnPool(c, heads=n_rings), n_rings * c
    raise ValueError(f"unknown pool '{kind}', expected gap | center | radial | attn")


class SignalSeqHead(nn.Module):
    """2.5D Signal Layer Sequence localization head (空间感知池化版)。

    参数顺序 (nc, feat, ch_tcn, pool, n_rings, ch, dilations): parse_model 会把 ch 追加在 yaml 参数之后。
    依赖 head.py 里已有的 ResTCNBlock。"""

    export = False
    format = None

    def __init__(
        self,
        nc: int = 2,
        feat: int = 128,
        ch_tcn: int = 128,
        pool: str = "gap",
        n_rings=4,
        ch=(),
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
    ):
        super().__init__()
        if isinstance(ch, int):
            ch = (ch,)
        self.nc, self.nl, self.feat, self.ch_tcn = nc, len(ch), feat, ch_tcn
        self.stride = torch.tensor([32.0])
        self._seq_shape: tuple[int, int] | None = None
        self._valid: torch.Tensor | None = None

        rings = [int(n_rings)] * len(ch) if isinstance(n_rings, int) else [int(k) for k in n_rings]
        if len(rings) != len(ch):
            raise ValueError(f"n_rings 需要 1 个整数或与 tap 数 ({len(ch)}) 等长的列表, 得到 {rings}")
        built = [build_pool(pool, c, k) for c, k in zip(ch, rings)]
        self.pools = nn.ModuleList([p for p, _ in built])
        dim = sum(d for _, d in built)

        self.fc = nn.Linear(dim, feat)
        self.inp = nn.Conv1d(feat, ch_tcn, 1)
        self.blocks = nn.ModuleList([ResTCNBlock(ch_tcn, int(d)) for d in dilations])  # noqa: F821 (head.py 内已有)
        self.ctx_fc = nn.Linear(ch_tcn, ch_tcn)
        self.out = nn.Conv1d(ch_tcn, nc, 1)

    def forward(self, x):
        feats = x if isinstance(x, (list, tuple)) else [x]
        f = F.relu(self.fc(torch.cat([p(fm) for p, fm in zip(self.pools, feats)], 1)))  # (B*Z, feat)

        b, z = self._seq_shape if self._seq_shape is not None else (f.shape[0], 1)
        f = f.reshape(b, z, -1).transpose(1, 2)  # (B, feat, Z)

        valid = self._valid
        if valid is not None:
            v = valid.unsqueeze(1)
            hid = self.inp(f) * v
            for blk in self.blocks:
                hid = blk(hid) * v
            ctx = (hid * v).sum(2) / v.sum(2).clamp(min=1.0)
            hid = (hid + self.ctx_fc(ctx).unsqueeze(-1)) * v
        else:
            hid = self.inp(f)
            for blk in self.blocks:
                hid = blk(hid)
            hid = hid + self.ctx_fc(hid.mean(2)).unsqueeze(-1)
        return self.out(hid)


# ----------------------------------------------------------------------------
# 数据增强: 边缘互换 (训练 SignalSeqDataset 里用), 专门教网络忽略边缘邻孔
# ----------------------------------------------------------------------------
def border_swap(x, donor, r0: float = 0.85, soft: float = 0.1, rng=None):
    """把体数据 x (D,H,W, float32 [0,1]) 的外围环带 (归一化半径 > r0) 换成另一个体数据 donor 的外围,
    中心区域不动, 过渡带宽度 soft。donor 的 z 随机错位并循环对齐到 x 的深度。
    这样同一个中心孔会配上各种各样的"邻孔", 网络只有靠中心的线路圈才能保持预测不变。
    x 与 donor 的 XY 尺寸必须相同 (都已经 resize 到 imgsz)。"""
    import numpy as np

    rng = rng or np.random
    d, h, w = x.shape
    ys = (np.arange(h) - (h - 1) / 2) / (h / 2)
    xs = (np.arange(w) - (w - 1) / 2) / (w / 2)
    r = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)
    m = np.clip((r - r0) / max(soft, 1e-6), 0.0, 1.0).astype(np.float32)   # 0 = 中心, 1 = 外围
    off = rng.randint(0, donor.shape[0])
    idx = (np.arange(d) + off) % donor.shape[0]
    return (x * (1.0 - m) + donor[idx] * m).astype(np.float32)
