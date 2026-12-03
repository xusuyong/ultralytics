"""test_signalseq_pooling.py — 池化模块的单元测试。
把 signalseq_pooling.py 里的类放进 head.py 之后, 把下面的 import 改成 from ultralytics.nn.modules.head import ...
当前写法假设两个文件在同一目录, 并且需要先提供 ResTCNBlock (见 conftest 处理)。"""
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import signalseq_pooling as sp


# 本地测试用的 ResTCNBlock / ChanNorm1d (与 head.py 中的实现一致), 注入到被测模块
class _ChanNorm1d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class _ResTCNBlock(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.n1 = _ChanNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 1)
        self.n2 = _ChanNorm1d(c)

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        return F.relu(x + self.n2(self.c2(y)))


sp.ResTCNBlock = _ResTCNBlock


@pytest.mark.parametrize("hw", [4, 8, 16])
def test_radius_map_is_symmetric(hw):
    r = sp._radius_map(hw, hw, "cpu", torch.float32).reshape(hw, hw)
    assert torch.allclose(r, r.flip(0)) and torch.allclose(r, r.flip(1)) and torch.allclose(r, r.t())


@pytest.mark.parametrize("kind", ["gap", "center", "radial", "attn"])
def test_pool_output_dim(kind):
    f = torch.rand(6, 32, 8, 8)
    pool, dim = sp.build_pool(kind, 32, 4)
    assert pool(f).shape == (6, dim)


@pytest.mark.parametrize("kind", ["gap", "center", "radial"])
def test_pool_rot_flip_invariant(kind):
    """池化算子本身对 rot90 / 翻转不变 (卷积特征图不要求, 这里只测池化)。"""
    torch.manual_seed(0)
    f = torch.rand(3, 16, 8, 8)
    pool, _ = sp.build_pool(kind, 16, 4)
    base = pool(f)
    for k in (1, 2, 3):
        assert torch.allclose(base, pool(torch.rot90(f, k, (2, 3))), atol=1e-5)
    assert torch.allclose(base, pool(f.flip(3)), atol=1e-5)


def test_radial_separates_rings():
    """只在某个半径处有响应的特征图, 对应环的输出应明显大于其它环。"""
    hw = 16
    r = sp._radius_map(hw, hw, "cpu", torch.float32).reshape(1, 1, hw, hw)
    pool = sp.RadialPool(4)  # 环中心 0, 0.4, 0.8, 1.2
    ring_map = ((r - 0.8).abs() < 0.1).float()
    out = pool(ring_map).reshape(4)
    assert out.argmax().item() == 2
    center_map = (r < 0.15).float()
    assert pool(center_map).reshape(4).argmax().item() == 0


def test_center_pool_suppresses_corners():
    hw = 8
    r = sp._radius_map(hw, hw, "cpu", torch.float32).reshape(1, 1, hw, hw)
    corner = (r > 1.2).float()
    inner = (r < 0.5).float()
    pool = sp.CenterPool(sigma=0.9, power=4.0)
    assert pool(inner)[0, 0] > 10 * pool(corner)[0, 0]


def test_attn_pool_init_close_to_weighted_mean():
    torch.manual_seed(0)
    f = torch.rand(2, 8, 8, 8)
    attn = sp.AttnPool(8, heads=2, r0=0.9, power=4.0)
    ref = sp.CenterPool(sigma=0.9, power=4.0)(f)[:, :8]  # 加权平均部分
    out = attn(f).reshape(2, 2, 8)
    assert torch.allclose(out[:, 0], ref, atol=5e-2)


@pytest.mark.parametrize("pool", ["gap", "center", "radial", "attn"])
def test_head_forward_variable_z_and_padding(pool):
    ch = (32, 64, 128)
    head = sp.SignalSeqHead(2, 64, 64, pool, [4, 4, 3], ch)
    b, z = 2, 20
    maps = [torch.rand(b * z, c, s, s) for c, s in zip(ch, (16, 8, 4))]
    head._seq_shape = (b, z)
    head._valid = torch.ones(b, z)
    y = head(maps)
    assert y.shape == (b, 2, z) and torch.isfinite(y).all()
    y.sum().backward()
    assert all(p.grad is not None for p in head.parameters())


def test_head_rejects_bad_n_rings():
    with pytest.raises(ValueError):
        sp.SignalSeqHead(2, 64, 64, "radial", [4, 4], (32, 64, 128))


def test_border_swap_keeps_center_changes_border():
    rng = np.random.RandomState(0)
    x = rng.rand(10, 32, 32).astype(np.float32)
    donor = rng.rand(7, 32, 32).astype(np.float32)
    y = sp.border_swap(x, donor, r0=0.8, soft=0.05, rng=np.random.RandomState(1))
    assert y.shape == x.shape
    assert np.allclose(y[:, 14:18, 14:18], x[:, 14:18, 14:18])          # 中心不变
    assert not np.allclose(y[:, :2, :], x[:, :2, :])                     # 外围被换
