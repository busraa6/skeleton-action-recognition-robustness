"""ST-GCN and CTR-GCN on one shared backbone.

Both models use the same ten spatial-temporal blocks, temporal convolutions, input normalisation and
classifier; they differ only in the spatial graph convolution:

- ST-GCN (Yan et al., 2018): a fixed skeleton graph split into three partitions (self, inward, outward),
  with a learnable importance weight on every edge.
- CTR-GCN (Chen et al., 2021): a channel-wise topology refinement graph convolution. A shared, learnable
  topology initialised from the skeleton is refined per sample and per channel group by a term computed
  from the input features, so joints that are not connected in the skeleton can exchange information.

The input is joint coordinates (N, 3, T, V, M); bone vectors (joint minus parent joint) are computed inside
the model, so any corruption of the joints is reflected in the bones as well.
"""

import math

import torch
import torch.nn as nn

from .graph import NUM_JOINTS, PARENT, adjacency

CHANNELS = [(64, 1), (64, 1), (64, 1), (64, 1), (128, 2), (128, 1), (128, 1), (256, 2), (256, 1), (256, 1)]


def _init_conv(conv):
    nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


def _init_bn(bn, scale=1.0):
    nn.init.constant_(bn.weight, scale)
    nn.init.zeros_(bn.bias)


class STGraphConv(nn.Module):
    """Spatial graph convolution of ST-GCN: sum over partitions k of (A_k * importance_k) X W_k."""

    def __init__(self, c_in, c_out, A):
        super().__init__()
        self.register_buffer("A", torch.tensor(A))
        self.importance = nn.Parameter(torch.ones_like(self.A))
        self.k = A.shape[0]
        self.conv = nn.Conv2d(c_in, c_out * self.k, 1)
        _init_conv(self.conv)

    def forward(self, x):
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, -1, t, v)
        return torch.einsum("nkctv,kuv->nctu", x, self.A * self.importance)


class CTRGC(nn.Module):
    """Channel-wise topology refinement for one partition (Chen et al., 2021, eq. 4-6)."""

    def __init__(self, c_in, c_out):
        super().__init__()
        rel = 8 if c_in <= 16 else c_in // 8
        self.conv1 = nn.Conv2d(c_in, rel, 1)
        self.conv2 = nn.Conv2d(c_in, rel, 1)
        self.conv3 = nn.Conv2d(c_in, c_out, 1)
        self.conv4 = nn.Conv2d(rel, c_out, 1)
        for c in (self.conv1, self.conv2, self.conv3, self.conv4):
            _init_conv(c)

    def forward(self, x, A, alpha):
        q = self.conv1(x).mean(-2)  # (N, R, V), features averaged over time
        k = self.conv2(x).mean(-2)
        rel = torch.tanh(q.unsqueeze(-1) - k.unsqueeze(-2))  # (N, R, V, V), pairwise joint relations
        topo = self.conv4(rel) * alpha + A  # (N, C_out, V, V), one refined topology per channel
        return torch.einsum("ncuv,nctv->nctu", topo, self.conv3(x))


class CTRGraphConv(nn.Module):
    def __init__(self, c_in, c_out, A):
        super().__init__()
        self.A = nn.Parameter(torch.tensor(A))  # shared topology, learnable, initialised from the skeleton
        self.alpha = nn.Parameter(torch.zeros(1))
        self.subsets = nn.ModuleList(CTRGC(c_in, c_out) for _ in range(A.shape[0]))

    def forward(self, x):
        return sum(g(x, self.A[i], self.alpha) for i, g in enumerate(self.subsets))


class Block(nn.Module):
    def __init__(self, c_in, c_out, A, graph, stride=1, residual=True):
        super().__init__()
        self.gcn = (STGraphConv if graph == "stgcn" else CTRGraphConv)(c_in, c_out, A)
        self.bn_g = nn.BatchNorm2d(c_out)
        self.down = nn.Identity() if c_in == c_out else nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out))
        self.tcn = nn.Sequential(
            nn.Conv2d(c_out, c_out, (9, 1), stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(c_out),
        )
        if not residual:
            self.res = None
        elif c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=(stride, 1)), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)
        _init_bn(self.bn_g, 1e-6)  # graph branch starts close to the identity path
        _init_conv(self.tcn[0])
        _init_bn(self.tcn[1])

    def forward(self, x):
        y = self.relu(self.bn_g(self.gcn(x)) + self.down(x))
        y = self.tcn(y)
        return self.relu(y + (0 if self.res is None else self.res(x)))


class Model(nn.Module):
    def __init__(self, graph="stgcn", num_classes=60, bone=True, num_bodies=2):
        super().__init__()
        assert graph in ("stgcn", "ctrgcn")
        A = adjacency()
        self.bone = bone
        c = 6 if bone else 3
        self.register_buffer("parent", torch.tensor(PARENT, dtype=torch.long))
        self.data_bn = nn.BatchNorm1d(num_bodies * c * NUM_JOINTS)
        layers, c_in = [], c
        for i, (c_out, stride) in enumerate(CHANNELS):
            layers.append(Block(c_in, c_out, A, graph, stride, residual=i > 0))
            c_in = c_out
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(c_in, num_classes)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2.0 / num_classes))
        _init_bn(self.data_bn)

    def features(self, x):
        """x: joints (N, 3, T, V, M) -> pooled features (N, 256)."""
        if self.bone:
            x = torch.cat([x, x - x[:, :, :, self.parent]], dim=1)
        n, c, t, v, m = x.shape
        x = x.permute(0, 4, 3, 1, 2).reshape(n, m * v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).reshape(n * m, c, t, v)
        x = self.layers(x)
        return x.view(n, m, x.shape[1], -1).mean(-1).mean(1)

    def forward(self, x):
        return self.fc(self.features(x))
