import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).absolute().parent.parent))
from utils.timm.models.layers import DropPath
from utils.cutils import knn_edge_maxpooling
from pointnet2_ops import pointnet2_utils
from torch.amp import autocast


@autocast(enabled=False, device_type='cuda')
def calc_pwd(x, return_square=True):
    """
    计算距离矩阵。
    默认返回平方距离以避免 sqrt(0) 的梯度 NaN 问题，且 KNN 排序结果一致。
    """
    # 方式1: 使用 cdist (p=2) 但需注意 NaN，或者直接用 p=2 且后续不反向传播 sqrt
    # 方式2: 简单的平方展开 (a-b)^2 = a^2 + b^2 - 2ab
    # 这里为了 KNN 速度，直接用 cdist 但不依赖其梯度（KNN idx 不需要梯度）

    with torch.no_grad():  # KNN 索引通常不需要梯度
        dist = torch.cdist(x, x, p=2)

    if return_square:
        return dist.pow(2)
    return dist


def index_points(points, idx):
    B, N, C = points.shape
    if idx.dim() == 3: # [B, M, K]
        M, K = idx.shape[1], idx.shape[2]
        # 将 B, M, K 拉平处理，一次性索引
        idx = idx.reshape(B, -1, 1).repeat(1, 1, C)
        new_points = torch.gather(points, 1, idx)
        return new_points.view(B, M, K, C)
    else: # [B, M]
        idx = idx.reshape(B, -1, 1).repeat(1, 1, C)
        return torch.gather(points, 1, idx).view(B, -1, C)


def knn(a: torch.Tensor, b: torch.Tensor, K: int) -> torch.Tensor:
    """
    Args:
        a: Tensor of shape (B, N, C)
        b: Tensor of shape (B, M, C)
        K: 邻居数量

    Returns:
        idx: LongTensor of shape (B, N, K)，表示 b 中对应的最近 K 个点的索引
    """
    dist = torch.cdist(a, b)
    # largest=False 表示从小到大取
    idx = dist.topk(K, dim=-1, largest=False).indices
    return idx


def get_graph_feature(x, idx):
    B, N, C = x.shape
    k = idx.shape[-1]
    nbr = torch.gather(x, 1, idx.view(B, N * k, 1).expand(-1, -1, C)).view(B * N, k, C)
    x = x.view(B * N, 1, C).expand(-1, k, -1)
    return nbr - x


def get_nbr_feature(x, idx):
    B, N, k = idx.shape
    C = x.shape[-1]
    nbr = torch.gather(x, 1, idx.view(B, N * k, 1).expand(-1, -1, C)).view(B * N * k, C)
    return nbr


class GAAttn(nn.Module):
    """
    [Point Transformer V1 版本] Vector Attention

    特点：
    1. 使用向量注意力 (Vector Attention)，而非标量点积。
    2. 基于减法关系：Query - Key + Pos。
    3. 位置编码 (Delta) 同时注入到 Attention 权重计算和 Value 聚合中。
    """

    def __init__(self, dim, heads=None, mlp_hidden=None):
        """
        args:
            dim: 输入通道数
            heads: 为了兼容接口保留参数，但在 PTv1 原文中通常不分头(或者视为 C 个头)，这里不使用。
            mlp_hidden: 为了兼容接口保留参数。
        """
        super().__init__()
        self.dim = dim

        # 1. 特征变换 (Linear Projections)
        # phi (Query-like), psi (Key-like), alpha (Value-like)
        self.phi = nn.Linear(dim, dim)
        self.psi = nn.Linear(dim, dim)
        self.alpha = nn.Linear(dim, dim)

        # 2. 位置编码 MLP (Position Encoding, delta)
        # 输入 3维相对坐标 -> 输出 dim 维位置特征
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, dim),
            nn.BatchNorm1d(dim),  # PTv1 通常会在 MLP 中间加 BN/ReLU
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        # 3. 注意力权重生成 MLP (Gamma)
        # 输入 dim (特征差值+位置) -> 输出 dim (注意力权重向量)
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
            # 注意：这里不需要 Softmax，Softmax 会在 forward 中对邻域维度做
        )

        # 4. 输出 BN (保持你原有 Block 的一致性)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, coords, feats, neighbor_idx):
        """
        coords: [B,N,3]
        feats:  [B,N,C]
        neighbor_idx: [B,N,K]
        """
        B, N, C = feats.shape
        K = neighbor_idx.shape[2]

        # ==== 1. 数据 Gather ====
        # 中心点特征
        center_feats = feats  # (B, N, C)
        # 邻域点特征
        neigh_feats = index_points(feats, neighbor_idx)  # (B, N, K, C)

        # 坐标
        center_coords = coords.unsqueeze(2)  # (B, N, 1, 3)
        neigh_coords = index_points(coords, neighbor_idx)  # (B, N, K, 3)

        # ==== 2. 位置编码 (Delta) ====
        # 计算相对坐标 (p_i - p_j)
        # 注意：PTv1 原文通常是 p_i - p_j，这里顺序只要统一即可
        rel_pos = center_coords - neigh_coords  # (B, N, K, 3)

        # 通过 MLP 生成位置编码 delta
        # pos_mlp 中有 BN，需要 (B, C, N) 或 (B*N, C) 形式，这里 reshape 处理
        delta = self.pos_mlp(rel_pos.view(B * N * K, 3)).view(B, N, K, C)

        # ==== 3. 准备特征 (Phi, Psi, Alpha) ====
        # Query: phi(x_i) -> (B, N, 1, C)
        q = self.phi(center_feats).unsqueeze(2)

        # Key: psi(x_j) -> (B, N, K, C)
        k = self.psi(neigh_feats)

        # Value: alpha(x_j) -> (B, N, K, C)
        v = self.alpha(neigh_feats)

        # ==== 4. 计算 Vector Attention Weights ====
        # 公式: gamma(phi(xi) - psi(xj) + delta)
        # 这里的关系是基于减法 (Subtraction) 而非点积
        relation = q - k + delta

        # 通过 MLP 生成权重向量
        attn_logits = self.attn_mlp(relation.view(B * N * K, C)).view(B, N, K, C)

        # 在邻域维度 K 上做 Softmax
        # 结果 shape: (B, N, K, C) -> 注意这是 Vector，每个通道都有独立的权重
        attn_weights = torch.softmax(attn_logits, dim=2)

        # ==== 5. 聚合 (Aggregation) ====
        # 公式: sum(attn * (alpha(xj) + delta))
        # Value 也需要加上位置编码
        value_with_pos = v + delta

        # Element-wise product (Hadamard product) 这里的乘法是逐元素的
        weighted_feats = attn_weights * value_with_pos

        # Sum over neighbors
        out = weighted_feats.sum(dim=2)  # (B, N, C)

        # ==== 6. 后处理 ====
        out = self.bn(out.view(B * N, -1)).view(B, N, -1)

        return out


class Mlp(nn.Module):
    def __init__(self, in_dim, mlp_ratio, bn_momentum, act, init=0.):
        super().__init__()
        hid_dim = round(in_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            act(),
            nn.Linear(hid_dim, in_dim, bias=False),
            nn.BatchNorm1d(in_dim, momentum=bn_momentum),
        )
        nn.init.constant_(self.mlp[-1].weight, init)

    def forward(self, x):
        B, N, C = x.shape
        x = self.mlp(x.view(B * N, -1)).view(B, N, -1)
        return x


class Block(nn.Module):
    def __init__(self, dim, depth, drop_path, mlp_ratio, bn_momentum, act, heads):
        super().__init__()
        self.dim = dim
        self.depth = depth

        self.mlp = Mlp(dim, mlp_ratio, bn_momentum, act, 0.2)
        self.mlps = nn.ModuleList([
            Mlp(dim, mlp_ratio, bn_momentum, act) for _ in range(depth // 2)
        ])
        if isinstance(drop_path, list):
            drop_rates = drop_path
        else:
            drop_rates = torch.linspace(0., drop_path, self.depth).tolist()
        self.drop_paths = nn.ModuleList([
            DropPath(dpr) for dpr in drop_rates
        ])
        self.lpa0 = GAAttn(self.dim, heads, 32)
        self.lpa1 = GAAttn(self.dim, heads, 32)
        self.lpa2 = GAAttn(self.dim, heads, 32)
        self.lpa3 = GAAttn(self.dim, heads, 32)

    def forward(self, xyz, x, knn_idx):
        x = x + self.drop_paths[0](self.mlp(x))
        x = x + self.drop_paths[0](self.lpa0(xyz, x, knn_idx))
        x = x + self.drop_paths[1](self.lpa1(xyz, x, knn_idx))
        x = x + self.drop_paths[1](self.mlps[0](x))
        x = x + self.drop_paths[2](self.lpa2(xyz, x, knn_idx))
        x = x + self.drop_paths[3](self.lpa3(xyz, x, knn_idx))
        x = x + self.drop_paths[3](self.mlps[1](x))

        return x


class Stage(nn.Module):
    def __init__(self, args, depth=0):
        super().__init__()

        self.depth = depth

        self.first = first = depth == 0
        self.last = last = depth == len(args.depths) - 1

        self.n = args.ns[depth]
        self.k = args.ks[depth]

        dim = args.dims[depth]
        nbr_in_dim = 4 if self.first else 3
        nbr_hid_dim = args.nbr_dims[0] if first else args.nbr_dims[1] // 2
        nbr_out_dim = dim if first else args.nbr_dims[1]
        self.nbr_embed = nn.Sequential(
            nn.Linear(nbr_in_dim, nbr_hid_dim // 2, bias=False),
            nn.BatchNorm1d(nbr_hid_dim // 2, momentum=args.bn_momentum),
            args.act(),
            nn.Linear(nbr_hid_dim // 2, nbr_hid_dim, bias=False),
            nn.BatchNorm1d(nbr_hid_dim, momentum=args.bn_momentum),
            args.act(),
            nn.Linear(nbr_hid_dim, nbr_out_dim, bias=False)
        )
        self.nbr_bn = nn.BatchNorm1d(dim, momentum=args.bn_momentum)
        nn.init.constant_(self.nbr_bn.weight, 0.8 if first else 0.2)
        self.nbr_proj = nn.Identity() if first else nn.Linear(nbr_out_dim, dim, bias=False)

        if not first:
            in_dim = args.dims[depth - 1]
            self.skip_proj = nn.Sequential(
                nn.Linear(in_dim, dim, bias=False),
                nn.BatchNorm1d(dim, momentum=args.bn_momentum)
            )
            nn.init.constant_(self.skip_proj[1].weight, 0.3)

        self.blk = Block(dim, args.depths[depth], args.drop_paths[depth], args.mlp_ratio, args.bn_momentum, args.act,
                         args.heads[depth])

        if not last:
            self.sub_stage = Stage(args, depth + 1)

    def forward(self, x, xyz, prev_knn, pwd):
        """
        x: B x N x C
        """
        # downsampling
        if not self.first:
            xyz = xyz[:, :self.n].contiguous()
            B, N, C = x.shape
            x = self.skip_proj(x.view(B * N, C)).view(B, N, -1)[:, :self.n]

        _, knn = pwd[:, :self.n, :self.n].topk(k=self.k, dim=-1, largest=False, sorted=False)

        # spatial encoding
        B, N, k = knn.shape
        nbr = get_graph_feature(xyz, knn).view(-1, 3)
        if self.first:
            height = xyz[..., 1:2] / 10
            height -= height.min(dim=1, keepdim=True)[0]
            if self.training:
                height += torch.empty((B, 1, 1), device=xyz.device).uniform_(-0.2, 0.2) * 4
            nbr = torch.cat([nbr, get_nbr_feature(height, knn)], dim=1)

        nbr = self.nbr_embed(nbr).view(B * N, k, -1).max(dim=1)[0]
        nbr = self.nbr_proj(nbr)
        nbr = self.nbr_bn(nbr).view(B, N, -1)
        x = nbr if self.first else nbr + x

        # main block
        x = self.blk(xyz, x, knn)

        # next stage
        if not self.last:
            sub_x = self.sub_stage(x, xyz, knn, pwd)
        else:
            sub_x = x
        return sub_x


class MyModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.stage = Stage(args)

        in_dim = args.dims[-1]
        bottleneck = args.bottleneck

        self.proj = nn.Sequential(
            nn.BatchNorm1d(in_dim, momentum=args.bn_momentum),
            nn.Linear(in_dim, bottleneck),
            args.act()
        )

        out_dim = args.num_classes

        self.head = nn.Sequential(
            nn.Linear(bottleneck, 512, bias=False),
            nn.BatchNorm1d(512, momentum=args.bn_momentum),
            args.act(),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256, momentum=args.bn_momentum),
            args.act(),
            nn.Dropout(.5),
            nn.Linear(256, out_dim)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, xyz):

        idx = pointnet2_utils.furthest_point_sample(xyz, 1024).long()
        xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        pwd = calc_pwd(xyz)
        x = self.stage(None, xyz, None, pwd)
        B, N, _ = x.shape
        x = self.proj(x.view(B * N, -1)).view(B, N, -1).max(dim=1)[0]

        return self.head(x)


if __name__ == '__main__':
    import torch
    from thop import profile
    from thop.utils import clever_format
    import sys
    from pathlib import Path

    # 1. 导入你的配置
    # 假设 config.py 在当前目录或 python path 下
    try:
        from config import my_args
    except ImportError:
        # 如果找不到，尝试添加路径（根据你的目录结构调整）
        sys.path.append(str(Path(__file__).absolute().parent))
        from config import my_args


    # 2. 导入模型类
    # 如果这个脚本和模型定义在同一个文件，可以直接用 GAA
    # 如果在不同文件，请 import GAA，例如: from model import GAA
    # 这里假设你是在模型定义文件的末尾运行，所以直接用 GAA

    def calculate_flops():
        print(f"Loading configuration from config.py...")
        print(f"Depths: {my_args.depths}")
        print(f"Heads: {my_args.heads}")

        # 初始化模型
        model = MyModel(my_args).cuda()
        model.eval()

        # 3. 构造输入张量
        # FLOPs 计算通常 Batch Size 设为 1
        # 点云数量 N 通常取配置中的第一层数量 (my_args.ns[0])，一般是 1024
        N = my_args.ns[0]
        dummy_input = torch.rand(1, N, 3).cuda()

        print(f"\n正在计算 (Batch=1, N={N}, C=3)...")

        # 4. 运行 thop
        try:
            # profile 会实际运行一次模型的 forward
            macs, params = profile(model, inputs=(dummy_input,), verbose=False)

            # 格式化输出 (例如: 1.23G, 4.56M)
            macs_fmt, params_fmt = clever_format([macs, params], "%.3f")

            print("=" * 40)
            print(f"Model: GAA")
            print(f"Input Shape: {dummy_input.shape}")
            print("-" * 40)
            print(f"Parameters (参数量): {params_fmt}")
            print(f"FLOPs (计算量):      {macs_fmt}")
            print("=" * 40)
            print(f"Raw MACs:   {macs}")
            print(f"Raw Params: {params}")

        except IndexError as e:
            print("\n!!! 错误: 索引越界 (IndexError) !!!")
            print(f"详情: {e}")
            print("-" * 40)
            print("【排查建议】")
            print("你的 Block 代码中硬编码了 `drop_paths[3]` (需要 depth >= 4)。")
            print(f"但你的 config.py 中 depths 设置为: {my_args.depths}")
            print("如果 depth < 4，请修改 Block 类代码或增加 config 中的 depth。")
        except Exception as e:
            print(f"\n计算发生其他错误: {e}")


    calculate_flops()
