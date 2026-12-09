import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).absolute().parent.parent))

from utils.timm.models.layers import DropPath
from pointnet2_ops import pointnet2_utils
from torch.amp import autocast


# ==========================================
# 1. 基础工具函数
# ==========================================

@autocast(enabled=False, device_type='cuda')
def calc_pwd(x):
    """计算成对距离平方，强制 FP32"""
    x = x.float()
    x2 = x.square().sum(dim=2, keepdim=True)
    return x2 + x2.transpose(1, 2) + torch.bmm(
        x,
        x.transpose(1, 2).mul(-2),
    )


def index_points(points, idx):
    """
    points: [B, N, C]
    idx:
        [B, M] or [B, M, K]
    """
    B, N, C = points.shape

    if idx.dim() == 3:
        M, K = idx.shape[1], idx.shape[2]
        idx = idx.reshape(B, -1, 1).repeat(1, 1, C)
        new_points = torch.gather(points, 1, idx)
        return new_points.view(B, M, K, C)

    idx = idx.reshape(B, -1, 1).repeat(1, 1, C)
    return torch.gather(points, 1, idx).view(B, -1, C)


def get_graph_feature(x, idx):
    """
    获取 KNN 邻居的相对特征。

    x:   [B, N, C]
    idx: [B, N, K]
    """
    nbr = index_points(x, idx)
    x_expand = x.unsqueeze(2).expand_as(nbr)
    return nbr - x_expand


def get_nbr_feature(x, idx):
    """仅获取邻居特征"""
    return index_points(x, idx)


# ==========================================
# 2. SubNeighborhoodMax
# ==========================================

class SubNeighborhoodMax(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=64,
        num_heads=4,
        route_channels=32,
        gamma_init=0.01,
        use_diversity_loss=True,
        attn_temperature=1.0,
    ):
        super().__init__()

        assert in_channels % num_heads == 0, (
            f"in_channels={in_channels} must be divisible by "
            f"num_heads={num_heads}"
        )

        self.in_channels = in_channels
        self.num_heads = num_heads
        self.use_diversity_loss = use_diversity_loss
        self.attn_temperature = attn_temperature

        self.feature_to_coord = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 3),
        )

        self.gamma = nn.Parameter(torch.ones(1) * gamma_init)

        route_in_dim = 3 + 1 + 3 + 1

        self.route_point_mlp = nn.Sequential(
            nn.Linear(route_in_dim, route_channels),
            nn.GELU(),
        )

        self.context_mlp = nn.Sequential(
            nn.Linear(route_channels, route_channels),
            nn.GELU(),
        )

        self.attn_mlp = nn.Sequential(
            nn.Linear(route_channels * 2, route_channels),
            nn.GELU(),
            nn.Linear(route_channels, num_heads),
        )

    def forward(
        self,
        center_xyz,
        neighbor_xyz,
        center_feat,
        neighbor_feat,
        topk=16,
        return_aux=False,
    ):
        """
        center_xyz:    [B, N, 3]
        neighbor_xyz:  [B, N, K, 3]
        center_feat:   [B, N, C]
        neighbor_feat: [B, N, K, C]
        """
        B, N, K, C = neighbor_feat.shape
        H = self.num_heads

        topk = min(topk, K)
        head_dim = C // H

        rel_xyz = neighbor_xyz - center_xyz.unsqueeze(2)          # [B, N, K, 3]
        geo_dist = torch.norm(rel_xyz, dim=-1, keepdim=True)      # [B, N, K, 1]

        offset = self.feature_to_coord(center_feat)               # [B, N, 3]
        offset = torch.tanh(offset)
        offset = self.gamma * offset                              # [B, N, 3]

        rel_xyz_offset = rel_xyz - offset.unsqueeze(2)            # [B, N, K, 3]
        geo_dist_offset = torch.norm(
            rel_xyz_offset,
            dim=-1,
            keepdim=True,
        )                                                         # [B, N, K, 1]

        route_input = torch.cat(
            [
                rel_xyz,
                geo_dist,
                rel_xyz_offset,
                geo_dist_offset,
            ],
            dim=-1,
        )                                                         # [B, N, K, 8]

        point_code = self.route_point_mlp(route_input)            # [B, N, K, route_channels]

        context = self.context_mlp(point_code)                    # [B, N, K, route_channels]
        context = context.mean(dim=2, keepdim=True)               # [B, N, 1, route_channels]
        context = context.expand(-1, -1, K, -1)                   # [B, N, K, route_channels]

        attn_input = torch.cat([point_code, context], dim=-1)     # [B, N, K, route_channels * 2]

        logits = self.attn_mlp(attn_input)                        # [B, N, K, H]

        temperature = max(self.attn_temperature, 1e-6)
        attn = F.softmax(logits / temperature, dim=2)             # [B, N, K, H]

        _, topk_idx = torch.topk(
            logits,
            k=topk,
            dim=2,
            largest=True,
            sorted=True,
        )                                                         # [B, N, topk, H]

        hard_mask = torch.zeros_like(logits)
        hard_mask.scatter_(dim=2, index=topk_idx, value=1.0)      # [B, N, K, H]

        feat_h = neighbor_feat.reshape(B, N, K, H, head_dim)      # [B, N, K, H, head_dim]

        hard_feat = feat_h.masked_fill(
            ~hard_mask.unsqueeze(-1).bool(),
            float("-inf"),
        )

        hard_out = hard_feat.max(dim=2)[0]                        # [B, N, H, head_dim]

        # soft 分支只给路由分支传梯度，不额外影响特征路径
        soft_out = (attn.unsqueeze(-1) * feat_h.detach()).sum(dim=2)

        # forward = hard_out
        # backward = hard branch + soft routing surrogate branch
        head_feat = hard_out + soft_out - soft_out.detach()       # [B, N, H, head_dim]

        out = head_feat.reshape(B, N, C)                          # [B, N, C]

        if return_aux:
            aux = {
                "attn": attn,
                "logits": logits,
                "gamma": self.gamma,
                "offset": offset,
                "topk_idx": topk_idx,
                "hard_mask": hard_mask,
                "rel_xyz_offset": rel_xyz_offset,
                "geo_dist_offset": geo_dist_offset,
            }

            if self.use_diversity_loss:
                aux["div_loss"] = self.diversity_loss(attn)

            return out, aux

        return out

    def diversity_loss(self, attn):
        """
        鼓励不同 head 的邻居选择分布不同。

        attn: [B, N, K, H]
        """
        B, N, K, H = attn.shape

        A = attn.permute(0, 1, 3, 2)                    # [B, N, H, K]
        A = F.normalize(A, p=2, dim=-1)

        sim = torch.matmul(A, A.transpose(-1, -2))      # [B, N, H, H]

        eye = torch.eye(H, device=attn.device, dtype=attn.dtype)
        off_diag = 1.0 - eye
        off_diag = off_diag.view(1, 1, H, H)

        loss = (sim.pow(2) * off_diag).sum() / off_diag.sum().clamp_min(1.0)
        loss = loss / (B * N)

        return loss


# ==========================================
# 3. LFA with SubNeighborhoodMax
# ==========================================

class LFA(nn.Module):
    """
    ScanObjectNN LFA + SubNeighborhoodMax。

    不使用：
    - LocalGeometryEncoder
    - GlobalAnchorModule
    - g_pos
    - geom_feat
    - confidence

    原始逻辑：
        xs = neigh_x - x
        xs_max = xs.max(dim=2)[0]

    修改后：
        xs = neigh_x - x
        xs_max = SubNeighborhoodMax(xyz, neighbor_xyz, x, xs)
    """
    def __init__(
        self,
        in_dim,
        out_dim,
        bn_momentum,
        geom_dim=32,
        init=0.,
        num_heads=4,
        snm_topk=8,
    ):
        super().__init__()

        self.out_dim = out_dim
        self.snm_topk = snm_topk

        self.proj = nn.Linear(in_dim, out_dim, bias=False)

        self.bn = nn.BatchNorm1d(out_dim, momentum=bn_momentum)
        nn.init.constant_(self.bn.weight, init)

        self.SNM = SubNeighborhoodMax(
            in_channels=out_dim,
            hidden_channels=64,
            num_heads=num_heads,
            route_channels=32,
            gamma_init=0.01,
            use_diversity_loss=True,
            attn_temperature=1.0,
        )

    def forward(
        self,
        xyz,
        x,
        knn,
        return_aux=False,
    ):
        """
        xyz: [B, N, 3]
        x:   [B, N, C]
        knn: [B, N, K]
        """
        B, N, _ = x.shape

        x = self.proj(x)                    # [B, N, out_dim]

        neigh_x = index_points(x, knn)      # [B, N, K, out_dim]
        xs = neigh_x - x.unsqueeze(2)       # [B, N, K, out_dim]

        neighbor_xyz = index_points(xyz, knn)   # [B, N, K, 3]

        if return_aux:
            xs_max, aux = self.SNM(
                center_xyz=xyz,
                neighbor_xyz=neighbor_xyz,
                center_feat=x,
                neighbor_feat=xs,
                topk=self.snm_topk,
                return_aux=True,
            )
        else:
            xs_max = self.SNM(
                center_xyz=xyz,
                neighbor_xyz=neighbor_xyz,
                center_feat=x,
                neighbor_feat=xs,
                topk=self.snm_topk,
                return_aux=False,
            )
            aux = None

        xs_max = self.bn(
            xs_max.reshape(B * N, -1)
        ).reshape(B, N, -1)

        if return_aux:
            return xs_max, aux

        return xs_max


# ==========================================
# 4. MLP
# ==========================================

class Mlp(nn.Module):
    def __init__(
        self,
        in_dim,
        mlp_ratio,
        bn_momentum,
        act,
        init=0.,
    ):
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

        x = self.mlp(
            x.reshape(B * N, -1)
        ).reshape(B, N, -1)

        return x


# ==========================================
# 5. Block
# ==========================================

class Block(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        drop_path,
        mlp_ratio,
        bn_momentum,
        act,
        heads,
        geom_dim=32,
    ):
        super().__init__()

        self.dim = dim
        self.depth = depth

        self.mlp = Mlp(
            dim,
            mlp_ratio,
            bn_momentum,
            act,
            0.2,
        )

        self.mlps = nn.ModuleList([
            Mlp(
                dim,
                mlp_ratio,
                bn_momentum,
                act,
            )
            for _ in range(depth // 2)
        ])

        if isinstance(drop_path, list):
            drop_rates = drop_path
        else:
            drop_rates = torch.linspace(
                0.,
                drop_path,
                self.depth,
            ).tolist()

        self.drop_paths = nn.ModuleList([
            DropPath(dpr)
            for dpr in drop_rates
        ])

        self.lfa0 = LFA(
            dim,
            dim,
            bn_momentum,
            geom_dim=geom_dim,
            num_heads=heads,
            snm_topk=8,
        )

        self.lfa1 = LFA(
            dim,
            dim,
            bn_momentum,
            geom_dim=geom_dim,
            num_heads=heads,
            snm_topk=8,
        )

        self.lfa2 = LFA(
            dim,
            dim,
            bn_momentum,
            geom_dim=geom_dim,
            num_heads=heads,
            snm_topk=8,
        )

        self.lfa3 = LFA(
            dim,
            dim,
            bn_momentum,
            geom_dim=geom_dim,
            num_heads=heads,
            snm_topk=8,
        )

    def forward(
        self,
        xyz,
        x,
        knn_raw,
        return_aux=False,
    ):
        """
        xyz:     [B, N, 3]
        x:       [B, N, C]
        knn_raw: [B, N, K]
        """
        aux_list = []
        div_loss = x.new_tensor(0.0)

        x = x + self.drop_paths[0](self.mlp(x))

        if return_aux:
            y, aux = self.lfa0(
                xyz,
                x,
                knn_raw,
                return_aux=True,
            )
            aux_list.append(aux)
            div_loss = div_loss + aux.get("div_loss", x.new_tensor(0.0))
            x = x + self.drop_paths[0](y)

            y, aux = self.lfa1(
                xyz,
                x,
                knn_raw,
                return_aux=True,
            )
            aux_list.append(aux)
            div_loss = div_loss + aux.get("div_loss", x.new_tensor(0.0))
            x = x + self.drop_paths[1](y)

            x = x + self.drop_paths[1](self.mlps[0](x))

            y, aux = self.lfa2(
                xyz,
                x,
                knn_raw,
                return_aux=True,
            )
            aux_list.append(aux)
            div_loss = div_loss + aux.get("div_loss", x.new_tensor(0.0))
            x = x + self.drop_paths[2](y)

            y, aux = self.lfa3(
                xyz,
                x,
                knn_raw,
                return_aux=True,
            )
            aux_list.append(aux)
            div_loss = div_loss + aux.get("div_loss", x.new_tensor(0.0))
            x = x + self.drop_paths[3](y)

            x = x + self.drop_paths[3](self.mlps[1](x))

            block_aux = {
                "lfa_aux": aux_list,
                "div_loss": div_loss,
            }

            return x, block_aux

        x = x + self.drop_paths[0](
            self.lfa0(
                xyz,
                x,
                knn_raw,
                return_aux=False,
            )
        )

        x = x + self.drop_paths[1](
            self.lfa1(
                xyz,
                x,
                knn_raw,
                return_aux=False,
            )
        )

        x = x + self.drop_paths[1](self.mlps[0](x))

        x = x + self.drop_paths[2](
            self.lfa2(
                xyz,
                x,
                knn_raw,
                return_aux=False,
            )
        )

        x = x + self.drop_paths[3](
            self.lfa3(
                xyz,
                x,
                knn_raw,
                return_aux=False,
            )
        )

        x = x + self.drop_paths[3](self.mlps[1](x))

        return x


# ==========================================
# 6. Stage
# ==========================================

class Stage(nn.Module):
    def __init__(
        self,
        args,
        depth=0,
    ):
        super().__init__()

        self.depth = depth

        self.first = depth == 0
        self.last = depth == len(args.depths) - 1

        self.n = args.ns[depth]
        self.k = args.ks[depth]

        dim = args.dims[depth]

        nbr_in_dim = 4 if self.first else 3
        nbr_hid_dim = args.nbr_dims[0] if self.first else args.nbr_dims[1] // 2
        nbr_out_dim = dim if self.first else args.nbr_dims[1]

        self.nbr_embed = nn.Sequential(
            nn.Linear(nbr_in_dim, nbr_hid_dim // 2, bias=False),
            nn.BatchNorm1d(
                nbr_hid_dim // 2,
                momentum=args.bn_momentum,
            ),
            args.act(),

            nn.Linear(nbr_hid_dim // 2, nbr_hid_dim, bias=False),
            nn.BatchNorm1d(
                nbr_hid_dim,
                momentum=args.bn_momentum,
            ),
            args.act(),

            nn.Linear(nbr_hid_dim, nbr_out_dim, bias=False),
        )

        self.nbr_bn = nn.BatchNorm1d(
            dim,
            momentum=args.bn_momentum,
        )

        nn.init.constant_(
            self.nbr_bn.weight,
            0.8 if self.first else 0.2,
        )

        self.nbr_proj = (
            nn.Identity()
            if self.first
            else nn.Linear(nbr_out_dim, dim, bias=False)
        )

        if not self.first:
            in_dim = args.dims[depth - 1]

            self.skip_proj = nn.Sequential(
                nn.Linear(in_dim, dim, bias=False),
                nn.BatchNorm1d(
                    dim,
                    momentum=args.bn_momentum,
                ),
            )

            nn.init.constant_(self.skip_proj[1].weight, 0.3)

        self.blk = Block(
            dim,
            args.depths[depth],
            args.drop_paths[depth],
            args.mlp_ratio,
            args.bn_momentum,
            args.act,
            args.heads[depth],
            geom_dim=32,
        )

        if not self.last:
            self.sub_stage = Stage(
                args,
                depth + 1,
            )

    def forward(
        self,
        x,
        xyz,
        prev_knn,
        pwd,
        return_aux=False,
    ):
        """
        x:   [B, N, C] or None
        xyz: [B, N0, 3]
        pwd: [B, N0, N0]
        """
        if not self.first:
            xyz = xyz[:, :self.n].contiguous()

            B, N, C = x.shape

            x = self.skip_proj(
                x.reshape(B * N, C)
            ).reshape(B, N, -1)

            x = x[:, :self.n]

        _, knn = pwd[:, :self.n, :self.n].topk(
            k=self.k,
            dim=-1,
            largest=False,
            sorted=False,
        )

        B, N, k = knn.shape

        # Initial Spatial Embedding
        nbr = get_graph_feature(xyz, knn)              # [B, N, k, 3]
        nbr = nbr.reshape(B * N * k, 3)

        if self.first:
            height = xyz[..., 1:2] / 40
            height = height - height.min(dim=1, keepdim=True)[0]

            nbr_h = get_nbr_feature(
                height,
                knn,
            ).reshape(B * N * k, 1)

            nbr = torch.cat(
                [nbr, nbr_h],
                dim=1,
            )

        nbr = self.nbr_embed(nbr)
        nbr = nbr.reshape(B * N, k, -1).max(dim=1)[0]

        nbr = self.nbr_proj(nbr)

        nbr = self.nbr_bn(nbr).reshape(B, N, -1)

        x = nbr if self.first else nbr + x

        if return_aux:
            x, blk_aux = self.blk(
                xyz,
                x,
                knn,
                return_aux=True,
            )

            stage_aux = {
                "depth": self.depth,
                "block_aux": blk_aux,
                "div_loss": blk_aux["div_loss"],
            }

            if not self.last:
                sub_x, sub_aux = self.sub_stage(
                    x,
                    xyz,
                    knn,
                    pwd,
                    return_aux=True,
                )

                stage_aux = {
                    "depth": self.depth,
                    "block_aux": blk_aux,
                    "sub_aux": sub_aux,
                    "div_loss": blk_aux["div_loss"] + sub_aux["div_loss"],
                }

                return sub_x, stage_aux

            return x, stage_aux

        x = self.blk(
            xyz,
            x,
            knn,
            return_aux=False,
        )

        if not self.last:
            sub_x = self.sub_stage(
                x,
                xyz,
                knn,
                pwd,
                return_aux=False,
            )
        else:
            sub_x = x

        return sub_x


# ==========================================
# 7. Model
# ==========================================

class MyModel(nn.Module):
    def __init__(
        self,
        args,
    ):
        super().__init__()

        self.args = args

        self.stage = Stage(args)

        in_dim = args.dims[-1]
        bottleneck = args.bottleneck

        self.proj = nn.Sequential(
            nn.BatchNorm1d(
                in_dim,
                momentum=args.bn_momentum,
            ),
            nn.Linear(in_dim, bottleneck),
            args.act(),
        )

        out_dim = args.num_classes

        self.head = nn.Sequential(
            nn.Linear(bottleneck, 512, bias=False),
            nn.BatchNorm1d(
                512,
                momentum=args.bn_momentum,
            ),
            args.act(),

            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(
                256,
                momentum=args.bn_momentum,
            ),
            args.act(),

            nn.Dropout(0.5),
            nn.Linear(256, out_dim),
        )

        self.apply(self._init_weights)

    def _init_weights(
        self,
        m,
    ):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(
        self,
        xyz,
        return_aux=False,
    ):
        """
        xyz: [B, N, 3]
        """
        if not self.training:
            idx = pointnet2_utils.furthest_point_sample(
                xyz,
                1024,
            ).long()
        else:
            idx = pointnet2_utils.furthest_point_sample(
                xyz,
                1200,
            ).long()

            idx = idx[
                :,
                torch.randperm(
                    1200,
                    device=xyz.device,
                )[:1024],
            ]

        xyz = torch.gather(
            xyz,
            1,
            idx.unsqueeze(-1).expand(-1, -1, 3),
        )

        pwd = calc_pwd(xyz)

        if return_aux:
            x, aux = self.stage(
                None,
                xyz,
                None,
                pwd,
                return_aux=True,
            )
        else:
            x = self.stage(
                None,
                xyz,
                None,
                pwd,
                return_aux=False,
            )
            aux = None

        B, N, _ = x.shape

        x = self.proj(
            x.reshape(B * N, -1)
        ).reshape(B, N, -1)

        x = x.max(dim=1)[0]

        logits = self.head(x)

        if return_aux:
            return logits, aux

        return logits


# ==========================================
# 8. 测试与 FLOPs
# ==========================================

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
    # 如果这个脚本和模型定义在同一个文件，可以直接用 MyModel
    # 如果在不同文件，请 import MyModel，例如: from model import MyModel
    # 这里假设你是在模型定义文件的末尾运行，所以直接用 MyModel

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
            print(f"Model: MyModel")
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