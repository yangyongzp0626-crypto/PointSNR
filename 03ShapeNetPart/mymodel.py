import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.nn.init import trunc_normal_
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).absolute().parent.parent))

from utils.timm.models.layers import DropPath
from pointnet2_ops import pointnet2_utils


# ==========================================
# 1. 基础工具函数
# ==========================================

@torch.no_grad()
@autocast(enabled=False, device_type='cuda')
def calc_pwd(x):
    """
    计算成对距离平方。
    仅用于 FPS / KNN / 回插索引，不参与梯度。
    """
    x = x.float()
    x2 = x.square().sum(dim=2, keepdim=True)
    pwd = x2 + x2.transpose(1, 2) - 2.0 * torch.bmm(x, x.transpose(1, 2))
    return pwd.clamp_min_(0.0)


def index_points(points, idx):
    """
    points: [B, N, C]
    idx:
        [B, M] or [B, M, K]
    """
    B, N, C = points.shape

    if idx.dim() == 3:
        M, K = idx.shape[1], idx.shape[2]
        idx_flat = idx.reshape(B, -1, 1).expand(-1, -1, C)
        new_points = torch.gather(points, 1, idx_flat)
        return new_points.reshape(B, M, K, C)

    M = idx.shape[1]
    idx_flat = idx.reshape(B, M, 1).expand(-1, -1, C)
    return torch.gather(points, 1, idx_flat)


def get_graph_feature(x, idx):
    """
    获取 KNN 邻居的相对特征 x_j - x_i

    x:   [B, N, C]
    idx: [B, N, K]
    """
    nbr = index_points(x, idx)
    x_expand = x.unsqueeze(2).expand_as(nbr)
    return nbr - x_expand


def get_nbr_feature(x, idx):
    """
    仅获取邻居特征
    """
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

        attn_input = torch.cat([point_code, context], dim=-1)     # [B, N, K, 2 * route_channels]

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
# 3. MLP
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
        x = self.mlp(x.reshape(B * N, -1)).reshape(B, N, -1)
        return x


# ==========================================
# 4. LFA with SubNeighborhoodMax
# ==========================================

class LFA(nn.Module):
    """
    ShapeNet LFA + SubNeighborhoodMax。

    删除：
    - LocalGeometryEncoder
    - geom_feat
    - confidence
    - gate_mlp
    - msg_mlp
    - geom_scale

    保留：
    - x_j - x_i 局部相对特征
    - BN
    - 原始 LFA 残差接入方式

    修改：
    - 原 xs.max(dim=2)[0] 替换为 SubNeighborhoodMax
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

        self.lfas = nn.ModuleList([
            LFA(
                dim,
                dim,
                bn_momentum,
                geom_dim=geom_dim,
                num_heads=heads,
                snm_topk=8,
            )
            for _ in range(depth)
        ])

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

        for i in range(self.depth):
            if return_aux:
                y, aux = self.lfas[i](
                    xyz,
                    x,
                    knn_raw,
                    return_aux=True,
                )

                aux_list.append(aux)
                div_loss = div_loss + aux.get("div_loss", x.new_tensor(0.0))

                x = x + self.drop_paths[i](y)

            else:
                x = x + self.drop_paths[i](
                    self.lfas[i](
                        xyz,
                        x,
                        knn_raw,
                        return_aux=False,
                    )
                )

            if i % 2 == 1:
                x = x + self.drop_paths[i](
                    self.mlps[i // 2](x)
                )

        if return_aux:
            block_aux = {
                "lfa_aux": aux_list,
                "div_loss": div_loss,
            }
            return x, block_aux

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

        # first stage:
        # rel_xyz: 3
        # normal: 3
        # height: 1
        # total: 7
        nbr_in_dim = 7 if self.first else 3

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
            else nn.Linear(
                nbr_out_dim,
                dim,
                bias=False,
            )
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

        self.drop = DropPath(args.head_drops[depth])

        self.postproj = nn.Sequential(
            nn.BatchNorm1d(
                dim,
                momentum=args.bn_momentum,
            ),
            nn.Linear(
                dim,
                args.head_dim,
                bias=False,
            ),
        )

        nn.init.constant_(
            self.postproj[0].weight,
            (args.dims[0] / dim) ** 0.5,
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
        x:
            first stage: normal, [B, full_N, 3]
            later stage: feature, [B, N_prev, C]

        xyz: [B, full_N, 3]
        pwd: [B, full_N, full_N]
        """
        if not self.first:
            xyz = xyz[:, :self.n].contiguous()

            B, N_prev, C = x.shape

            x = self.skip_proj(
                x.reshape(B * N_prev, C)
            ).reshape(B, N_prev, -1)

            x = x[:, :self.n]

        _, knn = pwd[:, :self.n, :self.n].topk(
            k=self.k,
            dim=-1,
            largest=False,
            sorted=False,
        )

        B, N, k = knn.shape

        # spatial embedding
        nbr = get_graph_feature(xyz, knn)              # [B, N, k, 3]
        nbr = nbr.reshape(B * N * k, 3)

        if self.first:
            height = xyz[..., 1:2] / 10
            height = height - height.min(dim=1, keepdim=True)[0]

            if self.training:
                height = height + torch.empty(
                    (B, 1, 1),
                    device=xyz.device,
                ).uniform_(-0.1, 0.1) * 4

            # normal + height: [B, N, 4]
            normal_height = torch.cat(
                [x, height],
                dim=-1,
            )

            nbr_h = get_nbr_feature(
                normal_height,
                knn,
            ).reshape(B * N * k, -1)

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

        else:
            x = self.blk(
                xyz,
                x,
                knn,
                return_aux=False,
            )

            stage_aux = None

        # next stage
        if not self.last:
            if return_aux:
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

            else:
                sub_x = self.sub_stage(
                    x,
                    xyz,
                    knn,
                    pwd,
                    return_aux=False,
                )
        else:
            sub_x = None

        # upsample / projection to full_N
        x = self.postproj(
            x.reshape(B * N, -1)
        ).reshape(B, N, -1)

        if not self.first:
            _, back_nn = pwd[:, :, :N].topk(
                k=1,
                dim=-1,
                largest=False,
                sorted=False,
            )

            x = get_nbr_feature(
                x,
                back_nn,
            )                                                   # [B, full_N, 1, head_dim]

        full_N = pwd.shape[-1]

        x = self.drop(
            x.reshape(B * full_N, -1)
        )                                                       # [B * full_N, head_dim]

        sub_x = sub_x + x if sub_x is not None else x

        if return_aux:
            return sub_x, stage_aux

        return sub_x


# ==========================================
# 7. MyModel
# ==========================================

class MyModel(nn.Module):
    def __init__(
        self,
        args,
    ):
        super().__init__()

        self.args = args

        self.stage = Stage(args)
        self.ns = args.ns

        hid_dim = args.head_dim
        out_dim = args.num_classes

        self.head = nn.Sequential(
            nn.BatchNorm1d(
                hid_dim,
                momentum=args.bn_momentum,
            ),
            args.act(),
            nn.Linear(
                hid_dim,
                out_dim,
            ),
        )

        self.shape_classes = args.shape_classes

        self.shapeproj = nn.Sequential(
            nn.Linear(
                self.shape_classes,
                64,
                bias=False,
            ),
            nn.BatchNorm1d(
                64,
                momentum=args.bn_momentum,
            ),
            nn.Linear(
                64,
                args.head_dim,
                bias=False,
            ),
        )

        self.apply(self._init_weights)

    def _init_weights(
        self,
        m,
    ):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(
        self,
        xyz,
        normal,
        shape,
        return_aux=False,
    ):
        """
        xyz:    [B, N, 3]
        normal: [B, N, 3]
        shape:  [B]
        """
        B, _, _ = xyz.shape

        idx = pointnet2_utils.furthest_point_sample(
            xyz,
            2048,
        ).long()

        mask = idx == 0
        mask[:, 0].fill_(False)
        ridx = (idx, mask)

        xyz = index_points(
            xyz,
            idx,
        )

        normal = index_points(
            normal,
            idx,
        )

        B, N, _ = xyz.shape

        pwd = calc_pwd(xyz)

        if return_aux:
            x, aux = self.stage(
                normal,
                xyz,
                None,
                pwd,
                return_aux=True,
            )
        else:
            x = self.stage(
                normal,
                xyz,
                None,
                pwd,
                return_aux=False,
            )
            aux = None

        shape = F.one_hot(
            shape,
            self.shape_classes,
        ).float()

        shape = self.shapeproj(shape)                           # [B, head_dim]

        shape = shape.view(
            B,
            1,
            -1,
        ).expand(
            -1,
            N,
            -1,
        ).reshape(
            B * N,
            -1,
        )

        x = x + shape

        x = self.head(x)                                        # [B * N, num_classes]

        if return_aux:
            return x, ridx, aux

        return x, ridx


# 兼容旧训练脚本中使用 PointAT 的情况
PointAT = MyModel


# ==========================================
# 8. 测试与 FLOPs
# ==========================================

if __name__ == '__main__':
    import torch
    from thop import profile
    from thop.utils import clever_format
    import sys
    from pathlib import Path

    try:
        from config import my_args
    except ImportError:
        sys.path.append(str(Path(__file__).absolute().parent))
        from config import my_args

    def calculate_flops():
        print("Loading configuration from config.py...")
        print(f"Depths: {my_args.depths}")
        print(f"Heads: {my_args.heads}")

        model = MyModel(my_args).cuda()
        model.eval()

        N = my_args.ns[0]

        dummy_xyz = torch.rand(1, N, 3).cuda()
        dummy_normal = torch.rand(1, N, 3).cuda()
        dummy_shape = torch.randint(0, 16, (1,)).cuda()

        print(f"\n正在计算 FLOPs: Batch=1, N={N}, C=3")

        try:
            macs, params = profile(
                model,
                inputs=(dummy_xyz, dummy_normal, dummy_shape),
                verbose=False,
            )

            macs_fmt, params_fmt = clever_format(
                [macs, params],
                "%.3f",
            )

            print("=" * 40)
            print("Model: ShapeNet + SubNeighborhoodMax")
            print(f"Input xyz shape:    {dummy_xyz.shape}")
            print(f"Input normal shape: {dummy_normal.shape}")
            print(f"Input shape label:  {dummy_shape.shape}")
            print("-" * 40)
            print(f"Parameters: {params_fmt}")
            print(f"FLOPs:      {macs_fmt}")
            print("=" * 40)
            print(f"Raw MACs:   {macs}")
            print(f"Raw Params: {params}")

            with torch.no_grad():
                out, ridx = model(
                    dummy_xyz,
                    dummy_normal,
                    dummy_shape,
                )

                print(f"Output shape: {out.shape}")

                out, ridx, aux = model(
                    dummy_xyz,
                    dummy_normal,
                    dummy_shape,
                    return_aux=True,
                )

                print(f"Output shape with aux: {out.shape}")
                print(f"Div loss: {aux['div_loss']}")

            print("======================测试成功======================")

        except IndexError as e:
            print("\n!!! 错误: 索引越界 IndexError !!!")
            print(f"详情: {e}")
            print("-" * 40)
            print("排查建议：")
            print("当前 Block 依赖 args.depths 中每个 depth 与 drop_paths 长度一致。")
            print(f"当前 config.py 中 depths 设置为: {my_args.depths}")

        except Exception as e:
            print(f"\n计算发生其他错误: {e}")

    calculate_flops()