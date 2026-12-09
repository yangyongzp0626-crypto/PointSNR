import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.nn.init import trunc_normal_
import sys
from pathlib import Path
import torch.nn.functional as F

sys.path.append(str(Path(__file__).absolute().parent.parent))

from utils.timm.models.layers import DropPath


def checkpoint(function, *args, **kwargs):
    return torch_checkpoint(
        function,
        *args,
        use_reentrant=False,
        **kwargs,
    )


# ==========================================
# 1. SubNeighborhoodMax for S3DIS: [N, C]
# ==========================================

class SubNeighborhoodMax(nn.Module):
    """
    S3DIS 版本 SubNeighborhoodMax。

    输入:
        center_xyz:    [N, 3]
        neighbor_xyz:  [N, K, 3]
        center_feat:   [N, C]
        neighbor_feat: [N, K, C]

    输出:
        out: [N, C]

    低显存改动:
        1. 不再构造 hard_mask
        2. 不再使用 masked_fill
        3. hard branch 使用 topk gather
        4. soft surrogate branch 只在 topk 内计算
        5. aux 不返回大 tensor
    """

    def __init__(
        self,
        in_channels,
        hidden_channels=32,
        num_heads=4,
        route_channels=16,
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
        topk=4,
        return_aux=False,
    ):
        """
        center_xyz:    [N, 3]
        neighbor_xyz:  [N, K, 3]
        center_feat:   [N, C]
        neighbor_feat: [N, K, C]
        """
        N, K, C = neighbor_feat.shape
        H = self.num_heads

        topk = min(topk, K)
        head_dim = C // H

        # ==========================================
        # geometry routing input
        # ==========================================

        rel_xyz = neighbor_xyz - center_xyz.unsqueeze(1)          # [N, K, 3]
        geo_dist = torch.norm(rel_xyz, dim=-1, keepdim=True)      # [N, K, 1]

        offset = self.feature_to_coord(center_feat)               # [N, 3]
        offset = torch.tanh(offset)
        offset = self.gamma * offset

        rel_xyz_offset = rel_xyz - offset.unsqueeze(1)            # [N, K, 3]

        geo_dist_offset = torch.norm(
            rel_xyz_offset,
            dim=-1,
            keepdim=True,
        )                                                         # [N, K, 1]

        route_input = torch.cat(
            [
                rel_xyz,
                geo_dist,
                rel_xyz_offset,
                geo_dist_offset,
            ],
            dim=-1,
        )                                                         # [N, K, 8]

        # 尽早释放局部引用，降低峰值显存
        del rel_xyz
        del geo_dist
        del rel_xyz_offset
        del geo_dist_offset

        point_code = self.route_point_mlp(route_input)            # [N, K, route_channels]

        del route_input

        context = self.context_mlp(point_code)                    # [N, K, route_channels]
        context = context.mean(dim=1, keepdim=True)               # [N, 1, route_channels]
        context = context.expand(-1, K, -1)                       # [N, K, route_channels]

        attn_input = torch.cat(
            [point_code, context],
            dim=-1,
        )                                                         # [N, K, 2 * route_channels]

        del point_code
        del context

        logits = self.attn_mlp(attn_input)                        # [N, K, H]

        del attn_input

        # ==========================================
        # memory efficient hard top-k branch
        #
        # 原版:
        #   hard_mask = torch.zeros_like(logits)
        #   hard_feat = feat_h.masked_fill(...)
        #
        # 低显存版:
        #   只 gather topk 个邻居
        # ==========================================

        topk_logits, topk_idx = torch.topk(
            logits,
            k=topk,
            dim=1,
            largest=True,
            sorted=False,
        )                                                         # [N, topk, H]

        feat_h = neighbor_feat.reshape(N, K, H, head_dim)         # [N, K, H, head_dim]

        gather_idx = topk_idx.unsqueeze(-1).expand(
            -1,
            -1,
            -1,
            head_dim,
        )                                                         # [N, topk, H, head_dim]

        topk_feat = torch.gather(
            feat_h,
            dim=1,
            index=gather_idx,
        )                                                         # [N, topk, H, head_dim]

        hard_out = topk_feat.max(dim=1)[0]                        # [N, H, head_dim]

        # logits 后面只在 return_aux=True 的 div_loss 中需要 topk_logits
        del logits
        del topk_idx
        del gather_idx

        # ==========================================
        # memory efficient soft surrogate branch
        #
        # 原版:
        #   attn = softmax(logits)
        #   soft_out = (attn.unsqueeze(-1) * feat_h.detach()).sum(dim=1)
        #
        # 低显存版:
        #   只在 topk 内计算 soft surrogate
        # ==========================================

        topk_attn = F.softmax(
            topk_logits / max(self.attn_temperature, 1e-6),
            dim=1,
        )                                                         # [N, topk, H]

        soft_out = torch.sum(
            topk_attn.unsqueeze(-1) * topk_feat.detach(),
            dim=1,
        )                                                         # [N, H, head_dim]

        head_feat = hard_out + soft_out - soft_out.detach()       # [N, H, head_dim]

        out = head_feat.reshape(N, C)                             # [N, C]

        if return_aux:
            aux = {
                "gamma": self.gamma,
            }

            if self.use_diversity_loss:
                aux["div_loss"] = self.diversity_loss_from_topk_logits(
                    topk_logits,
                )
            else:
                aux["div_loss"] = out.new_tensor(0.0)

            return out, aux

        return out

    def diversity_loss_from_topk_logits(
        self,
        topk_logits,
        max_points=4096,
    ):
        """
        topk_logits: [N, topk, H]

        低显存 diversity loss:
            1. 不使用完整 [N, K, H] 的 attn
            2. 只基于 topk routing 分布计算
            3. N 很大时随机采样 max_points 个点
        """
        N, topk, H = topk_logits.shape

        if N > max_points:
            ids = torch.randperm(
                N,
                device=topk_logits.device,
            )[:max_points]

            topk_logits = topk_logits[ids]
            N = max_points

        attn = F.softmax(
            topk_logits / max(self.attn_temperature, 1e-6),
            dim=1,
        )                                                         # [N, topk, H]

        A = attn.permute(0, 2, 1)                                # [N, H, topk]
        A = F.normalize(A, p=2, dim=-1)

        sim = torch.matmul(
            A,
            A.transpose(-1, -2),
        )                                                         # [N, H, H]

        eye = torch.eye(
            H,
            device=topk_logits.device,
            dtype=topk_logits.dtype,
        )

        off_diag = 1.0 - eye
        off_diag = off_diag.view(1, H, H)

        loss = (sim.pow(2) * off_diag).sum()
        loss = loss / off_diag.sum().clamp_min(1.0)
        loss = loss / N

        return loss


# ==========================================
# 2. LFA with SubNeighborhoodMax
# ==========================================

class LFA(nn.Module):
    """
    S3DIS LFA + SubNeighborhoodMax。

    原始:
        xs = x_j - x_i
        xs_max = xs.max(dim=1)[0]

    修改:
        xs_max = SubNeighborhoodMax(...)

    低显存:
        snm_topk 默认使用 4
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        bn_momentum,
        geom_dim=32,
        init=0.,
        num_heads=4,
        snm_topk=4,
    ):
        super().__init__()

        self.proj = nn.Linear(in_dim, out_dim, bias=False)

        self.bn = nn.BatchNorm1d(out_dim, momentum=bn_momentum)
        nn.init.constant_(self.bn.weight, init)

        self.snm_topk = snm_topk

        self.SNM = SubNeighborhoodMax(
            in_channels=out_dim,
            hidden_channels=32,
            num_heads=num_heads,
            route_channels=16,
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
        xyz: [N, 3]
        x:   [N, C]
        knn: [N, K]
        """
        x = self.proj(x)                       # [N, out_dim]

        neigh_x = x[knn]                       # [N, K, out_dim]
        xs = neigh_x - x.unsqueeze(1)          # [N, K, out_dim]

        neighbor_xyz = xyz[knn]                # [N, K, 3]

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

        xs_max = self.bn(xs_max)

        if return_aux:
            return xs_max, aux

        return xs_max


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
        return self.mlp(x)


# ==========================================
# 4. Block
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
    ):
        super().__init__()

        self.dim = dim
        self.depth = depth

        self.lfas = nn.ModuleList([
            LFA(
                in_dim=dim,
                out_dim=dim,
                bn_momentum=bn_momentum,
                geom_dim=32,
                num_heads=heads,
                snm_topk=4,
            )
            for _ in range(depth)
        ])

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
            self.dp = [dp > 0. for dp in drop_path]
        else:
            drop_rates = torch.linspace(
                0.,
                drop_path,
                self.depth,
            ).tolist()
            self.dp = [drop_path > 0.] * depth

        self.drop_paths = nn.ModuleList([
            DropPath(dpr)
            for dpr in drop_rates
        ])

    def drop_path(
        self,
        x,
        i,
        pts,
    ):
        if not self.dp[i] or not self.training:
            return x

        return torch.cat(
            [
                self.drop_paths[i](xx)
                for xx in torch.split(x, pts, dim=0)
            ],
            dim=0,
        )

    def forward(
        self,
        xyz,
        x,
        knn_raw,
        pts=None,
        return_aux=False,
    ):
        """
        xyz:     [N, 3]
        x:       [N, C]
        knn_raw: [N, K]
        pts:     当前层每个 sample 的点数
        """
        div_loss = x.new_tensor(0.0)

        x = x + self.drop_path(
            self.mlp(x),
            0,
            pts,
        )

        for i in range(self.depth):
            if return_aux:
                y, aux = self.lfas[i](
                    xyz,
                    x,
                    knn_raw,
                    return_aux=True,
                )

                div_loss = div_loss + aux.get(
                    "div_loss",
                    x.new_tensor(0.0),
                )

                x = x + self.drop_path(
                    y,
                    i,
                    pts,
                )

            else:
                x = x + self.drop_path(
                    self.lfas[i](
                        xyz,
                        x,
                        knn_raw,
                        return_aux=False,
                    ),
                    i,
                    pts,
                )

            if i % 2 == 1:
                x = x + self.drop_path(
                    self.mlps[i // 2](x),
                    i,
                    pts,
                )

        if return_aux:
            block_aux = {
                "div_loss": div_loss,
            }

            return x, block_aux

        return x


# ==========================================
# 5. Stage
# ==========================================

class Stage(nn.Module):
    def __init__(
        self,
        args,
        depth=0,
    ):
        super().__init__()

        self.depth = depth
        self.up_depth = len(args.depths) - 1

        self.first = depth == 0
        self.last = depth == self.up_depth

        self.k = args.ks[depth]

        self.cp = args.use_cp
        cp_bn_momentum = args.cp_bn_momentum if self.cp else args.bn_momentum

        dim = args.dims[depth]

        nbr_in_dim = 7 if self.first else 3
        nbr_hid_dim = args.nbr_dims[0] if self.first else args.nbr_dims[1] // 2
        nbr_out_dim = dim if self.first else args.nbr_dims[1]

        self.nbr_embed = nn.Sequential(
            nn.Linear(nbr_in_dim, nbr_hid_dim // 2, bias=False),
            nn.BatchNorm1d(
                nbr_hid_dim // 2,
                momentum=cp_bn_momentum,
            ),
            args.act(),

            nn.Linear(nbr_hid_dim // 2, nbr_hid_dim, bias=False),
            nn.BatchNorm1d(
                nbr_hid_dim,
                momentum=cp_bn_momentum,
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

            nn.init.constant_(
                self.skip_proj[1].weight,
                0.3,
            )

        self.blk = Block(
            dim,
            args.depths[depth],
            args.drop_paths[depth],
            args.mlp_ratio,
            cp_bn_momentum,
            args.act,
            args.heads[depth],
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

        self.cor_std = 1 / args.cor_std[depth]

        self.cor_head = nn.Sequential(
            nn.Linear(dim, 32, bias=False),
            nn.BatchNorm1d(
                32,
                momentum=args.bn_momentum,
            ),
            args.act(),
            nn.Linear(32, 3, bias=False),
        )

        if not self.last:
            self.sub_stage = Stage(
                args,
                depth + 1,
            )

    def local_aggregation(
        self,
        xyz,
        x,
        knn,
        pts,
        return_aux=False,
    ):
        return self.blk(
            xyz,
            x,
            knn,
            pts,
            return_aux=return_aux,
        )

    def forward(
        self,
        x,
        xyz,
        prev_knn,
        indices,
        pts_list,
        return_aux=False,
    ):
        """
        x:   [N, C]
        xyz: [N, 3]
        """
        if not self.first:
            ids = indices.pop()
            xyz = xyz[ids]
            x = self.skip_proj(x)[ids]

        knn = indices.pop()                   # [N, K]

        N, k = knn.shape

        nbr = xyz[knn] - xyz.unsqueeze(1)     # [N, K, 3]

        if self.first:
            nbr = torch.cat(
                [nbr, x[knn]],
                dim=-1,
            ).view(-1, 7)
        else:
            nbr = nbr.view(-1, 3)

        if self.training and self.cp:
            nbr.requires_grad_()

        nbr_embed_func = lambda t: self.nbr_embed(t).view(
            N,
            k,
            -1,
        ).max(dim=1)[0]

        nbr = (
            checkpoint(nbr_embed_func, nbr)
            if self.training and self.cp
            else nbr_embed_func(nbr)
        )

        nbr = self.nbr_proj(nbr)
        nbr = self.nbr_bn(nbr)

        x = nbr if self.first else nbr + x

        pts = pts_list.pop() if pts_list is not None else None

        # 保持原逻辑:
        # return_aux=False 时可以 checkpoint local_aggregation
        # return_aux=True 时为了稳定返回 div_loss，不对 dict 输出做 checkpoint
        if self.training and self.cp and not return_aux:
            x = checkpoint(
                self.local_aggregation,
                xyz,
                x,
                knn,
                pts,
                False,
            )
            blk_aux = None
        else:
            if return_aux:
                x, blk_aux = self.local_aggregation(
                    xyz,
                    x,
                    knn,
                    pts,
                    return_aux=True,
                )
            else:
                x = self.local_aggregation(
                    xyz,
                    x,
                    knn,
                    pts,
                    return_aux=False,
                )
                blk_aux = None

        if return_aux:
            stage_aux = {
                "depth": self.depth,
                "block_aux": blk_aux,
                "div_loss": blk_aux["div_loss"],
            }
        else:
            stage_aux = None

        if not self.last:
            if return_aux:
                sub_x, sub_c, sub_aux = self.sub_stage(
                    x,
                    xyz,
                    knn,
                    indices,
                    pts_list,
                    return_aux=True,
                )

                stage_aux = {
                    "depth": self.depth,
                    "block_aux": blk_aux,
                    "sub_aux": sub_aux,
                    "div_loss": blk_aux["div_loss"] + sub_aux["div_loss"],
                }

            else:
                sub_x, sub_c = self.sub_stage(
                    x,
                    xyz,
                    knn,
                    indices,
                    pts_list,
                    return_aux=False,
                )
        else:
            sub_x = None
            sub_c = None

        # 原 coordinate reconstruction loss 保留
        if self.training:
            rel_k = torch.randint(
                self.k,
                (N, 1),
                device=x.device,
            )

            rel_k = torch.gather(
                knn,
                1,
                rel_k,
            ).squeeze(1)

            rel_cor = xyz[rel_k] - xyz
            rel_cor.mul_(self.cor_std)

            rel_p = x[rel_k] - x
            rel_p = self.cor_head(rel_p)

            closs = F.mse_loss(
                rel_p,
                rel_cor,
            )

            sub_c = sub_c + closs if sub_c is not None else closs

        x = self.postproj(x)

        if not self.first:
            back_nn = indices[self.depth - 1]
            x = x[back_nn]

        x = self.drop(x)

        sub_x = sub_x + x if sub_x is not None else x

        if return_aux:
            return sub_x, sub_c, stage_aux

        return sub_x, sub_c


# ==========================================
# 6. MyModel
# ==========================================

class MyModel(nn.Module):
    def __init__(
        self,
        args,
    ):
        super().__init__()

        args.cp_bn_momentum = 1 - (1 - args.bn_momentum) ** 0.5

        self.stage = Stage(args)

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
        x,
        indices,
        pts_list=None,
        return_aux=False,
    ):
        """
        xyz:      [N0_total, 3]
        x:        [N0_total, C]
        indices:  list
        pts_list: [
                    level3_counts,
                    level2_counts,
                    level1_counts,
                    level0_counts
                  ]
        """
        indices = indices[:]
        pts_for_stage = pts_list[:] if pts_list is not None else None

        if return_aux:
            x, closs, aux = self.stage(
                x,
                xyz,
                None,
                indices,
                pts_for_stage,
                return_aux=True,
            )

            logits = self.head(x)

            if self.training:
                return logits, closs, aux

            return logits, aux

        x, closs = self.stage(
            x,
            xyz,
            None,
            indices,
            pts_for_stage,
            return_aux=False,
        )

        logits = self.head(x)

        if self.training:
            return logits, closs

        return logits


PointAT = MyModel


# ==========================================
# 7. Quick test
# ==========================================

if __name__ == '__main__':
    import torch
    from torch.utils.data import DataLoader
    import os
    import sys
    from pathlib import Path

    # 引入 thop 用于计算 FLOPs
    from thop import profile
    from thop.utils import clever_format

    # 1. 设置环境 & 导入项目模块
    # 将当前目录加入路径，防止找不到 config 或 model
    sys.path.append(str(Path(__file__).absolute().parent))

    # 确保 config 和 dataset 能被正确导入
    # 假设你的模型文件名叫 model.py (里面包含 MyModel 类)
    # 如果文件名不同，请修改 import
    try:
        from s3dis import S3DIS, s3dis_collate_fn
        from config import s3dis_args, s3dis_warmup_args, my_args, batch_size, learning_rate as lr, epoch, warmup, \
            label_smoothing as ls
        # 假设你的模型类名叫 MyModel
    except ImportError as e:
        print(f"Import Error: {e}")
        print("请检查 s3dis.py, config.py, model.py 是否在当前目录下")
        exit()

    # 显存优化配置
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    device = torch.device("cuda")

    # 2. 准备模型
    print("Initializing model (MyModel)...")
    model = MyModel(my_args).to(device)
    model.eval()  # 关键：设置为评估模式

    # --- 计算静态参数量 (Params) ---
    # 这种方式计算的是模型权重的总数量，与输入无关
    num_params = sum(p.numel() for p in model.parameters())
    print(f"=========================================")
    print(f"Model Parameters: {num_params / 1e6:.2f} M")
    print(f"=========================================")

    # 3. 准备数据
    print("Loading one batch of S3DIS data...")
    # S3DIS 配置: batch_size=1 用于标准 FLOPs 计算
    # loop=1 只需要取一次数据
    # partition="!5" 表示训练集(Area 1,2,3,4,6)，也可以改成 "5" (测试集)，对FLOPs无影响
    dataset = S3DIS(s3dis_args, partition="!5", loop=1)

    testdlr = DataLoader(dataset, batch_size=1,
                         collate_fn=s3dis_collate_fn,
                         shuffle=False,  # 随便取一个就行，不用乱序
                         pin_memory=True,
                         num_workers=4)

    # 获取第一个 Batch
    iter_dl = iter(testdlr)
    # S3DIS Collate 返回: xyz, feature, indices, pts, y
    xyz_cpu, feature_cpu, indices_cpu, pts_cpu, y_cpu = next(iter_dl)

    # 4. 数据移到 GPU & 格式处理
    # 这一步非常关键，必须完全复刻你训练代码中的数据处理逻辑
    xyz = xyz_cpu.to(device, non_blocking=True)
    feature = feature_cpu.to(device, non_blocking=True)

    # 【关键】保持和你原始代码一致的反转逻辑 [::-1]
    # 如果你的训练代码里有这个反转，这里必须加上，否则层级对应不上会报错
    indices = [ii.to(device, non_blocking=True).long() for ii in indices_cpu[::-1]]

    # pts 处理为 list 并反转
    if isinstance(pts_cpu, torch.Tensor):
        pts = pts_cpu.tolist()[::-1]
    else:
        pts = pts_cpu[::-1]  # 假设已经是 list

    num_points = xyz.shape[0]
    print(f"Testing with Input Point Num: {num_points}")

    # 5. 计算 FLOPs (使用 thop)
    print("Running thop.profile to calculate FLOPs...")

    try:
        # thop.profile 会运行一次 forward
        # 注意：indices[:] 和 pts[:] 传入副本，因为模型内部可能会 pop() 消耗掉列表
        # 如果不传副本，列表空了可能会导致后续报错
        macs, params_thop = profile(model, inputs=(xyz, feature, indices[:], pts[:]), verbose=False)

        # 格式化输出 (例如: 1.23G, 4.56M)
        macs_fmt, params_fmt = clever_format([macs, params_thop], "%.3f")

        print(f"=========================================")
        print(f"Task: S3DIS Semantic Segmentation")
        print(f"Input Shape: [Batch=1, N={num_points}, C={xyz.shape[-1]}]")
        print(f"-----------------------------------------")
        print(f"Parameters (thop): {params_fmt}")
        print(f"FLOPs (MACs):      {macs_fmt}")
        print(f"=========================================")

        # 额外显示原始数值，方便写论文精确记录
        print(f"Raw MACs:   {macs}")
        print(f"Raw Params: {params_thop}")

    except Exception as e:
        print(f"\n[Error] 计算失败: {e}")
        print("提示：")
        print("1. 请确保 config 中 depths >= 4 (如果 Block 代码硬编码了索引3)")
        print("2. 请检查 indices 反转逻辑是否与模型 forward 里的 pop 顺序一致")
        import traceback

        traceback.print_exc()