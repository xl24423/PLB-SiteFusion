"""PLB-SiteFusion model architecture, graph transformer layers, and optimizer."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_all_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


setALlSeed = set_all_seed


def gather_nodes(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    neighbors_flat = neighbor_idx.view((neighbor_idx.shape[0], -1))
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.view(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(h_nodes: torch.Tensor, h_neighbors: torch.Tensor, e_idx: torch.Tensor) -> torch.Tensor:
    return torch.cat([h_neighbors, gather_nodes(h_nodes, e_idx)], -1)


def gather_edges(edges: torch.Tensor, nodes: torch.Tensor, e_idx: torch.Tensor) -> torch.Tensor:
    b, n, k, c = edges.shape
    node_j = torch.gather(nodes.unsqueeze(2).expand(-1, -1, k, -1), 1, e_idx.unsqueeze(-1).expand(-1, -1, -1, c))
    node_i = nodes.unsqueeze(2).repeat(1, 1, k, 1)
    return torch.cat([node_i, edges, node_j], dim=-1)


class NoamOpt:
    """Warmup + inverse-sqrt learning-rate wrapper around Adam."""

    def __init__(self, model_size: int, factor: float, warmup: int, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0.0

    def step(self) -> None:
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p["lr"] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step: int | None = None) -> float:
        step = self._step if step is None else step
        return self.factor * (self.model_size ** (-0.5) * min(step ** (-0.5), step * self.warmup ** (-1.5)))

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()


def get_std_opt(len_size: int, batch_size: int, parameters, d_model: int, top_lr: float = 0.0005) -> NoamOpt:
    warmup = 11 * max(1, int(len_size / batch_size))
    factor = top_lr / (d_model ** (-0.5) * min(warmup ** (-0.5), warmup * warmup ** (-1.5)))
    return NoamOpt(d_model, factor, warmup, torch.optim.Adam(parameters, lr=0, betas=(0.9, 0.98), eps=1e-9))


class CrossAttention(nn.Module):
    def __init__(self, d_model: int = 256, heads: int = 8, attn_dropout: float = 0.1, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.query = nn.Linear(d_model, d_model * heads)
        self.key = nn.Linear(d_model, d_model * heads)
        self.value = nn.Linear(d_model, d_model * heads)
        self.out = nn.Linear(d_model * heads, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node: torch.Tensor, ligand: torch.Tensor, ligand_mask=None) -> torch.Tensor:
        b, n, _ = node.size()
        _, l, _ = ligand.size()
        q = self.query(node).view(b, n, -1, self.d_model).transpose(1, 2)
        k = self.key(ligand).view(b, l, -1, self.d_model).transpose(1, 2)
        v = self.value(ligand).view(b, l, -1, self.d_model).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
        if ligand_mask is not None:
            attn = attn.masked_fill(~ligand_mask[:, None, None, :].bool(), torch.finfo(attn.dtype).min)
        attn = self.attn_dropout(F.softmax(attn, dim=-1))
        x = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, -1)
        return self.out(self.dropout(x))


class LMlp(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(self.dropout(F.leaky_relu(self.fc1(x))))
        return self.ln2(self.dropout(F.leaky_relu(self.fc2(x))))


class FeedForward(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class NeighborAttention(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, num_heads: int = 4, attn_drop: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.num_hidden = num_hidden
        self.attn_drop = nn.Dropout(attn_drop)
        self.W_Q = nn.Linear(num_hidden, num_hidden, bias=False)
        self.W_K = nn.Linear(num_in, num_hidden, bias=False)
        self.W_V = nn.Linear(num_in, num_hidden, bias=False)
        self.W_O = nn.Linear(num_hidden, num_hidden, bias=False)

    def _masked_softmax(self, attend_logits: torch.Tensor, mask_attend: torch.Tensor, dim: int = -1) -> torch.Tensor:
        neg_inf = torch.tensor(np.finfo(np.float32).min, device=attend_logits.device, dtype=attend_logits.dtype)
        attend_logits = torch.where(mask_attend > 0, attend_logits, neg_inf)
        return mask_attend * F.softmax(attend_logits, dim)

    def forward(self, h_V, h_E, mask_attend=None, pose_attn_bias=None, pose_attn_beta: float = 0.2):
        n_batch, n_nodes, n_neighbors = h_E.shape[:3]
        n_heads = self.num_heads
        d = int(self.num_hidden / n_heads)

        q = self.W_Q(h_V).view([n_batch, n_nodes, 1, n_heads, 1, d])
        k = self.W_K(h_E).view([n_batch, n_nodes, n_neighbors, n_heads, d, 1])
        v = self.W_V(h_E).view([n_batch, n_nodes, n_neighbors, n_heads, d])

        attend_logits = torch.matmul(q, k).view([n_batch, n_nodes, n_neighbors, n_heads]).transpose(-2, -1) / np.sqrt(d)
        if pose_attn_bias is not None:
            attend_logits = attend_logits + float(pose_attn_beta) * pose_attn_bias.unsqueeze(2).to(attend_logits.dtype)

        if mask_attend is not None:
            attend = self._masked_softmax(attend_logits, mask_attend.unsqueeze(2).expand(-1, -1, n_heads, -1))
        else:
            attend = F.softmax(attend_logits, -1)

        attend = self.attn_drop(attend)
        h_V_update = torch.matmul(attend.unsqueeze(-2), v.transpose(2, 3)).view([n_batch, n_nodes, self.num_hidden])
        return self.W_O(h_V_update)


class EdgeMLP(nn.Module):
    def __init__(self, num_hidden: int, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_hidden)
        self.EdgeMLP = nn.Sequential(
            nn.Linear(3 * num_hidden, num_hidden),
            nn.SiLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.SiLU(),
        )

    def forward(self, node, edge, edge_index):
        return self.norm(edge + self.dropout(self.EdgeMLP(gather_edges(edge, node, edge_index))))


class Context(nn.Module):
    def __init__(self, num_hidden: int, dropout: float = 0.2):
        super().__init__()
        self.ContextMLP = nn.Sequential(
            nn.Linear(3 * num_hidden, num_hidden),
            nn.SiLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_hidden)

    def forward(self, node, ligand, mask=None):
        if mask is None:
            mean_node = torch.mean(node, dim=1)
            max_node, _ = torch.max(node, dim=1)
        else:
            mask_f = mask.float()
            denom = torch.clamp(torch.sum(mask_f, dim=1, keepdim=True), min=1.0)
            mean_node = torch.sum(node * mask_f.unsqueeze(-1), dim=1) / denom
            max_node, _ = torch.max(node.masked_fill(mask_f.unsqueeze(-1) == 0, torch.finfo(node.dtype).min), dim=1)
        l = ligand.shape[1]
        h_L = torch.cat([mean_node.unsqueeze(1).expand(-1, l, -1), max_node.unsqueeze(1).expand(-1, l, -1), ligand], dim=-1)
        return self.norm(ligand + self.dropout(self.ContextMLP(h_L)))


class GraphTransformer(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, num_heads: int = 4, attn_drop: float = 0.2, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden) for _ in range(3)])
        self.CrossAttn = CrossAttention(num_hidden, num_heads, attn_drop, dropout)
        self.NeighAttn = NeighborAttention(num_hidden, num_in, num_heads, attn_drop)
        self.dense = FeedForward(num_hidden, num_hidden * 4, dropout)
        self.edge_update = EdgeMLP(num_hidden, dropout)
        self.context = Context(num_hidden, dropout)

    def forward(self, node, edge, edge_index, ligand, mask=None, mask_attend=None, ligand_mask=None, pose_attn_bias=None, pose_attn_beta: float = 0.2):
        h_EV = cat_neighbors_nodes(node, edge, edge_index)
        dh = self.NeighAttn(node, h_EV, mask_attend, pose_attn_bias=pose_attn_bias, pose_attn_beta=pose_attn_beta)
        node = self.norm[0](node + self.dropout(dh))
        node = self.norm[1](node + self.dropout(self.CrossAttn(node, ligand, ligand_mask=ligand_mask)))
        node = self.norm[2](node + self.dropout(self.dense(node)))
        if mask is not None:
            node = mask.unsqueeze(-1) * node
        ligand = self.context(node, ligand, mask)
        edge = self.edge_update(node, edge, edge_index)
        return node, edge, ligand


class EdgeFeature(nn.Module):
    def __init__(self, num_hidden: int = 64, rbf_num: int = 16, top_k: int = 5, D_max: float = 20.0):
        super().__init__()
        self.top_k = top_k
        self.rbf_num = rbf_num
        self.D_max = D_max
        self.edge_emb = nn.Linear(rbf_num * 6 + 25, num_hidden)
        self.norm_edge = nn.LayerNorm(num_hidden)
        self.node_emb = nn.Linear(rbf_num * 15 + 27, num_hidden)
        self.norm_node = nn.LayerNorm(num_hidden)

    def forward(self, xyz, mask):
        ca = xyz[:, :, 1]
        edge_index = self._distance(ca, mask)
        node_angle = self._node_angle(xyz, mask)
        node_dir, edge_dir = self._node_direct(xyz, edge_index)
        node_rbf = self._node_rbf(xyz)
        edge_rbf = self._edge_rbf(xyz, edge_index)
        edge_ori = self._edge_orientations(ca, edge_index)

        node = self.norm_node(self.node_emb(torch.cat([node_dir, node_angle, node_rbf], dim=-1)))
        edge = self.norm_edge(self.edge_emb(torch.cat([edge_dir, edge_ori, edge_rbf], dim=-1)))
        return node, edge, edge_index

    def _distance(self, X, mask, eps: float = 1e-6):
        mask_2d = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        d = mask_2d * torch.sqrt(torch.sum((torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)) ** 2, 3) + eps)
        d_max, _ = torch.max(d, -1, keepdim=True)
        d_adjust = d + (1.0 - mask_2d) * d_max
        _, e_idx = torch.topk(d_adjust, min(self.top_k, d_adjust.shape[-1]), dim=-1, largest=False)
        return e_idx

    def _quaternions(self, R):
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        rxx, ryy, rzz = diag.unbind(-1)
        magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([rxx - ryy - rzz, -rxx + ryy - rzz, -rxx - ryy + rzz], -1)))
        signs = torch.sign(torch.stack([R[:, :, :, 2, 1] - R[:, :, :, 1, 2], R[:, :, :, 0, 2] - R[:, :, :, 2, 0], R[:, :, :, 1, 0] - R[:, :, :, 0, 1]], -1))
        w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.0
        return F.normalize(torch.cat((signs * magnitudes, w), -1), dim=-1)

    def _edge_rbf(self, X, edge_index, D_min: float = 0.0, D_max: float = 20.0):
        k = edge_index.shape[-1]
        x_neigh = X.unsqueeze(2).expand(-1, -1, k, -1, -1).gather(1, edge_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 6, 3))
        d = torch.norm(x_neigh - X[:, :, 1].unsqueeze(2).unsqueeze(3), dim=-1)
        d_mu = torch.linspace(D_min, D_max, self.rbf_num, device=d.device).view([1, 1, 1, 1, -1])
        d_sigma = (D_max - D_min) / self.rbf_num
        return torch.exp(-((d.unsqueeze(-1).to(d.device) - d_mu) / d_sigma) ** 2).flatten(-2)

    def _node_rbf(self, X, D_min: float = 0.0, D_max: float = 20.0):
        d_mu = torch.linspace(D_min, D_max, self.rbf_num, device=X.device).view([1, -1])
        d_sigma = (D_max - D_min) / self.rbf_num
        rel = [[0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4], [1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5]]
        d = torch.norm(X[:, :, rel[0]] - X[:, :, rel[1]], dim=-1)
        return torch.exp(-((d.unsqueeze(-1) - d_mu) / d_sigma) ** 2).flatten(-2)

    def _node_angle(self, X, mask, eps: float = 1e-7):
        b = X.shape[0]
        x = torch.reshape(X[:, :, :3], [b, 3 * X.shape[1], 3])
        u = F.normalize(x[:, 1:] - x[:, :-1], dim=-1)
        u_2, u_1, u_0 = u[:, :-2], u[:, 1:-1], u[:, 2:]
        n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
        n_1 = F.normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)

        d_dih = F.pad(torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(torch.clamp(torch.sum(n_2 * n_1, -1), -1 + eps, 1 - eps)), [1, 2]).reshape([b, -1, 3])
        d_ang = F.pad(torch.acos(torch.clamp((u_2 * u_1).sum(-1), -1 + eps, 1 - eps)), [1, 2]).reshape([b, -1, 3])
        node_angles = torch.cat((torch.cat([torch.cos(d_dih), torch.sin(d_dih)], -1), torch.cat((torch.cos(d_ang), torch.sin(d_ang)), -1)), -1)
        for idx in range(node_angles.shape[0]):
            last_idx = int(mask[idx].sum().item()) - 1
            if 0 <= last_idx < node_angles.shape[1]:
                node_angles[idx, last_idx] = 0
        return node_angles

    def _node_direct(self, X, edge_index):
        a_n, a_ca, a_c = X[:, :, 0], X[:, :, 1], X[:, :, 2]
        u = F.normalize(a_n - a_ca, dim=-1)
        v = F.normalize(a_ca - a_c, dim=-1)
        b = F.normalize(u - v, dim=-1)
        n = F.normalize(torch.cross(u, v, dim=-1), dim=-1)
        local_frame = torch.stack([b, n, torch.cross(b, n, dim=-1)], dim=-1)

        node_direct = torch.matmul(F.normalize(X[:, :, [0, 2, 3, 4, 5]] - a_ca.unsqueeze(-2), dim=-1), local_frame).flatten(-2)
        k = edge_index.shape[-1]
        x_neigh = X.unsqueeze(2).expand(-1, -1, k, -1, -1).gather(1, edge_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 6, 3))
        edge_direction = torch.matmul(F.normalize(x_neigh - a_ca.unsqueeze(-2).unsqueeze(-2), dim=-1), local_frame.unsqueeze(2)).flatten(-2)
        return node_direct, edge_direction

    def _edge_orientations(self, X, E_idx, eps: float = 1e-6):
        u = F.normalize(X[:, 1:, :] - X[:, :-1, :], dim=-1)
        u_2, u_1 = u[:, :-2, :], u[:, 1:-1, :]
        n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
        o_1 = F.normalize(u_2 - u_1, dim=-1)
        o = F.pad(torch.stack((o_1, n_2, torch.cross(o_1, n_2, dim=-1)), 2).view(list(o_1.shape[:2]) + [9]), (0, 0, 1, 2), "constant", 0)
        o_neigh = gather_nodes(o, E_idx).view(list(E_idx.shape[:3]) + [3, 3])
        x_neigh = gather_nodes(X, E_idx)
        o = o.view(list(o.shape[:2]) + [3, 3])

        d_u = F.normalize(torch.matmul(o.unsqueeze(2), (x_neigh - X.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1), dim=-1)
        q = self._quaternions(torch.matmul(o.unsqueeze(2).transpose(-1, -2), o_neigh))
        return torch.cat((d_u, q), dim=-1)


class PLBSiteFusion(nn.Module):
    def __init__(
        self,
        rfeat_dim: int = 1024,
        ligand_dim: int = 64,
        hidden_dim: int = 256,
        heads: int = 4,
        augment_eps: float = 0.1,
        rbf_num: int = 16,
        top_k: int = 5,
        attn_drop: float = 0.2,
        dropout: float = 0.2,
        num_layers: int = 2,
        pose_dim: int = 80,
        rfeat_hidden_dim: int | None = None,
        rfeat_dropout: float = 0.0,
        conservation_dim: int = 8,
        conservation_alpha: float = 0.05,
        conservation_alpha_max: float = 0.1,
        conservation_dropout: float = 0.1,
        use_pose_geom: bool = True,
        use_pose_chem: bool = True,
    ):
        super().__init__()
        self.augment_eps = augment_eps
        self.pose_dim = int(pose_dim)
        self.use_pose_geom = bool(use_pose_geom)
        self.use_pose_chem = bool(use_pose_chem)
        self.use_pose = self.use_pose_geom or self.use_pose_chem
        self.pose_geom_dim = 6
        self.pose_chem_dim = 72
        self.pose_geom_flag_idx = self.pose_geom_dim + self.pose_chem_dim
        self.pose_chem_flag_idx = self.pose_geom_flag_idx + 1
        self.pose_geom_alpha = 1.0
        self.pose_chem_alpha = 0.1
        self.pose_dropout = 0.2
        self.pose_bias_last_n = 2
        self.pose_direct_beta = 0.05
        self.conservation_dim = int(conservation_dim)
        self.conservation_alpha_max = float(conservation_alpha_max)

        init_alpha = min(max(float(conservation_alpha), 1e-6), self.conservation_alpha_max - 1e-6)
        init_ratio = init_alpha / self.conservation_alpha_max
        init_logit = math.log(init_ratio / (1.0 - init_ratio))
        rfeat_hidden_dim = int(rfeat_hidden_dim or rfeat_dim // 2)

        self.in_mlp = LMlp(rfeat_dim, rfeat_hidden_dim, hidden_dim, dropout=rfeat_dropout)
        self.ligand_mlp = LMlp(ligand_dim, hidden_dim, hidden_dim, dropout=dropout)

        if self.use_pose:
            self.pose_bias_mlp = nn.Sequential(
                nn.LayerNorm(self.pose_dim, eps=1e-6),
                nn.Linear(self.pose_dim, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, 1),
            )
            self.pose_attn_gate = nn.Parameter(torch.tensor(-3.0))
            self.pose_geom_proj = nn.Sequential(
                nn.LayerNorm(self.pose_geom_dim + 1, eps=1e-6),
                nn.Linear(self.pose_geom_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim, eps=1e-6),
            )
            self.pose_chem_proj = nn.Sequential(
                nn.LayerNorm(self.pose_chem_dim + 1, eps=1e-6),
                nn.Linear(self.pose_chem_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim, eps=1e-6),
            )
            self.pose_out = nn.Sequential(
                nn.LayerNorm(self.pose_dim + hidden_dim, eps=1e-6),
                nn.Linear(self.pose_dim + hidden_dim, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, 1),
            )

        self.conservation_alpha_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        self.conservation_proj = nn.Sequential(
            nn.LayerNorm(self.conservation_dim, eps=1e-6),
            nn.Linear(self.conservation_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(conservation_dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.conservation_proj[-1].weight)
        nn.init.zeros_(self.conservation_proj[-1].bias)

        self.edge_feature = EdgeFeature(hidden_dim, rbf_num, top_k)
        self.f_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2, eps=1e-6),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim, eps=1e-6),
        )
        self.conv_layers = nn.ModuleList([
            GraphTransformer(hidden_dim, hidden_dim * 2, heads, attn_drop, dropout) for _ in range(num_layers)
        ])
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
        nn.init.zeros_(self.conservation_proj[-1].weight)
        nn.init.zeros_(self.conservation_proj[-1].bias)

    def conservation_alpha_value(self) -> torch.Tensor:
        return self.conservation_alpha_max * torch.sigmoid(self.conservation_alpha_logit)

    def _split_pose_sidecar(self, pose_feat: torch.Tensor):
        geom = pose_feat[..., : self.pose_geom_dim]
        chem = pose_feat[..., self.pose_geom_dim : self.pose_geom_dim + self.pose_chem_dim]
        geom_flag = pose_feat[..., self.pose_geom_flag_idx : self.pose_geom_flag_idx + 1]
        chem_flag = pose_feat[..., self.pose_chem_flag_idx : self.pose_chem_flag_idx + 1]
        return geom, chem, geom_flag, chem_flag

    def _make_pose_attn_bias(self, pose_feat, e_idx, mask):
        if pose_feat is None or not self.use_pose:
            return None
        geom, chem, geom_flag, chem_flag = self._split_pose_sidecar(pose_feat)
        if not self.use_pose_geom:
            geom, geom_flag = torch.zeros_like(geom), torch.zeros_like(geom_flag)
        if not self.use_pose_chem:
            chem, chem_flag = torch.zeros_like(chem), torch.zeros_like(chem_flag)
        pose_valid = ((geom_flag > 0.5) | (chem_flag > 0.5)).float()
        if mask is not None:
            pose_valid = pose_valid * mask.unsqueeze(-1).float()

        pose_score = torch.tanh(self.pose_bias_mlp(torch.cat([geom, chem, geom_flag, chem_flag], dim=-1))) * pose_valid
        pose_attn_bias = gather_nodes(pose_score, e_idx).squeeze(-1) * gather_nodes(pose_valid, e_idx).squeeze(-1)
        scale = torch.sigmoid(self.pose_attn_gate).to(device=pose_attn_bias.device, dtype=pose_attn_bias.dtype)
        return pose_attn_bias * scale

    def forward(self, rfeat, ligand, xyz, mask=None, pose_geom_feat=None, conservation_feat=None):
        if self.training and self.augment_eps > 0.0:
            xyz = xyz + torch.randn_like(xyz) * self.augment_eps
            rfeat = rfeat + torch.randn_like(rfeat) * self.augment_eps
            ligand = ligand + torch.randn_like(ligand) * self.augment_eps

        rfeat = self.in_mlp(rfeat)
        ligand = self.ligand_mlp(ligand.unsqueeze(1) if ligand.dim() == 2 else ligand)
        node, edge, e_idx = self.edge_feature(xyz, mask)
        node = self.f_mlp(torch.cat([rfeat, node], dim=-1))

        pose_direct_logit = None
        if pose_geom_feat is not None and self.use_pose:
            if self.training and self.pose_dropout > 0.0:
                keep = torch.rand(pose_geom_feat.shape[0], 1, 1, device=pose_geom_feat.device) >= self.pose_dropout
                pose_geom_feat = pose_geom_feat * keep.to(dtype=pose_geom_feat.dtype)

            geom, chem, geom_flag, chem_flag = self._split_pose_sidecar(pose_geom_feat)
            if not self.use_pose_geom:
                geom, geom_flag = torch.zeros_like(geom), torch.zeros_like(geom_flag)
            if not self.use_pose_chem:
                chem, chem_flag = torch.zeros_like(chem), torch.zeros_like(chem_flag)
            if mask is not None:
                m = mask.unsqueeze(-1).float()
                geom_flag, chem_flag = geom_flag * m, chem_flag * m
            geom, chem = geom * geom_flag, chem * chem_flag
            pose_geom_feat = torch.cat([geom, chem, geom_flag, chem_flag], dim=-1)

            geom_h = self.pose_geom_proj(torch.cat([geom, geom_flag], dim=-1)) * geom_flag
            chem_h = self.pose_chem_proj(torch.cat([chem, chem_flag], dim=-1)) * chem_flag
            node = node + self.pose_geom_alpha * geom_h + self.pose_chem_alpha * chem_h

            lig_ctx = ligand.mean(dim=1).unsqueeze(1).expand(-1, pose_geom_feat.shape[1], -1)
            pose_direct_logit = self.pose_out(torch.cat([pose_geom_feat, lig_ctx], dim=-1)).squeeze(-1)
            pose_direct_logit = pose_direct_logit * ((geom_flag.squeeze(-1) > 0.5) | (chem_flag.squeeze(-1) > 0.5)).float()

        if conservation_feat is None:
            raise ValueError("conservation_feat is required by PLB-SiteFusion.")
        cons_h = self.conservation_proj(conservation_feat)
        if mask is not None:
            cons_h = cons_h * mask.unsqueeze(-1).float()
        node = node + self.conservation_alpha_value() * cons_h

        mask_attend = mask.unsqueeze(-1) * gather_nodes(mask.unsqueeze(-1), e_idx).squeeze(-1)
        pose_attn_bias = self._make_pose_attn_bias(pose_geom_feat, e_idx, mask)
        bias_start = max(0, len(self.conv_layers) - self.pose_bias_last_n) if self.pose_bias_last_n > 0 else len(self.conv_layers) + 1

        for layer_idx, layer in enumerate(self.conv_layers):
            layer_bias = pose_attn_bias if (pose_attn_bias is not None and layer_idx >= bias_start) else None
            node, edge, ligand = layer(node, edge, e_idx, ligand, mask, mask_attend, pose_attn_bias=layer_bias, pose_attn_beta=1.0)

        out = self.out_mlp(node).squeeze(-1)
        if pose_direct_logit is not None and self.pose_direct_beta != 0.0:
            out = out + self.pose_direct_beta * pose_direct_logit
        return out
