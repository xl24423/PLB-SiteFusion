import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from .conv_util import *
from .config import *

def setALlSeed(SEED):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


class EdgeFeature(nn.Module):
    def __init__(self, num_hidden=64, rbf_num=16, top_k=5, D_max=20.):
        super(EdgeFeature, self).__init__()
        self.top_k = top_k
        self.rbf_num = rbf_num
        self.D_max = D_max
        self.edge_emb = nn.Linear(rbf_num * 6 + 25, num_hidden)
        self.norm_edge = nn.LayerNorm(num_hidden)
        self.node_emb = nn.Linear(rbf_num * 15 + 27, num_hidden)
        self.norm_node = nn.LayerNorm(num_hidden)

    def forward(self, xyz, mask):
        CaX = xyz[:, :, 1]
        edge_index = self._distance(CaX, mask)
        node_angle = self._node_angle(xyz, mask)
        node_dir, edge_dir = self._node_direct(xyz, edge_index)
        node_rbf = self._node_rbf(xyz)

        geo_node_feat = torch.cat([node_dir, node_angle, node_rbf], dim=-1)
        edge_rbf = self._edge_rbf(xyz, edge_index)
        edge_ori = self._edge_orientations(CaX, edge_index)
        geo_edge_feat = torch.cat([edge_dir, edge_ori, edge_rbf], dim=-1)

        node = self.norm_node(self.node_emb(geo_node_feat))
        edge = self.norm_edge(self.edge_emb(geo_edge_feat))
        return node, edge, edge_index

    def _distance(self, X, mask, eps=1E-6):
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1. - mask_2D) * D_max
        k = min(self.top_k, D_adjust.shape[-1])
        _, E_idx = torch.topk(D_adjust, k, dim=-1, largest=False)
        return E_idx

    def _quaternions(self, R):
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        Rxx, Ryy, Rzz = diag.unbind(-1)
        magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([
            Rxx - Ryy - Rzz,
            -Rxx + Ryy - Rzz,
            -Rxx - Ryy + Rzz,
        ], -1)))

        def _R(i, j):
            return R[:, :, :, i, j]

        signs = torch.sign(torch.stack([
            _R(2, 1) - _R(1, 2),
            _R(0, 2) - _R(2, 0),
            _R(1, 0) - _R(0, 1),
        ], -1))
        xyz = signs * magnitudes
        w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.
        Q = torch.cat((xyz, w), -1)
        Q = F.normalize(Q, dim=-1)
        return Q

    def _edge_rbf(self, X, edge_index, D_min=0., D_max=20.):
        D_count = self.rbf_num
        K = edge_index.shape[-1]
        X_expand = X.unsqueeze(2).expand(-1, -1, K, -1, -1)
        X_neigh = X_expand.gather(1, edge_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 6, 3))
        CaX = X[:, :, 1]
        D = torch.norm(X_neigh - CaX.unsqueeze(2).unsqueeze(3), dim=-1)

        D_mu = torch.linspace(D_min, D_max, D_count, device=D.device)
        D_mu = D_mu.view([1, 1, 1, 1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1).to(D.device)
        RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
        RBF = RBF.flatten(-2)
        return RBF

    def _node_rbf(self, X, D_min=0., D_max=20.):
        D_count = self.rbf_num
        D_mu = torch.linspace(D_min, D_max, D_count, device=X.device)
        D_mu = D_mu.view([1, -1])
        D_sigma = (D_max - D_min) / D_count
        rel_list = [[0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4],
                    [1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5]]
        D = torch.norm(X[:, :, rel_list[0]] - X[:, :, rel_list[1]], dim=-1)
        D_expand = torch.unsqueeze(D, -1)
        D_out = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2).flatten(-2)
        return D_out

    def _node_angle(self, X, mask, eps=1e-7):
        B = X.shape[0]
        X = torch.reshape(X[:, :, :3], [B, 3 * X.shape[1], 3])
        dX = X[:, 1:] - X[:, :-1]
        U = F.normalize(dX, dim=-1)
        u_2 = U[:, :-2]
        u_1 = U[:, 1:-1]
        u_0 = U[:, 2:]

        n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
        n_1 = F.normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)

        cosD = torch.sum(n_2 * n_1, -1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)
        D = F.pad(D, [1, 2])
        D = torch.reshape(D, [B, -1, 3])
        dihedral = torch.cat([torch.cos(D), torch.sin(D)], -1)

        cosD = (u_2 * u_1).sum(-1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        D = torch.acos(cosD)
        D = F.pad(D, [1, 2])
        D = torch.reshape(D, [B, -1, 3])
        bond_angles = torch.cat((torch.cos(D), torch.sin(D)), -1)
        node_angles = torch.cat((dihedral, bond_angles), -1)

        for idx in range(node_angles.shape[0]):
            last_idx = int(mask[idx].sum().item()) - 1
            if 0 <= last_idx < node_angles.shape[1]:
                node_angles[idx, last_idx] = 0
        return node_angles

    def _node_direct(self, X, edge_index):
        A_n = X[:, :, 0]
        A_ca = X[:, :, 1]
        A_c = X[:, :, 2]
        u = F.normalize(A_n - A_ca, dim=-1)
        v = F.normalize(A_ca - A_c, dim=-1)
        b = F.normalize(u - v, dim=-1)
        n = F.normalize(torch.cross(u, v, dim=-1), dim=-1)
        local_frame = torch.stack([b, n, torch.cross(b, n, dim=-1)], dim=-1)
        t = F.normalize(X[:, :, [0, 2, 3, 4, 5]] - A_ca.unsqueeze(-2), dim=-1)
        node_direct = torch.matmul(t, local_frame).flatten(-2)

        k = edge_index.shape[-1]
        X_expand = X.unsqueeze(2).expand(-1, -1, k, -1, -1)
        X_neigh = X_expand.gather(1, edge_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 6, 3))
        t = F.normalize(X_neigh - A_ca.unsqueeze(-2).unsqueeze(-2), dim=-1)
        edge_direction = torch.matmul(t, local_frame.unsqueeze(2)).flatten(-2)
        return node_direct, edge_direction

    def _edge_orientations(self, X, E_idx, eps=1e-6):
        dX = X[:, 1:, :] - X[:, :-1, :]
        U = F.normalize(dX, dim=-1)
        u_2 = U[:, :-2, :]
        u_1 = U[:, 1:-1, :]
        n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
        o_1 = F.normalize(u_2 - u_1, dim=-1)
        O = torch.stack((o_1, n_2, torch.cross(o_1, n_2, dim=-1)), 2)
        O = O.view(list(O.shape[:2]) + [9])
        O = F.pad(O, (0, 0, 1, 2), 'constant', 0)

        O_neighbors = Func.gather_nodes(O, E_idx)
        X_neighbors = Func.gather_nodes(X, E_idx)
        O = O.view(list(O.shape[:2]) + [3, 3])
        O_neighbors = O_neighbors.view(list(O_neighbors.shape[:3]) + [3, 3])

        dX = X_neighbors - X.unsqueeze(-2)
        dU = torch.matmul(O.unsqueeze(2), dX.unsqueeze(-1)).squeeze(-1)
        dU = F.normalize(dU, dim=-1)
        R = torch.matmul(O.unsqueeze(2).transpose(-1, -2), O_neighbors)
        Q = self._quaternions(R)
        O_features = torch.cat((dU, Q), dim=-1)
        return O_features


class PLBSiteFusion(nn.Module):
    def __init__(
        self,
        rfeat_dim=1024,
        ligand_dim=64,
        hidden_dim=256,
        heads=4,
        augment_eps=0.1,
        rbf_num=16,
        top_k=5,
        attn_drop=0.2,
        dropout=0.2,
        num_layers=2,
        pose_dim=80,
        rfeat_hidden_dim=None,
        rfeat_dropout=0.0,
        conservation_dim=8,
        conservation_alpha=0.05,
        conservation_alpha_max=0.1,
        conservation_dropout=0.1,
        use_pose_geom=True,
        use_pose_chem=True,
    ):
        super(PLBSiteFusion, self).__init__()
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

            pose_out_dim = self.pose_dim + hidden_dim
            self.pose_out = nn.Sequential(
                nn.LayerNorm(pose_out_dim, eps=1e-6),
                nn.Linear(pose_out_dim, hidden_dim // 4),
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
            GraphTransformer(hidden_dim, hidden_dim * 2, heads, attn_drop, dropout)
            for _ in range(num_layers)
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

    def conservation_alpha_value(self):
        return self.conservation_alpha_max * torch.sigmoid(self.conservation_alpha_logit)

    def _split_pose_sidecar(self, pose_feat):
        geom = pose_feat[..., :self.pose_geom_dim]
        chem = pose_feat[..., self.pose_geom_dim:self.pose_geom_dim + self.pose_chem_dim]
        geom_flag = pose_feat[..., self.pose_geom_flag_idx:self.pose_geom_flag_idx + 1]
        chem_flag = pose_feat[..., self.pose_chem_flag_idx:self.pose_chem_flag_idx + 1]
        return geom, chem, geom_flag, chem_flag

    def _make_pose_attn_bias(self, pose_feat, e_idx, mask):
        if pose_feat is None or not self.use_pose:
            return None

        geom, chem, geom_flag, chem_flag = self._split_pose_sidecar(pose_feat)
        if not self.use_pose_geom:
            geom = torch.zeros_like(geom)
            geom_flag = torch.zeros_like(geom_flag)
        if not self.use_pose_chem:
            chem = torch.zeros_like(chem)
            chem_flag = torch.zeros_like(chem_flag)
        pose_valid = ((geom_flag > 0.5) | (chem_flag > 0.5)).float()
        if mask is not None:
            pose_valid = pose_valid * mask.unsqueeze(-1).float()

        pose_feat = torch.cat([geom, chem, geom_flag, chem_flag], dim=-1)
        pose_score = torch.tanh(self.pose_bias_mlp(pose_feat))
        pose_score = pose_score * pose_valid

        pose_attn_bias = Func.gather_nodes(pose_score, e_idx).squeeze(-1)
        neigh_valid = Func.gather_nodes(pose_valid, e_idx).squeeze(-1)
        pose_attn_bias = pose_attn_bias * neigh_valid

        scale = torch.sigmoid(self.pose_attn_gate).to(
            device=pose_attn_bias.device,
            dtype=pose_attn_bias.dtype,
        )
        return pose_attn_bias * scale


    def _ligand_context(self, ligand, ligand_mask=None):
        if ligand.dim() == 2:
            return ligand
        if ligand_mask is None:
            return ligand.mean(dim=1)
        mask = ligand_mask.unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (ligand * mask).sum(dim=1) / denom

    def _expand_ligand_context(self, ligand, n_res, ligand_mask=None):
        lig_ctx = self._ligand_context(ligand, ligand_mask)
        return lig_ctx.unsqueeze(1).expand(-1, n_res, -1)

    def _encode_ligand_global(self, ligand):
        if ligand.dim() == 2:
            ligand = ligand.unsqueeze(1)
        return self.ligand_mlp(ligand)

    def forward(
        self,
        rfeat,
        ligand,
        xyz,
        mask=None,
        pose_geom_feat=None,
        conservation_feat=None,
    ):
        if self.training and self.augment_eps > 0.:
            xyz = xyz + torch.randn_like(xyz) * self.augment_eps
            rfeat = rfeat + torch.randn_like(rfeat) * self.augment_eps
            ligand = ligand + torch.randn_like(ligand) * self.augment_eps

        rfeat = self.in_mlp(rfeat)
        ligand = self._encode_ligand_global(ligand)
        ligand_mask = None

        node, edge, e_idx = self.edge_feature(xyz, mask)
        node = torch.cat([rfeat, node], dim=-1)
        node = self.f_mlp(node)

        pose_direct_logit = None
        if pose_geom_feat is not None and self.use_pose:
            if self.training and self.pose_dropout > 0.0:
                keep = torch.rand(
                    pose_geom_feat.shape[0],
                    1,
                    1,
                    device=pose_geom_feat.device,
                ) >= self.pose_dropout
                pose_geom_feat = pose_geom_feat * keep.to(dtype=pose_geom_feat.dtype)

            geom_feat, chem_feat, geom_flag, chem_flag = self._split_pose_sidecar(pose_geom_feat)
            if not self.use_pose_geom:
                geom_feat = torch.zeros_like(geom_feat)
                geom_flag = torch.zeros_like(geom_flag)
            if not self.use_pose_chem:
                chem_feat = torch.zeros_like(chem_feat)
                chem_flag = torch.zeros_like(chem_flag)
            if mask is not None:
                m = mask.unsqueeze(-1).float()
                geom_flag = geom_flag * m
                chem_flag = chem_flag * m

            geom_feat = geom_feat * geom_flag
            chem_feat = chem_feat * chem_flag
            pose_geom_feat = torch.cat([geom_feat, chem_feat, geom_flag, chem_flag], dim=-1)

            geom_input = torch.cat([geom_feat, geom_flag], dim=-1)
            chem_input = torch.cat([chem_feat, chem_flag], dim=-1)

            geom_h = self.pose_geom_proj(geom_input) * geom_flag
            chem_h = self.pose_chem_proj(chem_input) * chem_flag
            node = node + self.pose_geom_alpha * geom_h + self.pose_chem_alpha * chem_h

            lig_ctx = self._expand_ligand_context(ligand, pose_geom_feat.shape[1], ligand_mask)
            pose_out_input = torch.cat([pose_geom_feat, lig_ctx], dim=-1)
            pose_direct_logit = self.pose_out(pose_out_input).squeeze(-1)
            pose_direct_logit = pose_direct_logit * ((geom_flag.squeeze(-1) > 0.5) | (chem_flag.squeeze(-1) > 0.5)).float()

        if conservation_feat is None:
            raise ValueError("conservation_feat is required by PLB-SiteFusion.")
        cons_h = self.conservation_proj(conservation_feat)
        if mask is not None:
            cons_h = cons_h * mask.unsqueeze(-1).float()
        cons_alpha = self.conservation_alpha_value()
        node = node + cons_alpha * cons_h

        mask_attend = Func.gather_nodes(mask.unsqueeze(-1), e_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend

        pose_attn_bias = self._make_pose_attn_bias(
            pose_feat=pose_geom_feat,
            e_idx=e_idx,
            mask=mask,
        )

        n_layers = len(self.conv_layers)
        if self.pose_bias_last_n <= 0:
            pose_bias_start_layer = n_layers + 1
        else:
            pose_bias_start_layer = max(0, n_layers - self.pose_bias_last_n)

        for layer_idx, layer in enumerate(self.conv_layers):
            layer_pose_bias = pose_attn_bias if (
                pose_attn_bias is not None and layer_idx >= pose_bias_start_layer
            ) else None
            node, edge, ligand = layer(
                node,
                edge,
                e_idx,
                ligand,
                mask,
                mask_attend,
                ligand_mask=ligand_mask,
                pose_attn_bias=layer_pose_bias,
                pose_attn_beta=1.0,
            )

        out = self.out_mlp(node)
        out = out.squeeze(-1)
        if pose_direct_logit is not None and self.pose_direct_beta != 0.0:
            out = out + self.pose_direct_beta * pose_direct_logit

        return out
