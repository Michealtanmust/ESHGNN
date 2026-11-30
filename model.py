# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class LIFLayer(nn.Module):
    """Differentiable soft-spike LIF (Eq. 10-12)."""

    def __init__(self, cfg=Config):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("tau_base", torch.tensor(cfg.TAU_BASE))
        self.register_buffer("theta0", torch.tensor(cfg.THETA0))

    def forward(self, V, I_ext, W_spike, S_in, sigma_t, vix_t):
        tau_m = self.tau_base * torch.exp(-self.cfg.GAMMA * sigma_t)
        tau_m = torch.clamp(tau_m, min=0.5, max=10.0)
        theta_high = self.theta0 * (
            1.0 + self.cfg.RHO * vix_t /
            (torch.sqrt(torch.tensor(1.0, device=vix_t.device)) + 1e-6)
        )
        theta_low = 0.5 * theta_high

        neighbor_input = torch.matmul(W_spike, S_in)
        dV = -(V - self.cfg.V_REST) / tau_m + neighbor_input + I_ext
        V_next = V + self.cfg.DT * dV

        temp = 0.1
        s_high = torch.sigmoid((V_next - theta_high) / temp)
        s_mid = torch.sigmoid((V_next - theta_low) / temp) - s_high
        s_mid = torch.clamp(s_mid, min=0.0)
        S = 2.0 * s_high + 1.0 * s_mid

        reset = s_high * theta_high + s_mid * theta_low
        V_next = V_next - reset
        return V_next, S, theta_high


class StateAdaptiveGCN(nn.Module):
    """State-adaptive graph convolution (Eq. 15-16), sparse-edge implementation."""

    def __init__(self, in_dim, out_dim, cfg=Config):
        super().__init__()
        self.cfg = cfg
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.W_send = nn.Linear(1, out_dim)
        self.W_recv = nn.Linear(1, out_dim)
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_dim * 2 + 3 + out_dim * 2, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.Softplus(),
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(cfg.DROPOUT)

    def forward(self, h, edge_index, edge_weight, lam, zeta, market_state):
        N = h.shape[0]
        device = h.device

        if edge_index.shape[1] == 0:
            out = self.W(h)
            out = self.norm(out)
            return self.dropout(F.relu(out))

        src, dst = edge_index[0], edge_index[1]
        h_j = h[src]
        h_i = h[dst]

        z_rep = market_state.unsqueeze(0).expand(h_j.shape[0], -1)
        send_proj = self.W_send(zeta[src].unsqueeze(-1))
        recv_proj = self.W_recv(zeta[dst].unsqueeze(-1))

        msg_input = torch.cat([h_j, h_i, z_rep, send_proj, recv_proj], dim=-1)
        m = self.msg_mlp(msg_input)

        w = edge_weight
        denom = torch.zeros(N, device=device).index_add_(0, dst, w) + 1e-6
        alpha = w / denom[dst]

        agg = torch.zeros(N, m.shape[-1], device=device)
        agg.index_add_(0, dst, m * alpha.unsqueeze(-1))

        agg = agg * lam
        out = self.W(h) + agg
        out = self.norm(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out


def dense_adj_to_sparse(adj):
    idx = torch.nonzero(adj > 0, as_tuple=False)
    if idx.numel() == 0:
        return (torch.zeros((2, 0), dtype=torch.long, device=adj.device),
                torch.zeros((0,), dtype=torch.float, device=adj.device))
    edge_index = idx.t().contiguous()
    edge_weight = adj[idx[:, 0], idx[:, 1]]
    return edge_index, edge_weight


class ESHGNM(nn.Module):
    def __init__(self, tech_dim, factor_dim, cfg=Config):
        super().__init__()
        self.cfg = cfg
        in_dim = tech_dim + factor_dim

        self.input_proj = nn.Linear(in_dim, cfg.HIDDEN_DIM)
        self.gcn_fund = StateAdaptiveGCN(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM, cfg)
        self.gcn_risk = StateAdaptiveGCN(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM, cfg)
        self.gcn_sent = StateAdaptiveGCN(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM, cfg)

        self.lambda_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )
        self.lif = LIFLayer(cfg)

        self.gru = nn.GRU(
            input_size=cfg.HIDDEN_DIM,
            hidden_size=cfg.GRU_HIDDEN,
            num_layers=1,
            batch_first=True,
        )
        self.reg_head = nn.Linear(cfg.GRU_HIDDEN, 1)
        self.aux_head = nn.Linear(cfg.GRU_HIDDEN + factor_dim, 1)
        self.dropout = nn.Dropout(cfg.DROPOUT)

    def _build_spike_matrix_sparse(self, adj_list, edge_list, lam, zeta, N):
        device = zeta.device
        all_ei, all_w = [], []
        for k, (A, (ei, ew)) in enumerate(zip(adj_list, edge_list)):
            if ei.shape[1] == 0:
                continue
            center = A.sum(dim=1) + 1e-6
            center = center / center.sum()
            mod = center * (1.0 + zeta)
            mod = mod / (mod.sum() + 1e-6)
            w = lam[k] * ew * mod[ei[1]]
            all_ei.append(ei)
            all_w.append(w)
        if len(all_ei) == 0:
            return torch.zeros(N, N, device=device)
        ei = torch.cat(all_ei, dim=1)
        w = torch.cat(all_w, dim=0)
        W = torch.zeros(N, N, device=device)
        W.index_put_((ei[0], ei[1]), w, accumulate=True)
        return W

    def forward(self, batch, mc_dropout=False):
        x_seq = batch["x_seq"]          # (N, T, tech_dim)
        f_cur = batch["f_cur"]          # (N, factor_dim)
        adj_fund = batch["adj_fund"]
        adj_risk = batch["adj_risk"]
        adj_sent = batch["adj_sent"]
        mkt = batch["market_state"]

        device = x_seq.device
        N, T, _ = x_seq.shape

        V = torch.zeros(N, device=device)
        S_prev = torch.zeros(N, device=device)
        zeta_acc = torch.zeros(N, device=device)

        lam_logits = self.lambda_net(mkt.unsqueeze(0)).squeeze(0)
        lam = torch.softmax(lam_logits, dim=0)

        def norm_adj(A):
            d = A.sum(dim=1, keepdim=True) + 1e-6
            return A / d

        adj_f = norm_adj(adj_fund)
        adj_r = norm_adj(adj_risk)
        adj_s = norm_adj(adj_sent)
        adj_list = [adj_f, adj_r, adj_s]

        edge_f = dense_adj_to_sparse(adj_f)
        edge_r = dense_adj_to_sparse(adj_r)
        edge_s = dense_adj_to_sparse(adj_s)
        edge_list = [edge_f, edge_r, edge_s]

        h = None
        for t in range(T):
            x_t = torch.cat([x_seq[:, t, :], f_cur], dim=-1)  # (N, tech+factor)
            h_t = F.relu(self.input_proj(x_t))

            sigma_t = mkt[0]
            vix_t = mkt[0]
            W_spike = self._build_spike_matrix_sparse(
                adj_list, edge_list, lam, zeta_acc, N
            )
            I_ext = x_t.mean(dim=-1) * 0.1
            V, S, _ = self.lif(V, I_ext, W_spike, S_prev, sigma_t, vix_t)
            S_prev = S
            zeta_acc = 0.9 * zeta_acc + 0.1 * S

            h_f = self.gcn_fund(h_t, edge_f[0], edge_f[1], lam[0], zeta_acc, mkt)
            h_r = self.gcn_risk(h_t, edge_r[0], edge_r[1], lam[1], zeta_acc, mkt)
            h_s = self.gcn_sent(h_t, edge_s[0], edge_s[1], lam[2], zeta_acc, mkt)
            h_t = h_f + h_r + h_s
            h = h_t

        h_seq = h.unsqueeze(1)
        gru_out, _ = self.gru(h_seq)
        h_final = gru_out[:, -1, :]
        if mc_dropout:
            h_final = self.dropout(h_final)

        pred = self.reg_head(h_final).squeeze(-1)
        aux_input = torch.cat([h_final, f_cur], dim=-1)
        alpha = self.aux_head(aux_input).squeeze(-1)

        return pred, alpha, lam


class SimpleGCN(nn.Module):
    def __init__(self, tech_dim, factor_dim, cfg=Config):
        super().__init__()
        in_dim = tech_dim + factor_dim
        self.proj = nn.Linear(in_dim, cfg.HIDDEN_DIM)
        self.gcn = nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM)
        self.gru = nn.GRU(cfg.HIDDEN_DIM, cfg.GRU_HIDDEN, batch_first=True)
        self.head = nn.Linear(cfg.GRU_HIDDEN, 1)

    def forward(self, batch, mc_dropout=False):
        x_seq = batch["x_seq"]
        f_cur = batch["f_cur"]
        A = batch["adj_fund"]
        d = A.sum(dim=1, keepdim=True) + 1e-6
        A_n = A / d
        N, T, _ = x_seq.shape
        h = None
        for t in range(T):
            x = torch.cat([x_seq[:, t, :], f_cur], dim=-1)
            h_t = F.relu(self.proj(x))
            h_t = F.relu(self.gcn(A_n @ h_t))
            h = h_t
        out, _ = self.gru(h.unsqueeze(1))
        pred = self.head(out[:, -1, :]).squeeze(-1)
        return pred, torch.zeros_like(pred), torch.zeros(3, device=pred.device)