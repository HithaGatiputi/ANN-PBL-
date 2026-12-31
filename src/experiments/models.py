"""RC-DGNN with extra ablation switches, and the additional neural baselines.

The additional baselines (GRU, TCN, Transformer, iTransformer, GATv2+LSTM, MTGNN) receive every input
RC-DGNN receives, reaction signatures included, so differences reflect architecture, not information.
MTGNN and iTransformer are compact re-implementations sized like the other models, not the authors' code.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models import RCDGNN, RCDGNNConfig

N, F_MKT, R, E, M = 5, 12, 7, 44, 4
START = 24


class RCDGNNX(RCDGNN):
    """RCDGNN plus switches the original config lacks. With all defaults it is identical to RCDGNN."""

    def __init__(self, config: RCDGNNConfig, *, reaction_in_nodes=True, gold_residual=True, reaction_pool=True,
                 plain_gat=False, self_loop: float = 0.5, adjacency: Tensor | None = None, n_out: int = 1):
        super().__init__(config)
        self.reaction_in_nodes, self.gold_residual, self.reaction_pool = reaction_in_nodes, gold_residual, reaction_pool
        self.plain_gat, self.n_out, self.self_loop = plain_gat, n_out, self_loop
        self.register_buffer("fixed_adj", adjacency)            # [N,N], or None
        if n_out > 1:
            self.predictor[-1] = nn.Linear(config.lstm_dim, n_out)

    def forward(self, batch, *, return_graph=False, adjacency_hook=None):
        cfg, x, obs = self.config, batch["X_market"], batch["bar_observed"]
        if self.training and cfg.input_noise_std > 0:
            x = x + torch.randn_like(x) * cfg.input_noise_std * obs.unsqueeze(-1).to(x.dtype)
        if cfg.use_bar_observed:
            x = torch.cat((x, obs.unsqueeze(-1).to(x.dtype)), -1)
        market = nodes = self.market_encoder(x)
        if self.reaction_encoder is not None:
            ok = batch["reaction_mask"]
            enc = self.reaction_encoder(torch.cat((batch["X_reaction"].masked_fill(~ok, 0), ok.to(x.dtype)), -1))
            nodes = torch.cat((market, enc.masked_fill(~ok.any(-1, keepdim=True), 0)), -1)
        event = None
        if self.event_encoder is not None:
            em = batch["event_mask"].unsqueeze(-1)
            ev = batch["X_event"] if cfg.use_event_embeddings else batch["X_event"][..., 32:]
            event = self.event_encoder(ev.masked_fill(~em, 0)).masked_fill(~em, 0)
        if self.fixed_adj is not None:
            adj = self.fixed_adj.expand(*nodes.shape[:2], N, N)
        elif "adjacency" in batch:                              # per-sample, per-bar precomputed graph
            adj = batch["adjacency"]
        else:
            adj = self.edge_generator(self.edge_dropout(nodes if cfg.condition_edges_on_reaction else market), event)
            if self.self_loop != 0.5:                           # generator returns (softmax + I) / 2; reweight the two parts
                eye = torch.eye(N, dtype=adj.dtype)
                adj = self.self_loop * eye + (1 - self.self_loop) * (2 * adj - eye).clamp_min(0)
        if adjacency_hook is not None:
            adj = adjacency_hook(adj)
        gat_nodes = nodes
        if not self.reaction_in_nodes and self.reaction_encoder is not None:
            gat_nodes = torch.cat((market, torch.zeros_like(nodes[..., market.shape[-1]:])), -1)
        g = self.gat(gat_nodes, torch.full_like(adj, 1 / N) if self.plain_gat else adj)
        out, (h, _) = self.temporal(self.readout(g.flatten(-2)))
        ctx = [h[-1]]
        if cfg.temporal_pool == "last_and_reaction_mean":
            pool, gold = out[:, START:].mean(1), g[:, -1, 0]
            ctx += [pool if self.reaction_pool else torch.zeros_like(pool), gold if self.gold_residual else torch.zeros_like(gold)]
        ctx.append(batch["X_macro"])
        if event is not None:
            ctx.append(event[:, -1])
        y = self.predictor(torch.cat(ctx, -1))
        y = y.squeeze(-1) if self.n_out == 1 else y
        return (y, adj) if return_graph else y


def node_inputs(b):
    ok = b["reaction_mask"]
    return torch.cat((b["X_market"], b["bar_observed"].unsqueeze(-1).float(), b["X_reaction"].masked_fill(~ok, 0), ok.float()), -1)


def event_inputs(b):
    return b["X_event"].masked_fill(~b["event_mask"].unsqueeze(-1), 0)


NODE_IN = F_MKT + 1 + 2 * R                                      # 27
FLAT_IN = N * NODE_IN + E


def flat_inputs(b):
    return torch.cat((node_inputs(b).flatten(-2), event_inputs(b)), -1)


class Head(nn.Module):
    """Shared prediction head: representation, macro values and the cutoff event vector."""

    def __init__(self, d, drop):
        super().__init__()
        self.ev = nn.Sequential(nn.Linear(E, 16), nn.GELU())
        self.net = nn.Sequential(nn.LayerNorm(d + M + 16), nn.Linear(d + M + 16, 32), nn.GELU(), nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, h, b):
        return self.net(torch.cat((h, b["X_macro"], self.ev(event_inputs(b)[:, -1])), -1)).squeeze(-1)


class GRUNet(nn.Module):
    def __init__(self, T, drop, d=48):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(FLAT_IN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.rnn, self.head = nn.GRU(d, d, batch_first=True), Head(d, drop)

    def forward(self, b):
        return self.head(self.rnn(self.inp(flat_inputs(b)))[1][-1], b)


class TCN(nn.Module):
    def __init__(self, T, drop, d=48):
        super().__init__()
        self.inp = nn.Linear(FLAT_IN, d)
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=2 ** i) for i in range(4))
        self.drop, self.head = nn.Dropout(drop), Head(d, drop)

    def forward(self, b):
        x = self.inp(flat_inputs(b)).transpose(1, 2)
        for c in self.convs:
            x = x + self.drop(F.gelu(c(F.pad(x, (2 * c.dilation[0], 0)))))
        return self.head(x[..., -1], b)


def encoder(d, drop, layers=2):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, drop, "gelu", batch_first=True, norm_first=True),
                                 layers, enable_nested_tensor=False)


class TransformerNet(nn.Module):
    def __init__(self, T, drop, d=48):
        super().__init__()
        self.inp, self.pos = nn.Linear(FLAT_IN, d), nn.Parameter(torch.randn(T, d) * 0.02)
        self.enc, self.head = encoder(d, drop), Head(d, drop)

    def forward(self, b):
        return self.head(self.enc(self.inp(flat_inputs(b)) + self.pos).mean(1), b)


class ITransformer(nn.Module):
    """Inverted transformer: each input series is one token, attention runs across series."""

    def __init__(self, T, drop, d=48):
        super().__init__()
        self.inp, self.var = nn.Linear(T, d), nn.Parameter(torch.randn(FLAT_IN, d) * 0.02)
        self.enc, self.head = encoder(d, drop), Head(d, drop)

    def forward(self, b):
        return self.head(self.enc(self.inp(flat_inputs(b).transpose(1, 2)) + self.var).mean(1), b)


class GATv2LSTM(nn.Module):
    """Fully connected GATv2 per bar, then an LSTM. No reaction-conditioned edge prior."""

    def __init__(self, T, drop, d=32, heads=4):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.inp = nn.Sequential(nn.Linear(NODE_IN, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.src, self.dst = nn.Linear(d, d), nn.Linear(d, d)
        self.att = nn.Parameter(torch.empty(heads, self.dh)); nn.init.xavier_uniform_(self.att)
        self.drop = nn.Dropout(drop)
        self.read = nn.Sequential(nn.Linear(N * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.rnn, self.head = nn.LSTM(d, 48, batch_first=True), Head(48, drop)

    def forward(self, b):
        x = self.inp(node_inputs(b))
        s, t = (f(x).unflatten(-1, (self.h, self.dh)) for f in (self.src, self.dst))
        a = torch.einsum("btijhd,hd->btijh", F.leaky_relu(t.unsqueeze(3) + s.unsqueeze(2), 0.2), self.att).softmax(3)
        g = F.elu(torch.einsum("btijh,btjhd->btihd", self.drop(a), s).flatten(-2)) + x
        return self.head(self.rnn(self.read(g.flatten(-2)))[1][0][-1], b)


class MTGNN(nn.Module):
    """Compact MTGNN: learned directed graph, mix-hop propagation, dilated inception convolutions."""

    def __init__(self, T, drop, d=32, k=3):
        super().__init__()
        self.e1, self.e2 = nn.Parameter(torch.randn(N, 16)), nn.Parameter(torch.randn(N, 16))
        self.k, self.inp = k, nn.Linear(NODE_IN, d)
        mk = lambda dil: nn.ModuleList(nn.Conv1d(d, d // 2, ks, dilation=dil) for ks in (2, 6))
        self.filt, self.gate = nn.ModuleList(mk(x) for x in (1, 2)), nn.ModuleList(mk(x) for x in (1, 2))
        self.mix = nn.ModuleList(nn.Linear(3 * d, d) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.drop, self.head = nn.Dropout(drop), Head(N * d, drop)

    def graph(self):
        a = torch.relu(torch.tanh(3 * (self.e1 @ self.e2.T - self.e2 @ self.e1.T)))
        keep = torch.zeros_like(a).scatter_(1, a.topk(self.k, 1).indices, 1.0)
        a = a * keep + torch.eye(N)
        return a / a.sum(1, keepdim=True)

    def forward(self, b):
        x, a = self.inp(node_inputs(b)), self.graph()           # [B,T,N,d]
        B, T, _, d = x.shape
        for filt, gate, mix, norm in zip(self.filt, self.gate, self.mix, self.norm):
            z = x.permute(0, 2, 3, 1).reshape(B * N, d, T)
            conv = lambda cs: torch.cat([c(F.pad(z, ((c.kernel_size[0] - 1) * c.dilation[0], 0))) for c in cs], 1)
            z = (torch.tanh(conv(filt)) * torch.sigmoid(conv(gate))).view(B, N, d, T).permute(0, 3, 1, 2)
            h, hops = z, [z]
            for _ in range(2):
                h = 0.05 * z + 0.95 * torch.einsum("ij,btjd->btid", a, h)
                hops.append(h)
            x = norm(x + self.drop(mix(torch.cat(hops, -1))))
        return self.head(x[:, -1].flatten(1), b)


NEW = {"gru": GRUNet, "tcn": TCN, "transformer": TransformerNet, "itransformer": ITransformer,
       "gatv2_lstm": GATv2LSTM, "mtgnn": MTGNN}
