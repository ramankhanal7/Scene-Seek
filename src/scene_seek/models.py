import torch
from torch import nn
import torch.nn.functional as F


def fill_padding(x, mask):
    """Replace padded positions (B, T, C) with each sequence's last valid value."""
    lengths = mask.sum(1).long().clamp(min=1)
    last = x[torch.arange(len(x)), lengths-1]
    return torch.where(mask.bool().unsqueeze(-1), x, last.unsqueeze(1).expand_as(x))


class RelevanceModel(nn.Module):
    """Pilot head (status report). `padding` is new: 'zeros' reproduces the original."""
    def __init__(self, kind='mlp', width=32, depth=2, dropout=.2, padding='zeros'):
        super().__init__()
        self.kind=kind
        self.padding=padding
        self.visual=nn.Linear(512,width)
        self.query=nn.Linear(512,width)
        self.fusion=nn.Linear(width*3,width)
        self.dropout=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([nn.Conv1d(width,width,3,padding=2**i,dilation=2**i,padding_mode=padding) for i in range(depth)] if kind=='tcn' else [nn.Conv1d(width,width,1)])
        self.head=nn.Linear(width,1)
    def forward(self,visual,query,mask):
        mask=mask.unsqueeze(-1)
        v=torch.relu(self.visual(visual))
        q=torch.relu(self.query(query)).unsqueeze(1).expand_as(v)
        x=torch.relu(self.fusion(torch.cat([v,q,v*q],dim=-1)))*mask
        for block in self.blocks:
            inp = fill_padding(x, mask.squeeze(-1)) if self.padding != 'zeros' else x
            y=torch.relu(block(inp.transpose(1,2)).transpose(1,2))
            x=(x+self.dropout(y))*mask
        return self.head(x).squeeze(-1)*mask.squeeze(-1)


class FiLMBlock(nn.Module):
    """Dilated temporal convolution whose output is modulated by the query at every position."""
    def __init__(self, width, dilation, kernel, dropout):
        super().__init__()
        self.pad = dilation*(kernel-1)//2
        self.conv = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.film = nn.Linear(width, 2*width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, q, mask):
        h = fill_padding(self.norm(x), mask).transpose(1, 2)
        if self.pad:
            h = F.pad(h, (self.pad, self.pad), mode='replicate')
        h = self.conv(h).transpose(1, 2)
        gamma, beta = self.film(q).unsqueeze(1).chunk(2, -1)
        h = F.gelu(h*(1+gamma)+beta)
        return (x+self.dropout(h))*mask.unsqueeze(-1)


class ResidualRelevanceModel(nn.Module):
    """Scene Seek v2: logit = a * cos(CLIP video, CLIP query) + b + learned correction.

    The correction starts at zero, so an untrained model ranks exactly like frozen
    CLIP. `temporal=False` replaces the dilated blocks with per-segment blocks (the
    proposal's context-free ablation); `use_similarity=False` drops the CLIP term.
    `extra_dim` adds other per-segment features (e.g. SlowFast motion).
    """
    def __init__(self, width=128, layers=3, kernel=3, dropout=.1, temporal=True,
                 use_similarity=True, extra_dim=0, clip_dim=512):
        super().__init__()
        self.config = dict(width=width, layers=layers, kernel=kernel, dropout=dropout, temporal=temporal,
                           use_similarity=use_similarity, extra_dim=extra_dim, clip_dim=clip_dim)
        self.clip_dim, self.use_similarity = clip_dim, use_similarity
        self.scale = nn.Parameter(torch.tensor(10.))
        self.bias = nn.Parameter(torch.tensor(-3.))
        self.visual = nn.Sequential(nn.Linear(clip_dim+extra_dim, width), nn.LayerNorm(width))
        self.query = nn.Sequential(nn.Linear(clip_dim, width), nn.LayerNorm(width))
        self.fusion = nn.Linear(3*width+1, width)
        self.blocks = nn.ModuleList([FiLMBlock(width, 2**i if temporal else 1, kernel if temporal else 1, dropout)
                                     for i in range(layers)])
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def similarity(self, visual, query):
        v = F.normalize(visual[..., :self.clip_dim], dim=-1)
        return (v*F.normalize(query, dim=-1).unsqueeze(1)).sum(-1)

    def forward(self, visual, query, mask):
        mask = mask.float()
        sim = self.similarity(visual, query)
        v = self.visual(visual)
        q = self.query(query)
        qx = q.unsqueeze(1).expand_as(v)
        x = F.gelu(self.fusion(torch.cat([v, qx, v*qx, sim.unsqueeze(-1)], -1)))*mask.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, q, mask)
        logit = self.head(x).squeeze(-1)
        if self.use_similarity:
            logit = logit + self.scale*sim + self.bias
        return logit*mask
