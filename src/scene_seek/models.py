import torch
from torch import nn

class RelevanceModel(nn.Module):
    def __init__(self, kind='mlp', width=32, depth=2, dropout=.2):
        super().__init__()
        self.kind=kind
        self.visual=nn.Linear(512,width)
        self.query=nn.Linear(512,width)
        self.fusion=nn.Linear(width*3,width)
        self.dropout=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([nn.Conv1d(width,width,3,padding=2**i,dilation=2**i) for i in range(depth)] if kind=='tcn' else [nn.Conv1d(width,width,1)])
        self.head=nn.Linear(width,1)
    def forward(self,visual,query,mask):
        mask=mask.unsqueeze(-1)
        v=torch.relu(self.visual(visual))
        q=torch.relu(self.query(query)).unsqueeze(1).expand_as(v)
        x=torch.relu(self.fusion(torch.cat([v,q,v*q],dim=-1)))*mask
        for block in self.blocks:
            y=torch.relu(block(x.transpose(1,2)).transpose(1,2))
            x=(x+self.dropout(y))*mask
        return self.head(x).squeeze(-1)*mask.squeeze(-1)
