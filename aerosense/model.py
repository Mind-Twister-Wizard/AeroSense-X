"""Forecasting and counterfactual utility components. All inputs precede targets."""
import torch
from torch import nn
import torch.nn.functional as F

class Forecaster(nn.Module):
    def __init__(self, features, horizons, adj, hidden=48, kind='dynamic', use_mask=True):
        super().__init__(); self.kind=kind; self.use_mask=use_mask; self.hidden=hidden; self.H=len(horizons)
        self.register_buffer('adj',torch.as_tensor(adj,dtype=torch.float32))
        inp=features*2+4
        self.proj=nn.Linear(inp,hidden)
        if kind=='diffusion': self.diffuse=nn.Linear(hidden*3,hidden)
        if kind=='stgcn':
            self.st_pre=nn.Conv1d(hidden,hidden,3,padding=0);self.st_spatial=nn.Linear(hidden*2,hidden);self.st_post=nn.Conv1d(hidden,hidden,3,padding=0);self.st_norm=nn.LayerNorm(hidden)
        if kind=='stgcn': self.temporal=nn.Identity()
        elif kind=='tcn':
            self.temporal=nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=2,dilation=1),nn.GELU(),nn.Conv1d(hidden,hidden,3,padding=4,dilation=2),nn.GELU(),nn.Conv1d(hidden,hidden,3,padding=8,dilation=4),nn.GELU())
        elif kind=='transformer':
            self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout=.1,batch_first=True),num_layers=2)
            self.pos=nn.Parameter(torch.zeros(1,24,hidden))
        else: self.temporal=nn.GRU(hidden,hidden,batch_first=True)
        self.q=nn.Linear(hidden,hidden,bias=False);self.k=nn.Linear(hidden,hidden,bias=False)
        self.wind=nn.Linear(2,hidden,bias=False)
        self.fuse=nn.Sequential(nn.Linear(hidden*2,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.head=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,self.H*3))
    def encode(self,x,m,cal):
        b,t,n,f=x.shape
        x=x*m
        mask=m.float() if self.use_mask else torch.zeros_like(x)
        h=self.proj(torch.cat([x,mask,cal[:,:,None,:].expand(-1,-1,n,-1)],-1))
        if self.kind=='diffusion':
            rel=m.float().mean(-1); a=self.adj[None,None,:,:]*rel[:,:,None,:]; a=a/a.sum(-1,keepdim=True).clamp_min(1e-6); m1=a@h; m2=a@m1; h=self.diffuse(torch.cat([h,m1,m2],-1))
        if self.kind=='stgcn':
            a=self.adj[None,None,:,:]*m.float().mean(-1)[:,:,None,:];a=a/a.sum(-1,keepdim=True).clamp_min(1e-6)
            g=F.gelu(self.st_pre(F.pad(h.permute(0,2,3,1).reshape(b*n,-1,t),(2,0)))).reshape(b,n,-1,t).permute(0,3,1,2)
            g=F.gelu(self.st_spatial(torch.cat([g,a@g],-1)))
            g=self.st_post(F.pad(g.permute(0,2,3,1).reshape(b*n,-1,t),(2,0)))[:,:,-1].reshape(b,n,-1)
            return self.st_norm(g)
        h=h.permute(0,2,1,3).reshape(b*n,t,-1)
        if self.kind=='tcn': h=self.temporal(h.transpose(1,2))[:,:,t-1]
        elif self.kind=='transformer': h=self.temporal(h+self.pos[:,:t])[:,-1,:]
        else: _,h=self.temporal(h);h=h[-1]
        h=h.reshape(b,n,-1)
        if self.kind in ('gru','tcn','transformer','diffusion'): return h
        # Source reliability weights avoid using completely unavailable nodes as messages.
        rel=m.float().mean((1,3)) if self.use_mask else torch.ones(b,n,device=x.device)
        prior=self.adj.clamp(min=.001).log()[None,:,:]
        if self.kind=='static': logits=prior.expand(b,-1,-1)
        else:
            w=x[:,-1,:,-2:]; q=self.q(h);k=self.k(h)+self.wind(w)
            logits=q@k.transpose(-1,-2)/(self.hidden**.5)+prior
        logits=logits+rel.clamp(min=.001).log()[:,None,:]
        msg=logits.softmax(-1)@h
        return self.fuse(torch.cat([h,msg],-1))
    def forward(self,x,m,cal,return_state=False):
        state=self.encode(x,m,cal); r=self.head(state).reshape(x.shape[0],x.shape[2],self.H,3).permute(0,2,1,3)
        mid=r[...,0]; q=torch.stack([mid-F.softplus(r[...,1]),mid,mid+F.softplus(r[...,2])],-1)
        return (q,state) if return_state else q

class UtilityNet(nn.Module):
    """Predict expected decrease in network-average future absolute error, per candidate."""
    def __init__(self,hidden):
        super().__init__(); self.net=nn.Sequential(nn.Linear(hidden*2+3,hidden),nn.GELU(),nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))
    def forward(self,state,q,mask,candidates):
        global_state=state.mean(1,keepdim=True).expand_as(state)
        width=(q[...,2]-q[...,0]).mean(1); rel=mask.float().mean((1,3))
        return self.net(torch.cat([state,global_state,width[...,None],rel[...,None],candidates.float()[...,None]],-1)).squeeze(-1)

def losses(q,y,valid,peak_z,peak_weight):
    error=y[...,None]-q; tau=q.new_tensor([.1,.5,.9]); pin=torch.maximum(tau*error,(tau-1)*error).mean(-1)
    weights=1+peak_weight*(y>=peak_z).float();return (pin*weights*valid).sum()/(weights*valid).sum().clamp_min(1)
def sample_mae(q,y,valid):
    return ((q[...,1]-y).abs()*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
