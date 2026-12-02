"""Frozen forecaster + sequential, outage-conditioned value of information policy.
No labels or unrecovered values enter the scorer. Labels are used only for offline
counterfactual supervision and evaluation (including explicitly labelled oracle).
"""
import itertools
import torch
from torch import nn
import torch.nn.functional as F
from .policy import outage,reveal,costs

SCENARIOS=['random','block','station','mixed']

def error(q,y,v,mu,sd):
    return (((q[...,1]*sd+mu).clamp_min(0)-(y*sd+mu)).abs()*v).sum((1,2))/v.sum((1,2)).clamp_min(1)

def weighted_error(q,y,v,mu,sd):
    weights=1+(y*sd+mu>=75).float()+.5*(torch.arange(y.shape[1],device=y.device)[None,:,None]>=2).float()
    return (((q[...,1]*sd+mu).clamp_min(0)-(y*sd+mu)).abs()*v*weights).sum((1,2))/(v*weights).sum((1,2)).clamp_min(1)

def features(model,x,m,cal,candidates,recover,cost,budget,step,scenario,rate):
    q,h=model(x,m,cal,True); b,t,n,f=m.shape
    rel=m.float().mean((1,3)); a=model.adj.to(x); a=a/a.sum(-1,keepdim=True).clamp_min(1e-6)
    glob=h.mean(1,keepdim=True).expand_as(h); observed=(h*rel[...,None]).sum(1,keepdim=True)/rel.sum(1,keepdim=True)[...,None].clamp_min(.001)
    available=m[...,0]; age=(t-1-torch.where(available,torch.arange(t,device=x.device)[None,:,None],-1).amax(1)).float()/t
    # Packet schedule metadata, not the hidden sensor values or natural availability inside packet.
    packet=recover.float().mean(1); neigh=rel@a.T; central=a.sum(0).expand(b,-1)/n
    pm=q[...,1].mean(1); spread=(q[...,2]-q[...,0]).mean(1); peak=pm-pm.mean(-1,keepdim=True)
    local=torch.stack([rel,age,packet,neigh,central,pm,spread,peak,candidates.float(),cost.expand(b,-1)/2],-1)
    context=torch.stack([budget/4,torch.full_like(budget,step/4),torch.full_like(budget,rate),candidates.float().mean(-1),rel.mean(-1)],-1)
    types=F.one_hot(torch.full((b,),SCENARIOS.index(scenario),device=x.device),4).float()
    return torch.cat([h,glob,observed.expand_as(h),local,torch.cat([context,types],-1)[:,None,:].expand(-1,n,-1)],-1),q

class SequentialUtility(nn.Module):
    def __init__(self,hidden,context=True):
        super().__init__(); self.context=context; self.net=nn.Sequential(nn.Linear(3*hidden+19,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,z):
        if not self.context: z=torch.cat([z[...,:-9],torch.zeros_like(z[...,-9:])],-1)
        return self.net(z).squeeze(-1)

@torch.no_grad()
def candidate_gains(model,x,o,cal,m,r,eligible,y,v,mu,sd,q=None,weighted=False):
    if q is None: q=model(x,m,cal)
    base=error(q,y,v,mu,sd); result=torch.zeros_like(eligible,dtype=x.dtype)
    if weighted: wbase=weighted_error(q,y,v,mu,sd); wresult=torch.zeros_like(result)
    # Evaluate only rows for which a candidate is feasible; no future inputs to model.
    for i in range(x.shape[2]):
        ix=eligible[:,i].nonzero().flatten()
        if not len(ix):continue
        new=m[ix].clone();new[:,:,i]|=o[ix,:,i]&r[ix,:,i,None]
        pred=model(x[ix],new,cal[ix]);result[ix,i]=base[ix]-error(pred,y[ix],v[ix],mu,sd)
        if weighted:wresult[ix,i]=wbase[ix]-weighted_error(pred,y[ix],v[ix],mu,sd)
    return (result,wresult) if weighted else result

def choose(m,o,r,c,remaining,cost,idx,active):
    new=reveal(m,o,r,idx,active); selected=F.one_hot(idx,c.shape[-1]).bool()&active[:,None]
    if (selected&~c).any() or (cost[idx]*active>remaining+1e-5).any():raise AssertionError('Ineligible/over-budget acquisition')
    if (new&~(m|(o&r[...,None]))).any():raise AssertionError('Illegal reveal')
    return new,c&~selected,remaining-cost[idx]*active,selected

@torch.no_grad()
def rollout(model,new,old,x,o,cal,m,r,c,cost,budget,scenario,rate,policy,g,matched_counts=None,return_scores=False):
    initial=m.clone(); c0=c.clone(); rem=x.new_full((len(x),),budget); picked=torch.zeros_like(c); order=torch.full((len(x),min(x.shape[2],int(budget))),-1,device=x.device,dtype=torch.long)
    scores=x.new_full(order.shape,float("nan"))
    for step in range(order.shape[1]):
        eligible=c&(cost[None,:]<=rem[:,None]+1e-6)
        if not eligible.any():break
        if policy in ('random','random_matched'):score=torch.rand(c.shape,device=x.device,generator=g)
        elif policy=='centrality':score=model.adj.sum(0).expand_as(c)/cost
        elif policy in ('v1_utility','v1_stop','uncertainty'):
            q,h=model(x,m,cal,True)
            score=((q[...,2]-q[...,0]).mean(1) if policy=='uncertainty' else old(h,q,m,c))/cost
        else:
            z,_=features(model,x,m,cal,c,r,cost,rem,step,scenario,rate);score=new(z)/cost
        best,idx=score.masked_fill(~eligible,-torch.inf).max(-1);active=eligible.any(-1)
        if policy in ('v1_stop','sequential_stop'):active&=best>0
        if policy=='random_matched':active&=picked.sum(-1)<matched_counts
        if not active.any():break
        m,c,rem,selected=choose(m,o,r,c,rem,cost,idx,active);picked|=selected;order[:,step]=torch.where(active,idx,-1);scores[:,step]=torch.where(active,best,float("nan"))
    spent=budget-rem
    if (spent>budget+1e-5).any() or (picked&~c0).any() or (initial&~m).any() or (m&~o).any():raise AssertionError('Rollout audit failed')
    if not torch.allclose(spent,(picked*cost).sum(-1)):raise AssertionError('Cost mismatch')
    return (m,spent,picked,order,scores) if return_scores else (m,spent,picked,order)

@torch.no_grad()
def exact_oracle(model,x,o,cal,m,r,c,cost,budget,y,v,mu,sd):
    """Enumerate EVERY feasible subset, including empty, for each sample.
    This is deliberately non-deployable; only used on predefined audit sample.
    """
    best=error(model(x,m,cal),y,v,mu,sd); chosen=torch.zeros_like(c); bestcost=torch.zeros_like(best); feasible=torch.ones(len(x),device=x.device,dtype=torch.long)
    for k in range(1,min(x.shape[2],int(budget))+1):
        for combo in itertools.combinations(range(x.shape[2]),k):
            ids=list(combo); pay=cost[ids].sum()
            if pay>budget+1e-6:continue
            ix=c[:,ids].all(-1).nonzero().flatten()
            if not len(ix):continue
            feasible[ix]+=1;new=m[ix].clone();new[:,:,ids,:]|=o[ix][:,:,ids,:]&r[ix][:,:,ids,None]
            err=error(model(x[ix],new,cal[ix]),y[ix],v[ix],mu,sd); better=(err<best[ix]-1e-6)|((err<=best[ix])&(pay<bestcost[ix])); take=ix[better]
            best[take]=err[better];bestcost[take]=pay;chosen[take]=False
            for i in ids:chosen[take,i]=True
    return best,bestcost,chosen,feasible

def loss_terms(pred,target,eligible,ranking=True):
    reg=F.smooth_l1_loss(pred[eligible],target[eligible])
    d=target[:,:,None]-target[:,None,:]; p=pred[:,:,None]-pred[:,None,:]; pairs=eligible[:,:,None]&eligible[:,None,:]&(d.abs()>.02)
    rank=F.softplus(-d.sign()[pairs]*p[pairs]/.25).mean() if pairs.any() else reg*0
    return reg+(0.25*rank if ranking else 0),reg,rank
