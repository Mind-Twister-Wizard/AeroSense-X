"""Outages are simulated. Only assigned recoverable readings can be acquired."""
import torch
from .model import sample_mae

def random(shape,ref,g): return torch.rand(shape,device=ref.device,generator=g)
def outage(obs,scenario,rate,g):
    b,t,n,f=obs.shape; dev=obs.device
    if scenario=='natural':
        missing=torch.zeros((b,t,n),device=dev,dtype=torch.bool);permanent=missing.clone()
    elif scenario=='random':
        missing=random((b,t,n),obs,g)<rate; permanent=torch.zeros_like(missing)
    elif scenario in ('station','mixed'):
        k=max(1,min(n-1,round(n*rate))); rank=random((b,n),obs,g).argsort(-1); chosen=torch.zeros((b,n),dtype=torch.bool,device=dev).scatter_(1,rank[:,:k],True)
        missing=chosen[:,None,:].expand(-1,t,-1).clone();permanent=torch.zeros_like(missing)
        if scenario=='mixed':
            dead=torch.zeros_like(chosen).scatter_(1,rank[:,:max(1,k//2)],True); permanent=dead[:,None,:].expand_as(missing)
    elif scenario=='block':
        length=max(1,round(t*rate)); start=(random((b,n),obs,g)*(t-length+1)).long(); pos=torch.arange(t,device=dev)[None,:,None];missing=(pos>=start[:,None,:])&(pos<start[:,None,:]+length); permanent=torch.zeros_like(missing)
    else: raise ValueError(scenario)
    recover=missing&~permanent
    # A request retrieves the whole masked historical packet for one station, never a future value.
    candidates=recover.any(1); current=obs&~missing[...,None]
    return current,recover,candidates

def reveal(mask,obs,recover,idx,active):
    n=mask.shape[2]; selected=(torch.arange(n,device=mask.device)[None,:]==idx[:,None])&active[:,None]
    return mask|(obs&recover[...,None]&selected[:,None,:,None])

def costs(n,device,mode='unit'):
    return torch.ones(n,device=device) if mode=='unit' else 1+(torch.arange(n,device=device)%3)*.5

@torch.no_grad()
def acquire(model,utility,x,obs,cal,mask,recover,candidates,budget,policy,g,cost,adj,y=None,valid=None):
    remaining=torch.full((x.shape[0],),float(budget),device=x.device); chosen=candidates.clone(); spent=torch.zeros_like(remaining);count=spent.clone(); positive_stop=policy=='utility_stop'
    for _ in range(min(x.shape[2],int(budget))):
        eligible=chosen&(cost[None,:]<=remaining[:,None]+1e-6)
        if not eligible.any(): break
        if policy=='random': score=random(eligible.shape,x,g)
        elif policy=='centrality': score=adj.sum(0)[None,:].expand_as(eligible)/cost
        else:
            q,state=model(x,mask,cal,True)
            if policy=='uncertainty': score=(q[...,2]-q[...,0]).mean(1)/cost
            elif policy in ('utility','utility_stop'): score=utility(state,q,mask,chosen)/cost
            elif policy=='oracle':
                base=sample_mae(q,y,valid); gains=[]
                for i in range(x.shape[2]):
                    idx=torch.full((x.shape[0],),i,device=x.device);new=reveal(mask,obs,recover,idx,eligible[:,i]);gains.append(base-sample_mae(model(x,new,cal),y,valid))
                score=torch.stack(gains,-1)/cost
            else: raise ValueError(policy)
        score=score.masked_fill(~eligible,-torch.inf); best,idx=score.max(-1);active=eligible.any(-1)
        if positive_stop: active=active&(best>0)
        if not active.any(): break
        mask=reveal(mask,obs,recover,idx,active); chosen=chosen&~((torch.arange(x.shape[2],device=x.device)[None,:]==idx[:,None])&active[:,None]); pay=cost[idx]*active;remaining-=pay;spent+=pay;count+=active
    return mask,spent,count

def persistence(x,mask,mu,sd,h):
    b,t,n,_=x.shape; indices=torch.arange(t,device=x.device)[None,:,None].expand(b,-1,n);last=torch.where(mask[...,0],indices,-1).max(1).values
    vals=x[...,0].gather(1,last.clamp_min(0)[:,None,:]).squeeze(1); vals=torch.where(last>=0,vals,torch.zeros_like(vals));return vals[:,None,:].expand(-1,h,-1)
