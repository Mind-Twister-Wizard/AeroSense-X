import unittest,itertools,io,zipfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from aerosense.model import Forecaster,UtilityNet
from aerosense.engine import gen
from aerosense.policy import outage,costs
from aerosense.v11_policy import SequentialUtility,features,rollout,exact_oracle,error,loss_terms,candidate_gains
from aerosense.v11_external import from_frame,members,CITIES
from aerosense.v11_report import bootstrap
from aerosense.v11_engine import restore,make_model
from run import MODELS
ROOT=Path(__file__).resolve().parents[1]
class UpgradeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44);torch.set_num_threads(2);self.d=torch.device('cpu');self.x=torch.randn(4,24,5,13);self.o=torch.ones_like(self.x,dtype=torch.bool);self.o[:,3,1,0]=False;self.x[~self.o]=0;self.cal=torch.randn(4,24,4);self.adj=torch.eye(5)+.3;self.model=Forecaster(13,[1,3,6,12],self.adj,12).eval();self.net=SequentialUtility(12).eval();self.old=UtilityNet(12).eval();self.y=torch.rand(4,4,5);self.v=torch.ones_like(self.y,dtype=torch.bool);self.v[:,2,0]=False
    def test_unobserved_values_not_used_in_scores(self):
        m,r,c=outage(self.o,'station',.5,gen(self.d,3));cost=costs(5,self.d);budget=torch.full((4,),2.)
        with torch.no_grad():
            a,_=features(self.model,self.x,m,self.cal,c,r,cost,budget,0,'station',.5);other=self.x.clone();other[~m]=50000;b,_=features(self.model,other,m,self.cal,c,r,cost,budget,0,'station',.5)
            self.assertTrue(torch.allclose(self.net(a),self.net(b),atol=1e-6))
    def test_heterogeneous_cost_and_permanent_outage(self):
        m,r,c=outage(self.o,'mixed',.7,gen(self.d,4));cost=costs(5,self.d,'heterogeneous')
        mm,sp,picked,order,score=rollout(self.model,self.net,self.old,self.x,self.o,self.cal,m,r,c,cost,3,'mixed',.7,'sequential',gen(self.d,5),return_scores=True)
        self.assertTrue((sp<=3+1e-6).all());self.assertFalse((picked&~c).any());self.assertFalse(((mm&~m)&~r[...,None]).any());self.assertFalse((mm&~self.o).any());self.assertTrue(torch.allclose(sp,(picked*cost).sum(-1)))
        self.assertTrue(torch.equal((order>=0).sum(-1),picked.sum(-1)));self.assertTrue(torch.equal(torch.isfinite(score).sum(-1),picked.sum(-1)))
    def test_matched_random_and_reproducible(self):
        m,r,c=outage(self.o,'station',.7,gen(self.d,2));co=costs(5,self.d);target=torch.tensor([0,1,2,1]);args=(self.model,self.net,self.old,self.x,self.o,self.cal,m,r,c,co,2,'station',.7,'random_matched')
        a=rollout(*args,gen(self.d,21),target);b=rollout(*args,gen(self.d,21),target);self.assertTrue(torch.equal(a[2],b[2]));self.assertTrue(torch.equal(a[2].sum(-1),target))
    def test_exact_oracle_matches_independent_enumeration(self):
        m,r,c=outage(self.o,'station',.7,gen(self.d,9));co=costs(5,self.d,'heterogeneous');best,spent,picked,counts=exact_oracle(self.model,self.x,self.o,self.cal,m,r,c,co,3,self.y,self.v,70,60)
        with torch.no_grad():
            for b in range(4):
                ids=c[b].nonzero().flatten().tolist();errors=[]
                for k in range(len(ids)+1):
                    for subset in itertools.combinations(ids,k):
                        if sum(float(co[j]) for j in subset)>3:continue
                        new=m[b:b+1].clone()
                        for j in subset:new[:,:,j,:]|=self.o[b:b+1,:,j,:]&r[b:b+1,:,j,None]
                        errors.append(float(error(self.model(self.x[b:b+1],new,self.cal[b:b+1]),self.y[b:b+1],self.v[b:b+1],70,60)))
                self.assertAlmostEqual(float(best[b]),min(errors),places=4);self.assertEqual(int(counts[b]),len(errors))
            self.assertTrue(torch.allclose(spent,(picked*co).sum(-1)))
    def test_pairwise_loss_prefers_correct_order(self):
        target=torch.tensor([[1.,2.,3.]]);eligible=torch.ones_like(target,dtype=torch.bool);a=loss_terms(target,target,eligible)[2];b=loss_terms(-target,target,eligible)[2];self.assertLess(float(a),float(b))
    def test_weighted_gain_and_mask(self):
        m,r,c=outage(self.o,'station',.5,gen(self.d,7));a,b=candidate_gains(self.model,self.x,self.o,self.cal,m,r,c,self.y,self.v,70,60,weighted=True);self.assertEqual(a.shape,c.shape);self.assertTrue(torch.isfinite(b).all());self.assertTrue((a[~c]==0).all())
    def test_external_schema_and_archive(self):
        t=pd.date_range('2014-01-01',periods=60,freq='h');df=pd.DataFrame(dict(year=t.year,month=t.month,day=t.day,hour=t.hour,PM_A=20,PM_B=40,TEMP=15,PRES=1010,DEWP=4,Iws=100,cbwd='cv'));z,o,cal,d,adj,meta=from_frame(df,'fixture',dict(mean=[0]*13,std=[1]*13));self.assertEqual(z.shape[1:],(2,13));self.assertFalse(o[:,:,10].any());self.assertFalse(o[:,:,1].any());self.assertTrue((adj==1).all());self.assertEqual(float(z[0,1,0]),40);self.assertFalse(o[:,:,11].any())
        blob=io.BytesIO()
        with zipfile.ZipFile(blob,'w') as zip:
            for c in CITIES:zip.writestr('folder/'+c+'PM20100101_20151231.csv',df.to_csv(index=False))
        self.assertEqual(set(members(blob.getvalue())),set(CITIES))
    def test_new_baseline_shapes(self):
        for kind in ['diffusion','stgcn']:
            m=Forecaster(13,[1,3,6,12],self.adj,12,kind);q=m(self.x,self.o,self.cal);self.assertEqual(q.shape,(4,4,5,3));self.assertTrue(torch.isfinite(q).all());q.sum().backward();self.assertTrue(any(p.grad is not None for p in m.parameters()))
    def test_bootstrap_known_difference(self):
        rows=[]
        for seed in [17,42,73]:
            for day in range(30):
                for policy,err in [('full',2),('random:0',3),('random:1',5),('sequential_stop',3),('random_matched:0',4)]:rows.append(dict(dataset='fixture',scenario='station',rate=.3,budget=2,cost_mode='unit',oracle_sample=False,seed=seed,hour=day*24,policy=policy,n=10,abs_sum=10*err))
        b=bootstrap(pd.DataFrame(rows),100);r=b[b.comparison=='full - random'].iloc[0];self.assertAlmostEqual(r.delta_mae,-2);self.assertAlmostEqual(r.ci_low,-2);self.assertAlmostEqual(r.ci_high,-2);self.assertAlmostEqual(b[b.comparison=='sequential_stop - random_matched'].iloc[0].delta_mae,-1)
    def test_all_real_checkpoint_imports(self):
        cfg=json.loads((ROOT/'reference/manifest.json').read_text())['config'];adj=pd.read_csv(ROOT/'reference/train_correlation_graph.csv',index_col=0).to_numpy();n=0
        for seed in cfg['seeds']:
            for name,kind,mask,peak in MODELS:
                model=restore(ROOT/f'reference/checkpoints/{name}_{seed}.pt',make_model(adj,cfg,self.d,kind,mask),self.d);n+=1
                with torch.no_grad():q=model(torch.zeros(1,24,12,13),torch.ones(1,24,12,13,dtype=torch.bool),torch.zeros(1,24,4));self.assertTrue(torch.isfinite(q).all())
            restore(ROOT/f'reference/checkpoints/utility_{seed}.pt',UtilityNet(cfg['hidden']),self.d);n+=1
        self.assertEqual(n,27)
if __name__=='__main__':unittest.main()
