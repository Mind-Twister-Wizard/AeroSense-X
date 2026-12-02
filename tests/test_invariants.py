import unittest, io, zipfile
import numpy as np
import torch
from aerosense.data import load,Windows,csv_members
from aerosense.engine import gen
from aerosense.model import Forecaster,UtilityNet
from aerosense.policy import outage,reveal,acquire,costs

class Invariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1);self.device=torch.device('cpu');self.x=torch.randn(4,24,5,13);self.o=torch.ones_like(self.x,dtype=torch.bool);self.o[:,0,0,0]=False;self.cal=torch.randn(4,24,4);self.adj=torch.eye(5)+.2;self.model=Forecaster(13,[1,3,6,12],self.adj,12);self.model.eval();self.utility=UtilityNet(12)
    def test_mask_invariance(self):
        m,_,_=outage(self.o,'station',.5,gen(self.device,11));x2=self.x.clone();x2[~m]=9999
        with torch.no_grad():q=self.model(self.x,m,self.cal);q2=self.model(x2,m,self.cal)
        self.assertTrue(torch.allclose(q,q2));self.assertTrue((q[...,0]<=q[...,1]).all());self.assertTrue((q[...,1]<=q[...,2]).all())
    def test_budget_and_permanent_outage(self):
        m,r,c=outage(self.o,'mixed',.7,gen(self.device,1));cost=costs(5,self.device,'heterogeneous');new,spent,count=acquire(self.model,self.utility,self.x,self.o,self.cal,m,r,c,2,'utility',gen(self.device,2),cost,self.adj)
        self.assertTrue((spent<=2+1e-6).all());self.assertTrue((new>=m).all());self.assertFalse((new&~self.o).any());self.assertFalse(((new&~m)&~r[...,None]).any());self.assertTrue((count<=2).all())
    def test_zero_budget(self):
        m,r,c=outage(self.o,'random',.4,gen(self.device,2));new,spent,count=acquire(self.model,self.utility,self.x,self.o,self.cal,m,r,c,0,'utility',gen(self.device,4),costs(5,self.device),self.adj)
        self.assertTrue(torch.equal(m,new));self.assertEqual(spent.sum().item(),0)
    def test_partitions(self):
        z,o,cal,dates,(a,b),adj,meta=load(None,True);mid=(a+b)//2
        for s,e in [(0,a),(a,mid),(mid,b),(b,len(z))]:
            ds=Windows(z,o,cal,s,e,24,[1,3,6,12]);self.assertGreaterEqual(ds.ends.min()-23,s);self.assertLess(ds.ends.max()+12,e)
        # Train-only scaling: means of observed normalized training values are ~zero.
        self.assertAlmostEqual(float(z[:a,:,0][o[:a,:,0]].mean()),0,places=5)
    def test_nested_zip_parser(self):
        inn=io.BytesIO()
        with zipfile.ZipFile(inn,'w') as z:z.writestr('station.csv','station,PM2.5\nA,1\n')
        outer=io.BytesIO()
        with zipfile.ZipFile(outer,'w') as z:z.writestr('nested.zip',inn.getvalue())
        self.assertEqual(csv_members(outer.getvalue())[0][0],'station.csv')
    def test_baseline_shapes(self):
        for kind in ['gru','tcn','transformer','static','dynamic']:
            with torch.no_grad():q=Forecaster(13,[1,3,6,12],self.adj,12,kind)(self.x,self.o,self.cal)
            self.assertEqual(tuple(q.shape),(4,4,5,3));self.assertTrue(torch.isfinite(q).all())
if __name__=='__main__':unittest.main()
