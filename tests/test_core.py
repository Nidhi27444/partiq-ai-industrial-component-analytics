import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import load,extract,match,train,bom_cost

def test_data():
    p,b,s=load(); assert len(p)==372 and len(b)==160 and len(s)==6

def test_extract():
    assert extract('Steel bolt 12mm grade A')=={'category':'bolt','material':'steel','size_mm':12.,'grade':'A'}
    assert extract('unknown')['material'] is None

def test_match():
    p,_,_=load(); r=match(p,p.iloc[0].description,exclude='P0001',n=20); assert 'D0001' in r.part_id.values and 'P0001' not in r.part_id.values

def test_bom():
    p,b,s=load(); d,t=bom_cost(p,b,s); assert len(d)==160 and len(t)==20; assert abs(d.extended_cost_eur.sum()-t.total_cost_eur.sum())<1e-8

def test_models():
    p,_,_=load(); _,_,m=train(p); assert m['classification_accuracy']>.8 and m['cost_mae_eur']<m['baseline_mae_eur']
