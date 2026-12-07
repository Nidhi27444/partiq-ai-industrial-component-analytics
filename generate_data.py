from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent

def generate():
    rng=np.random.default_rng(42)
    specs={'bolt':(2, 'steel'),'bearing':(18,'steel'),'seal':(4,'rubber'),'housing':(35,'aluminium'),'washer':(1,'steel'),'gear':(25,'steel')}
    rows=[]
    for i in range(360):
        cat=list(specs)[i%6]; base,mat=specs[cat]; size=int(rng.choice([8,10,12,16,20,25,30,40,50])); grade=str(rng.choice(['A','B','C'])); supplier=f'S{int(rng.integers(1,7)):02d}'
        cost=round(max(.1,base+size*.32+{'A':4,'B':2,'C':0}[grade]+rng.normal(0,1.3)),2)
        rows.append([f'P{i+1:04d}',f'{mat} {cat} {size} mm grade {grade}',cat,mat,size,grade,supplier,f'Group{i:04d}',cost])
    p=pd.DataFrame(rows,columns=['part_id','description','category','material','size_mm','grade','supplier_id','design_group','unit_cost_eur'])
    for i in range(12):
        r=p.iloc[i].copy(); r['part_id']=f'D{i+1:04d}'; r['description']=f"{r['category']} grade {r['grade']} {r['size_mm']}mm {r['material']}"; r['supplier_id']='S06'; p.loc[len(p)]=r
    b=pd.DataFrame([(f'A{j:03d}',pid,int(rng.integers(1,12))) for j in range(1,21) for pid in rng.choice(p.part_id,8,replace=False)],columns=['assembly_id','part_id','quantity'])
    s=pd.DataFrame([(f'S{i:02d}',f'Demo Supplier {i}', ['DE','NL','PL'][i%3]) for i in range(1,7)],columns=['supplier_id','supplier_name','country'])
    (ROOT/'data').mkdir(exist_ok=True)
    for name,df in [('parts',p),('bom',b),('suppliers',s)]: df.to_csv(ROOT/'data'/f'{name}.csv',index=False)
if __name__=='__main__': generate()
