from pathlib import Path
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from rapidfuzz.fuzz import token_set_ratio
ROOT=Path(__file__).parent
CATEGORIES=['bolt','bearing','seal','housing','washer','gear']
MATERIALS=['steel','rubber','aluminium']
FEATURES=['category','material','size_mm','grade','supplier_id']

def extract(text):
    t=str(text).lower(); size=re.search(r'(\d+(?:\.\d+)?)\s*mm\b',t); grade=re.search(r'\bgrade\s+([abc])\b',t)
    return {'category':next((x for x in CATEGORIES if re.search(r'\b'+x+r'\b',t)),None),'material':next((x for x in MATERIALS if re.search(r'\b'+x+r'\b',t)),None),'size_mm':float(size.group(1)) if size else None,'grade':grade.group(1).upper() if grade else None}

def load():
    p,b,s=[pd.read_csv(ROOT/'data'/f'{n}.csv') for n in ('parts','bom','suppliers')]
    p['description']=p.description.str.strip().str.lower()
    if p.part_id.duplicated().any() or s.supplier_id.duplicated().any(): raise ValueError('Duplicate primary keys')
    if not b.part_id.isin(p.part_id).all() or not p.supplier_id.isin(s.supplier_id).all(): raise ValueError('Invalid foreign key')
    if (b.quantity<=0).any() or (p.unit_cost_eur<=0).any(): raise ValueError('Invalid numeric data')
    return p,b,s

def match(p, query, exclude=None, n=10):
    def normalize(t):
        return ' '.join(sorted(re.findall(r'[a-z]+|\d+(?:\.\d+)?',t.lower())))
    normalized=p.description.map(normalize); qtext=normalize(query)
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4)); X=v.fit_transform(normalized); sim=cosine_similarity(v.transform([qtext]),X).ravel()
    q=extract(query); r=p.copy(); r['text_similarity']=sim; r['fuzzy_similarity']=[token_set_ratio(qtext,x)/100 for x in normalized]
    known=[k for k,val in q.items() if val is not None]; r['attribute_similarity']=sum((r[k]==q[k]).astype(float) for k in known)/len(known) if known else 0
    r['score']=.55*r.text_similarity+.25*r.fuzzy_similarity+.20*r.attribute_similarity if known else .7*r.text_similarity+.3*r.fuzzy_similarity
    r['candidate_type']=np.where((r.attribute_similarity==1)&(len(known)==4),'Exact known specification; verify identity','Similar candidate')
    if exclude is not None:r=r[r.part_id!=exclude]
    return r.sort_values('score',ascending=False).head(n)

def train(p):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(p,groups=p.design_group)); a,b=p.iloc[tr],p.iloc[te]
    clf=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000)); clf.fit(a.description,a.category); pred=clf.predict(b.description)
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),[x for x in FEATURES if x!='size_mm']),('num','passthrough',['size_mm'])]); reg=make_pipeline(pre,RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1)); reg.fit(a[FEATURES],a.unit_cost_eur); y=reg.predict(b[FEATURES]); base=np.full(len(b),a.unit_cost_eur.median())
    metrics={'classification_accuracy':accuracy_score(b.category,pred),'classification_macro_f1':f1_score(b.category,pred,average='macro'),'cost_mae_eur':mean_absolute_error(b.unit_cost_eur,y),'baseline_mae_eur':mean_absolute_error(b.unit_cost_eur,base),'cost_r2':r2_score(b.unit_cost_eur,y),'test_rows':len(b)}
    return clf,reg,metrics

def bom_cost(p,b,s):
    detail=b.merge(p,on='part_id',validate='many_to_one').merge(s,on='supplier_id',validate='many_to_one'); detail['extended_cost_eur']=detail.quantity*detail.unit_cost_eur
    return detail,detail.groupby('assembly_id',as_index=False).agg(total_cost_eur=('extended_cost_eur','sum'),total_quantity=('quantity','sum'),component_lines=('part_id','size'))
