import pandas as pd
import streamlit as st
import plotly.express as px
from core import load,match,extract,train,bom_cost,FEATURES
st.set_page_config(page_title='PartIQ AI',page_icon='⚙️',layout='wide')
st.title('PartIQ AI | Industrial component intelligence')
st.caption('Portfolio prototype • synthetic engineering and commercial data • not production estimates')
@st.cache_data
def data(): return load()
@st.cache_resource
def models(): return train(data()[0])
p,b,s=data(); clf,reg,m=models(); detail,summary=bom_cost(p,b,s)
page=st.sidebar.radio('Workspace',['Overview','Component search','Classification & attributes','BOM analytics','Cost estimation','Model validation','Data explorer'])
if page=='Overview':
    a,c,d=st.columns(3); a.metric('Component records',len(p)); c.metric('Assemblies',b.assembly_id.nunique()); d.metric('Suppliers',len(s)); st.plotly_chart(px.bar(p.groupby('category',as_index=False).size(),x='category',y='size'),use_container_width=True); st.markdown('**Workflow:** source CSVs → validation → attribute extraction → matching / classification → BOM joins → cost estimation.')
elif page=='Component search':
    pid=st.selectbox('Reference part', ['Custom query']+p.part_id.tolist()); default='steel bolt 12 mm grade A' if pid=='Custom query' else p.loc[p.part_id==pid,'description'].iloc[0]; q=st.text_input('Technical description',default,key=pid); results=match(p,q,None if pid=='Custom query' else pid); st.dataframe(results[['part_id','description','supplier_id','unit_cost_eur','score','candidate_type']],use_container_width=True); st.download_button('Export candidates',results.to_csv(index=False),'matches.csv'); st.info('Matching scores are heuristic, not identity probabilities. Confirm drawings, tolerances and manufacturer identifiers.')
elif page=='Classification & attributes':
    q=st.text_input('Component description','aluminium housing 25 mm grade B'); st.write('Predicted category:',clf.predict([q])[0]); st.write('Extracted attributes:',extract(q)); st.caption('Unrecognized attributes remain missing. Classifier supports six demo categories only.')
elif page=='BOM analytics':
    aid=st.selectbox('Assembly',summary.assembly_id); st.metric('Historical material cost',f"€{summary.loc[summary.assembly_id==aid,'total_cost_eur'].iloc[0]:,.2f}"); subset=detail[detail.assembly_id==aid]; st.dataframe(subset[['part_id','description','quantity','unit_cost_eur','extended_cost_eur','supplier_name']]); st.plotly_chart(px.bar(subset,x='part_id',y='extended_cost_eur',color='category')); st.download_button('Export BOM',subset.to_csv(index=False),'bom.csv'); st.dataframe(summary)
elif page=='Cost estimation':
    c1,c2=st.columns(2); category=c1.selectbox('Category',sorted(p.category.unique())); material=c2.selectbox('Material',sorted(p.material.unique())); size=c1.number_input('Size (mm)',8.,50.,20.); grade=c2.selectbox('Grade',['A','B','C']); supplier=c1.selectbox('Supplier',sorted(p.supplier_id.unique())); x=pd.DataFrame([[category,material,size,grade,supplier]],columns=FEATURES); st.metric('Estimated unit cost',f'€{reg.predict(x)[0]:.2f}'); st.caption('Synthetic historical costs; excludes labour, freight, overhead and tax. Unseen combinations may be unreliable.')
elif page=='Model validation':
    st.json(m); st.write('Group-held-out evaluation keeps duplicated design groups together. Baseline: training median cost. Synthetic results do not imply real-world performance.')
else:
    for name,df in [('Parts',p),('BOM',b),('Suppliers',s)]: st.subheader(name); st.dataframe(df,use_container_width=True)
