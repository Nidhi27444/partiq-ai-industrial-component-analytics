import os
from pathlib import Path
from core import load

def publish(url=None):
    from sqlalchemy import create_engine, text
    url=url or os.getenv('DATABASE_URL') or 'sqlite:///'+str(Path(__file__).parent/'data'/'partiq.db')
    engine=create_engine(url); p,b,s=load()
    with engine.begin() as conn:
        for table in ('bom','parts','suppliers'): conn.execute(text(f'DROP TABLE IF EXISTS {table}'))
        conn.execute(text('CREATE TABLE suppliers (supplier_id VARCHAR(20) PRIMARY KEY, supplier_name VARCHAR(100), country VARCHAR(10))'))
        conn.execute(text('CREATE TABLE parts (part_id VARCHAR(20) PRIMARY KEY, description TEXT, category VARCHAR(50), material VARCHAR(50), size_mm FLOAT, grade VARCHAR(10), supplier_id VARCHAR(20) REFERENCES suppliers(supplier_id), design_group VARCHAR(30), unit_cost_eur FLOAT CHECK(unit_cost_eur > 0))'))
        conn.execute(text('CREATE TABLE bom (assembly_id VARCHAR(20), part_id VARCHAR(20) REFERENCES parts(part_id), quantity INTEGER CHECK(quantity > 0), PRIMARY KEY(assembly_id,part_id))'))
        for name,df in [('suppliers',s),('parts',p),('bom',b)]: df.to_sql(name,conn,if_exists='append',index=False)
    return engine
if __name__=='__main__':
    publish(); print('Demo database loaded (replaces demo tables).')
