import numpy as np, pandas as pd, psycopg2, io
rng=np.random.default_rng(1)
days=pd.date_range("2011-01-01","2026-10-31",freq="D")
t=(days.year-2011)*12+days.month
base=np.array([5e8/30*np.exp(0.004*(ti-1)+0.06*np.sin(2*np.pi*(m-3)/12)) for ti,m in zip(t,days.month)])
tot=base*np.exp(rng.normal(0,0.03,len(days)))
conn=psycopg2.connect(host="localhost",dbname="gmr_smoke"); cur=conn.cursor()
cols=",".join(f"hora_{i} double precision" for i in range(1,25))
cur.execute(f'DROP TABLE IF EXISTS "PRONOSTICO_demands"; CREATE TABLE "PRONOSTICO_demands"(id serial primary key, fecha date, {cols}, total double precision, file_type text)')
buf=io.StringIO()
for i,(d,v) in enumerate(zip(days,tot)):
    hrs=[v/24]*24
    buf.write("\t".join([str(i+1),str(d.date())]+[repr(float(h)) for h in hrs]+[repr(float(sum(hrs))),"txf"])+"\n")
buf.seek(0)
cur.copy_expert('COPY "PRONOSTICO_demands" FROM STDIN',buf)
conn.commit(); print("ok",len(days))
