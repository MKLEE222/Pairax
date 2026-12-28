import sys,csv,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
for p in sorted(Path(sys.argv[1]).glob("*.csv")):
    d=defaultdict(Counter)
    stats={}
    with p.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k=row["arm"]
            d[k][int(row["round"])]+=int(row["ns"])/1e6
            stats[k]=[int(row[i]) for i in ("hits","admissions","payload")]
    if len(d["aa"])!=52:continue
    a,b,c,t,e=[d[k] for k in ("pairax","cached","deferred","toks","aa")]
    rounds=range(2,52)
    def delta(u,v):return round(st.median((u[i]/v[i]-1)*100 for i in rounds),2)
    print(p.stem,*[round(st.median(u[i] for i in rounds),4) for u in (a,b,c,t,e)],"delta%",delta(b,a),delta(c,a),delta(c,e),delta(e,a),stats["deferred"],"startup",*[round(sum(c[i]-a[i] for i in range(j+1)),3) for j in range(3)])
