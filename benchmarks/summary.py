"""Summarize a benchmark folder with run1/ and native per-vocabulary CSVs."""
import csv,sys,statistics,math
from pathlib import Path
from collections import defaultdict
d=Path(sys.argv[1])
def rows(p):
    with (d/p).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)
def report(key,x):
    x=sorted(x)
    print(*key,len(x),*(round(v,4) for v in [statistics.median(x),x[math.ceil(.95*len(x))-1],x[math.ceil(.99*len(x))-1]]))
print("model panel arm n median_ms p95_ms p99_ms")
for v in ["cl100k","o200k"]:
    a=defaultdict(list)
    for panel in ['warm','nomemo','reset']:
        b=defaultdict(float)
        for r in rows(v+"-"+panel+".csv"):
            b[r['arm'],r['round']]+=int(r['ns'])/1e6
        assert len(b)==90
        for (k,i),t in b.items():
            if panel!="reset" or k!="rust":
                a[panel,k].append(t)
    for r in rows("run1/runs.csv"):
        if r["model"]==v:a[r["panel"],r["arm"]].append(int(r["wall_ns"])/1e6)
    for k,x in sorted(a.items()): report((v,*k),x)
print("model arm load_ms first_ms rss_first_MiB rss_panel_MiB")
a=defaultdict(list)
for r in rows("run1/startup.csv"):
    a[r["model"],r["arm"]].append(list(map(float,list(r.values())[2:])))
for k,z in a.items():print(*k,*(round(statistics.median(x),3) for x in zip(*z)))
print("model short arm n median_ms p95_ms p99_ms")
a=defaultdict(list)
for r in rows("run1/short.csv"):
    a[r["model"],"short",r["arm"]].append(int(r["ns"])/1e6)
for k,x in a.items():report(k,x)
