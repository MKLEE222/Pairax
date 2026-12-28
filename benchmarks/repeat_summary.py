"""Summarize validated repeated-document runs from a directory."""
import csv, statistics, sys
from pathlib import Path
from collections import defaultdict
for f in sorted(Path(sys.argv[1]).glob("*-repeat[67]-*.csv")):
    x=defaultdict(dict)
    with f.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            key=(int(r["round"]), int(r["doc"]))
            assert key not in x[r["arm"]]
            x[r["arm"]][key]=int(r["ns"])
    def totals(k):
        assert len(x[k])==42*24
        return [sum(x[k][i,j] for j in range(24))/1e6 for i in range(1,43)]
    p,c,t=map(totals,["pairax","cached","toks"])
    print(f.name, *(f"{statistics.median(a):.5f}" for a in (p,c,t)),
          round(statistics.median(t)/statistics.median(c),3),sum(i<j for i,j in zip(c,t)))
