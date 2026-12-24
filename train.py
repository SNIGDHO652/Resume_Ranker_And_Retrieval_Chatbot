"""Train a compact pairwise ranking model offline, using only labelled feature exports."""
import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np

def load(path):
    rows=json.loads(Path(path).read_text(encoding="utf-8"))
    if not 2<=len(rows)<=1000:
        raise ValueError("Expected 2 to 1000 judgements per job")
    if not all(type(r.get("grade")) is int and 0<=r["grade"]<=3 for r in rows):
        raise ValueError("Give every candidate a 0–3 evidence grade")
    x=np.array([r["features"] for r in rows],dtype=float)
    if x.shape!=(len(rows),3) or not np.isfinite(x).all() or x.min()<0 or x.max()>1.0001:
        raise ValueError("Invalid evidence features")
    pairs=[x[i]-x[j] if rows[i]["grade"]>rows[j]["grade"] else x[j]-x[i]
           for i,j in combinations(range(len(rows)),2) if rows[i]["grade"]!=rows[j]["grade"]]
    if not pairs:
        raise ValueError("Need at least two distinct grades for each job")
    return np.stack(pairs)

DEFAULT=np.array([.55,.30,.15])
def fit(groups):
    # Optimize pairwise logistic loss on the simplex. Give each job equal influence.
    w=DEFAULT.copy()
    for _ in range(300):
        g=np.mean([-(d/(1+np.exp(5*(d@w)))[:,None]).mean(0) for d in groups],axis=0)
        w*=np.exp(-.12*(g+.05*(w-DEFAULT)))
        w/=w.sum()
    return w

def accuracy(groups,w):
    return np.mean([np.mean((np.sign(d@w)+1)/2) for d in groups])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs",nargs="+",type=Path)
    p.add_argument("--test",nargs="+",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("weights.json"))
    a=p.parse_args()
    if {f.resolve() for f in a.jobs}&{f.resolve() for f in a.test} or {f.read_bytes() for f in a.jobs}&{f.read_bytes() for f in a.test}:
        p.error("Hold out separate jobs and candidates")
    if a.out.resolve() in {f.resolve() for f in a.jobs+a.test}:
        p.error("Do not overwrite labels")
    w=fit([load(f) for f in a.jobs])
    val=[load(f) for f in a.test]
    print("Mean held-out pair agreement (ties count half)")
    print("Default",round(accuracy(val,DEFAULT),4),"trained",round(accuracy(val,w),4))
    a.out.write_text(json.dumps({"schema":"resume-evidence-v1","weights":w.tolist()},indent=2)+"\n")
    print("Wrote",a.out,"— compare quality on untouched cases before adoption.")

if __name__=="__main__":
    main()
