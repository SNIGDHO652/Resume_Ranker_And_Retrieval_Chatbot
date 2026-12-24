"""Synthetic smoke baseline, same corpus and questions for every run."""
import json, time, platform, os, numpy as np, torch
import app
from importlib.metadata import version

CASES=[("Python Docker FastAPI backend services","Python FastAPI Docker","Visual branding typography illustration"),
       ("CUDA C++ GPU kernel optimization","CUDA GPU C++ kernels","Accounting payroll insurance"),
       ("React JavaScript web interface","React web JavaScript","Mechanical gear manufacturing")]
def run(repeats=5):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    app.model=app.load_embedding_model()
    docs=[(f"cv{i}.pdf",f"Person {chr(65+i)}\nSkills\n{terms}\nProjects\nBuilt {terms} tools.") for i,terms in enumerate([x[1] for x in CASES]+[x[2] for x in CASES])]
    times={k:[] for k in ['ranking','index','retrieval']}
    def mark(k,t):
        times[k].append(1000*(time.perf_counter()-t))
    app.model.encode(["warmup"])
    top=hit=0
    for _ in range(repeats):
        t=time.perf_counter()
        idx=app.build_rag_index(docs,75,10,3)
        mark('index',t)
        for i,(jd,skill,_) in enumerate(CASES):
            t=time.perf_counter()
            result=app.score_resumes_against_jd(jd,docs)
            mark('ranking',t)
            top+=result[0]['filename']==docs[i][0]
            t=time.perf_counter()
            hits=app.retrieve_topk('Who built '+skill+' tools?',idx,3)
            mark('retrieval',t)
            hit+=any(r['candidate_id']==str(i) for r in hits)
    return {'dataset':'6 synthetic short resumes, 3 jobs, 3 questions','repeats':repeats,
        'mode':'warmed Python MiniLM, no Ollama','device':str(app.model.device),'threads':torch.get_num_threads(),
        'python':platform.python_version(),'sentence_transformers':version('sentence-transformers'),
        'top1_accuracy':top/(3*repeats),'retrieval_hit_at_3':hit/(3*repeats),
        'milliseconds':{k:{'n':len(v),'p50':round(float(np.median(v)),2),'p95':round(float(np.percentile(v,95)),2)} for k,v in times.items()}}
if __name__=='__main__':print(json.dumps(run(),indent=2))
