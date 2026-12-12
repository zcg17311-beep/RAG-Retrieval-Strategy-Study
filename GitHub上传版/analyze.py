"""Recompute tables from cached responses, or from the published prediction CSV."""
import argparse
import csv
import json
from collections import defaultdict
import numpy as np
from experiment import CACHE, METHODS, plan
from retrieve import OUT, SEED, load, grams
from metrics import score, normalize

def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def paired(x,y,clusters):
    d=np.array(x)-np.array(y)
    labels,ids=np.unique(clusters,return_inverse=True)
    sums=np.bincount(ids,weights=d)
    counts=np.bincount(ids)
    rng=np.random.default_rng(SEED)
    values=[]
    for _ in range(100):
        i=rng.integers(len(labels),size=(100,len(labels)))
        values.extend(sums[i].sum(axis=1)/counts[i].sum(axis=1))
    lo,hi=np.percentile(values,[2.5,97.5])
    return dict(win=int(sum(d>0)),loss=int(sum(d<0)),delta=100*d.mean(),low=100*lo,high=100*hi)

def analyze(cache=False):
    jobs,design=plan()
    docs,rows=load()
    qa={q["query_id"]:q for _,q in rows}
    rank=json.loads((OUT/"ranking.json").read_text())
    sample=json.loads((OUT/"sample.json").read_text())
    if cache:
        predictions=[{"uid":uid,**json.loads((CACHE/(uid+".json")).read_text(encoding="utf8"))}
                     for uid in jobs]
        for p in predictions:
            usage=p.pop("usage")
            for k in ["prompt_tokens","completion_tokens","prompt_cache_hit_tokens"]:
                p[k]=usage[k]
        write_csv("predictions.csv",predictions)
    with (OUT/"predictions.csv").open(encoding="utf-8-sig") as f:
        pred={p["uid"]:p for p in csv.DictReader(f)}
    assert set(pred)==set(jobs)
    assert {p["model"] for p in pred.values()}=={"deepseek-flash"}
    detail=[]
    groups=defaultdict(dict)
    for row in design:
        q=row["qid"]
        p=pred[row["uid"]]
        em,f1=score(p["prediction"],qa[q]["answers"])
        item=dict(**row,hit=int(row["gold"] in row["docs"]),em=em,f1=f1,
                  answer=p["prediction"],tokens=int(p["prompt_tokens"]))
        detail.append(item)
        groups[row["group"]][q]=item
    write_csv("details.csv",detail)
    retrieval=[]
    for m in METHODS:
        r=np.array([v[m]["rank"] for v in rank.values()])
        retrieval.append(dict(method=m,**{"R"+str(k):100*np.mean(r<=k) for k in [1,3,5,10]},
                              MRR=np.mean(1/r)))
    write_csv("retrieval.csv",retrieval)
    summary=[]
    for name,g in groups.items():
        items=[g[q] for q in sample]
        summary.append(dict(group=name,n=len(items),hit=sum(i["hit"] for i in items),
                            correct=sum(i["em"] for i in items),
                            hit_wrong=sum(i["hit"]*(1-i["em"]) for i in items),
                            miss_right=sum((1-i["hit"])*i["em"] for i in items),
                            EM=100*np.mean([i["em"] for i in items]),
                            F1=100*np.mean([i["f1"] for i in items]),
                            tokens=np.mean([i["tokens"] for i in items])))
    write_csv("summary.csv",summary)
    disagree=[q for q,v in rank.items() if len({v[m]["top"][0] for m in METHODS})>1]
    comparisons=[]
    for scope,queries in [("sample",sample),("disagree",disagree),("all",list(rank))]:
        pairs=[("bm25@1","bge@1"),("rrf@1","bm25@1"),("rrf@1","bge@1")]
        if scope=="sample":
            pairs += [(m+"@3",m+"@1") for m in METHODS]+[("bm25@1","closed"),("oracle","bm25@1")]
        for a,b in pairs:
            # Uncalled questions have identical Top-1 prompts. Their paired difference is zero.
            # Neither placeholder is ever used to compute an absolute accuracy.
            x,y=[],[]
            for q in queries:
                if q not in groups[a]:
                    assert scope=="all" and q not in disagree
                    x.append(0)
                    y.append(0)
                else:
                    x.append(groups[a][q]["em"])
                    y.append(groups[b][q]["em"])
            comparisons.append(dict(scope=scope,a=a,b=b,n=len(x),
                **paired(x,y,[rank[q]["gold"] for q in queries])))
    write_csv("paired.csv",comparisons)
    # Post-hoc stratification uses the gold text for analysis only.
    vocab=[set(grams(d["context_text"])) for d in docs]
    bins=[[] for _ in range(4)]
    for i,item in rows:
        terms=set(grams(item["query_text"]))
        ratio=len(terms & vocab[i])/max(1,len(terms))
        bins[min(int(4*ratio),3)].append(item["query_id"])
    stratified=[]
    for j,ids in enumerate(bins):
        changed=[q for q in ids if q in disagree]
        net=sum(groups["bm25@1"][q]["em"]-groups["bge@1"][q]["em"] for q in changed)
        stratified.append(dict(lower=j/4,n=len(ids),**{
            m:100*np.mean([rank[q][m]["rank"]==1 for q in ids]) for m in METHODS},
            net=net,delta=100*net/len(ids)))
    write_csv("overlap.csv",stratified)
    print("overlap",stratified)
    from collections import Counter
    print("BM25 hit1,hit3,EM1,EM3",Counter(tuple(groups[g][q][k]
        for k in ("hit","em") for g in ("bm25@1","bm25@3")) for q in sample))
    print("closed abstentions",sum(groups["closed"][q]["answer"]=="无法确定" for q in sample))
    print("Oracle errors containing reference",sum(
        not groups["oracle"][q]["em"] and any(normalize(a) in normalize(groups["oracle"][q]["answer"])
        for a in qa[q]["answers"]) for q in sample))
    print("usage",len(pred),{k:sum(int(p[k]) for p in pred.values())
                            for k in ("prompt_tokens","completion_tokens","prompt_cache_hit_tokens")})
    for f in ("retrieval","summary","paired"):
        print((OUT/(f+".csv")).read_text(encoding="utf-8-sig"))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--from-cache",action="store_true")
    analyze(parser.parse_args().from_cache)
