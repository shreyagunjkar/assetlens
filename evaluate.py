import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from common import read, project, digest
encoding=read("artifacts/encoding.jsonl")[0]
assert encoding["assets_sha256"]==digest("data/assets.jsonl"), "Re-run encode.py after manifest edits"
assert encoding["queries_sha256"]==digest("data/queries.jsonl"), "Re-run encode.py after label edits"

from metrics import score
p=argparse.ArgumentParser(); p.add_argument("--method",choices=["tfidf","clip","adapter"],default="clip")
p.add_argument("--split",choices=["val","test"],default="val"); p.add_argument("--checkpoint",default="artifacts/head.pt")
p.add_argument("--name"); a=p.parse_args(); assets=read("data/assets.jsonl"); queries=read("data/queries.jsonl")
ids=[x["asset_id"] for x in assets]; selected=[(i,q) for i,q in enumerate(queries) if q["split"]==a.split]
if a.method=="tfidf":
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    # Gallery metadata is available at inference, so indexing all gallery items is permitted.
    gallery=vec.fit_transform([r["metadata"] for r in assets])
else:
    ck=a.checkpoint if a.method=="adapter" else None
    gallery=project(np.load("artifacts/gallery.npy"),ck)
    qvec=project(np.load("artifacts/queries.npy"),ck)
rows=[]; errors=[]
for i,q in selected:
    if a.method=="tfidf":
        if q["modality"]!="text": continue
        sims=(vec.transform([q["text"]])@gallery.T).toarray()[0]
    else: sims=qvec[i]@gallery.T
    excluded=set(q.get("exclude_ids",[]))
    order=[ids[j] for j in np.argsort(-sims,kind="stable") if ids[j] not in excluded]
    rows.append(dict(query_id=q["query_id"],group_id=q["group_id"],category=q["category"],
        modality=q["modality"],**score(order,q["positives"])))
    errors.append(dict(query_id=q["query_id"],query=q.get("text",q.get("image")),
        positives=q["positives"],top10=order[:10],failure_reason="",review_notes=""))
if not rows: raise ValueError("No eligible queries")
df=pd.DataFrame(rows); cols=[c for c in df if c.startswith(("recall@","hit@")) or c=="mrr"]
name=a.name or f"{a.method}-{a.split}"; out=Path("results")/name; out.mkdir(parents=True,exist_ok=True)
df.to_csv(out/"per_query.csv",index=False)
category=df.groupby(["modality","category"])[cols].mean()
category["queries"]=df.groupby(["modality","category"]).size()
category.to_csv(out/"categories.csv")
summary=df.groupby("modality")[cols].mean(); summary.to_csv(out/"summary.csv")
summary[["recall@1","recall@5","recall@10","mrr"]].plot.bar(rot=0).get_figure().savefig(out/"metrics.png",bbox_inches="tight")
# Cluster bootstrap preserves dependencies among paraphrases of the same intent/asset group.
rng=np.random.default_rng(42); ci={}
for modality, part in df.groupby("modality"):
    grouped=part.groupby("group_id")[cols].sum()
    counts=part.groupby("group_id").size().to_numpy()
    indices=rng.integers(len(grouped),size=(1000,len(grouped)))
    draws=grouped.to_numpy()[indices].sum(1)/counts[indices].sum(1)[:,None]
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    ci[modality]={c:[float(l),float(h)] for c,l,h in zip(cols,lo,hi)}
(out/"intervals.json").write_text(json.dumps(ci,indent=2))
from common import write
write(out/"error_review.jsonl",errors)
mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment("asset-retrieval")
with mlflow.start_run(run_name=name):
    mlflow.log_params(dict(method=a.method,split=a.split,seed=42,assets_sha=digest("data/assets.jsonl"),queries_sha=digest("data/queries.jsonl")))
    for modality,row in summary.iterrows():
        for metric,value in row.items(): mlflow.log_metric(f"{modality}_{metric}".replace("@","_at_"),value)
    if a.method=="adapter": mlflow.log_param("checkpoint_sha",digest(a.checkpoint))
    mlflow.log_artifacts(str(out))
print(summary)
