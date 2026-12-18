import argparse
import numpy as np
import torch
import mlflow
from common import read, seed, Adapter, digest
encoding=read("artifacts/encoding.jsonl")[0]
assert encoding["assets_sha256"]==digest("data/assets.jsonl"), "Re-run encode.py after manifest edits"
assert encoding["queries_sha256"]==digest("data/queries.jsonl"), "Re-run encode.py after label edits"

p=argparse.ArgumentParser(); p.add_argument("--rank",type=int,default=64); p.add_argument("--epochs",type=int,default=30)
p.add_argument("--seed",type=int,default=42); p.add_argument("--lr",type=float,default=1e-3); p.add_argument("--temperature",type=float,default=.07); p.add_argument("--output",default="artifacts/head.pt"); a=p.parse_args()
seed(a.seed); assets=read("data/assets.jsonl"); queries=read("data/queries.jsonl")
train_ids=[i for i,r in enumerate(assets) if r["split"]=="train"]
lookup={assets[i]["asset_id"]:j for j,i in enumerate(train_ids)}
train_q=[i for i,q in enumerate(queries) if q["split"]=="train" and q["modality"]=="text"]
assert train_q, "Author reviewed training queries first"
G=torch.tensor(np.load("artifacts/gallery.npy")[train_ids]); Q=torch.tensor(np.load("artifacts/queries.npy")[train_q])
target=torch.zeros(len(train_q),len(train_ids))
for j,i in enumerate(train_q):
    for uid in queries[i]["positives"]: target[j,lookup[uid]]=1
assert (target.sum(1)>0).all()
target/=target.sum(1,keepdim=True)
head=Adapter(G.shape[1],a.rank); opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.01)
mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment("asset-retrieval")
with mlflow.start_run(run_name="train-shared-residual"):
    mlflow.log_params(vars(a)); mlflow.log_param("queries_sha",digest("data/queries.jsonl"))
    for epoch in range(a.epochs):
        losses=[]
        for idx in torch.randperm(len(Q)).split(256):
            logits=head(Q[idx])@head(G).T/a.temperature
            loss=-(target[idx]*logits.log_softmax(1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        mlflow.log_metric("loss",float(np.mean(losses)),step=epoch)
    torch.save(dict(state_dict=head.state_dict(),rank=a.rank),a.output)
    mlflow.log_artifact(a.output)
# Choose epoch count/rank/lr on validation; never use test scores for selection.
