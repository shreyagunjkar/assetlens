import io, time
import psutil
import numpy as np
import torch
from faiss_backend import FaissClient
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from common import read, load_clip, project, digest, Adapter
from artifact_bootstrap import ensure_artifacts
ensure_artifacts()
torch.set_num_threads(4)
app=FastAPI(title="AssetLens API",version="1.0"); assets=read("data/assets.jsonl")
config=read("artifacts/index-config.jsonl")[0]
assert config["assets_sha"]==digest("data/assets.jsonl")
assert config["index_sha"]==digest("artifacts/flat.faiss")
if config["checkpoint"]: assert config["checkpoint_sha"]==digest(config["checkpoint"])
index=FaissClient("artifacts/flat.faiss")
model, transform, tokenize=load_clip()
head=None
if config["checkpoint"]:
    state=torch.load(config["checkpoint"],map_location="cpu",weights_only=True)
    head=Adapter(512,state["rank"]); head.load_state_dict(state["state_dict"]); head.eval()
app.mount("/images",StaticFiles(directory="data/images"),name="images")
class Query(BaseModel):
    text: str=Field(min_length=1,max_length=500)
    k: int=Field(default=10,ge=1,le=50)
def search(vector,k):
    if head is None: q=project(vector)
    else:
        with torch.inference_mode(): q=head(torch.tensor(vector).float()).numpy()
    scores, positions=index.search(q,min(k,len(assets)))
    return [dict(name=assets[i].get("name",assets[i]["asset_id"]),category=assets[i]["categories"][0],asset_id=assets[i]["asset_id"],score=float(s),source=assets[i]["source"],
        license=assets[i]["license"],creator=assets[i]["creator"],
        thumbnail="/images/"+assets[i]["image"].split("/")[-1]) for s,i in zip(scores[0],positions[0])]
@app.get("/health")
def health():
    proc=psutil.Process()
    return {"assets":index.ntotal,"status":"ok","rss_bytes":proc.memory_info().rss,
        "worker_rss_bytes":sum(p.memory_info().rss for p in proc.children() if p.is_running())}
@app.post("/search/text")
def text(query:Query):
    t=time.perf_counter()
    if not query.text.strip(): raise HTTPException(422,"Description must contain text")
    with torch.inference_mode(): v=model.encode_text(tokenize([query.text]),normalize=True).numpy()
    return dict(results=search(v,query.k),server_ms=(time.perf_counter()-t)*1000)
@app.post("/search/image")
def image(file:UploadFile=File(...)):
    t=time.perf_counter(); content=file.file.read(10_000_001)
    if len(content)>10_000_000: raise HTTPException(413,"Image exceeds 10MB")
    try:
        with Image.open(io.BytesIO(content)) as im:
            if im.width*im.height>20_000_000: raise ValueError("Too many pixels")
            batch=transform(im.convert("RGB")).unsqueeze(0)
    except (UnidentifiedImageError, OSError, ValueError) as e: raise HTTPException(400,"Invalid image") from e
    with torch.inference_mode(): v=model.encode_image(batch,normalize=True).numpy()
    return dict(results=search(v,10),server_ms=(time.perf_counter()-t)*1000)
