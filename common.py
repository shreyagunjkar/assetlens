import hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
threadpool_limits(4)
from torch import nn
SEED=42
MODEL="ViT-B-32"
PRETRAINED="laion2b_s34b_b79k"
def seed(value=SEED):
    torch.set_num_threads(4)
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.use_deterministic_algorithms(True)
def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r)+"\n" for r in rows))
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
class Adapter(nn.Module):
    def __init__(self, d=512, rank=64):
        super().__init__()
        self.down=nn.Linear(d, rank, bias=False)
        self.up=nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self, x):
        return nn.functional.normalize(x + self.up(torch.relu(self.down(x))), dim=-1)
def load_clip():
    import open_clip
    model, _, transform=open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    return model.eval(), transform, open_clip.get_tokenizer(MODEL)
def project(x, checkpoint=None):
    if not checkpoint: return norm(x).astype("float32")
    state=torch.load(checkpoint, map_location="cpu", weights_only=True)
    head=Adapter(x.shape[1], state["rank"])
    head.load_state_dict(state["state_dict"]); head.eval()
    with torch.no_grad(): return head(torch.from_numpy(x).float()).numpy()
