from collections import defaultdict
from pathlib import Path
from common import read
assets=read("data/assets.jsonl"); queries=read("data/queries.jsonl")
assert len(assets)>=5000
byid={r["asset_id"]:r for r in assets}; assert len(byid)==len(assets)
groups=defaultdict(set)
for r in assets:
    groups[r["group_id"]].add(r["split"]); assert Path(r["image"]).exists()
assert all(len(v)==1 for v in groups.values()), "Duplicate group crosses splits"
assert len({q["query_id"] for q in queries})==len(queries)
qgroups=defaultdict(set)
for q in queries:
    assert q["modality"] in {"text","image"}
    assert q["split"] in {"train","val","test"}
    assert q["positives"] and len(q["positives"])==len(set(q["positives"]))
    assert set(q["positives"])<=set(byid)
    assert not set(q["positives"]) & set(q.get("exclude_ids",[]))
    assert all(byid[uid]["split"]==q["split"] for uid in q["positives"])
    qgroups[q["group_id"]].add(q["split"])
    if q["modality"]=="image":
        assert Path(q["image"]).exists()
        assert q["image"] not in {r["image"] for r in assets}, "Use an independent reference view"
assert all(len(v)==1 for v in qgroups.values())
print("Structural checks passed. Human label and near-duplicate audit still required.")
