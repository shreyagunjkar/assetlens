from pathlib import Path
import csv,json
root=Path('.')
# Keep the requested stage-by-stage mentoring material without presenting it as current run status.
guide=root/'MENTOR_GUIDE.md'
if not guide.exists():
    previous=Path('README.md').read_text()
    guide.write_text('> Historical stage-by-stage teaching guide. The executed protocol, numbers, current commands and deployment status in README.md take precedence. The current benchmark uses public category labels; the human attribute benchmark below is a future extension.\n\n'+previous)
rows=list(csv.DictReader(open('results/comparison.csv')))
def table(models):
    lines=['| Model | Modality | R@1 | R@5 | R@10 | MRR |','|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['model'] in models: lines.append('| '+r['model']+' | '+r['modality']+' | '+' | '.join(f'{float(r[k]):.4f}' for k in ['recall@1','recall@5','recall@10','mrr'])+' |')
    return '\n'.join(lines)
api=json.loads(Path('results/api-benchmark.json').read_text()); env=json.loads(Path('results/environment.json').read_text());flat=json.loads(Path('artifacts/flat-benchmark.json').read_text());hnsw=json.loads(Path('artifacts/hnsw-benchmark.json').read_text())
readme='''# AssetLens · multimodal 3D asset retrieval

Search **6,599 public 3D assets** with a text description or reference image. Compare lexical retrieval, frozen CLIP and lightweight PyTorch adaptation under category-disjoint evaluation.

[Public results explorer](https://shreyagunjkar.github.io/assetlens/) · [Deploy on free Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=shreyagunjkar/assetlens&branch=main&mainModule=demo.py) · [Download inference artifacts](https://github.com/shreyagunjkar/assetlens/releases/tag/data-v1)

**Status:** collection, embedding extraction, five training runs, both ablations, held-out evaluation, FAISS/API benchmarks, and 12 tests have completed locally. The public explorer serves saved results; it does not run arbitrary inference. The full Streamlit app is deployment-ready but requires the owner's personal GitHub login to Community Cloud. No paid cloud resources have been provisioned.

**Scope:** embeddings represent rendered previews, not geometric or physical properties. Ground truth comes from public Objaverse-LVIS categories and source-geometry identity; these are **not human-reviewed attribute labels**. This distinction is a core limitation, not a hidden annotation claim.

## Research question and result

Does a small shared adapter generalize to unseen categories and independently rendered image queries?

Validation MRR selected a **rank-16 residual adapter with 16,384 trainable parameters**. On the test set, text MRR was **0.8006 vs 0.7994** for frozen CLIP, and image Recall@10 was **40% vs 34%** on 50 queries. The small text gain is inconclusive: its paired 95% cluster-bootstrap interval is **[-0.0396, +0.0437]**. Image Recall@10's +6 percentage point difference has interval **[0, +13.33] points** and needs a larger benchmark.

The selected adapter slightly **reduced text Recall@10**, from 53.71% to 53.46%. A temperature ablation reached 58.81% test text Recall@10 but was not selected: model selection used validation MRR before test evaluation. We retain this result without changing the criterion after seeing test scores.

## Architecture

```mermaid
flowchart LR
    A[Public asset preview] --> C[Frozen OpenCLIP]
    B[Text or reference image] --> C
    C --> D[Shared residual adapter]
    D --> E[Normalized 512D features]
    E --> F[Persistent FAISS worker]
    F --> G[FastAPI or Streamlit]
    H[MLflow] -. parameters / metrics / artifacts .-> D
```

CLIP is ViT-B-32 with `laion2b_s34b_b79k` weights. Both modalities use a shared residual head: `normalize(x + W_up ReLU(W_down x))`. Zero-initializing the up-projection starts at the frozen baseline. Training uses public category prompts, multi-positive soft-target cross entropy, all training assets as candidates, AdamW, learning rate 0.001, temperature 0.07, batch 256 and 15 epochs. Rank16 is the validation-selected configuration.

## Data and evaluation protocol

- **6,613** previews were downloaded from the first **24** Objaverse metadata shards. After blank/exact-duplicate filtering, **6,599** remain across **1,069** LVIS categories. This is a shard-limited, license-filtered sample, not a representative sample of all Objaverse.
- Collection admits historical metadata licenses `by` and `cc0`, records source/creator/thumbnail URL and download time, and skips age-restricted flags. Original asset files are not bundled for public inference.
- Perceptual duplicate candidates with matching aHash+dHash signatures are grouped conservatively. This is automated candidate grouping, **not a complete manually audited family split**. Public category labels themselves may be noisy.
- Categories and duplicate-connected category groups are assigned to train/validation/test using seed 42. Asset counts: **4,471 / 465 / 1,663**. Evaluation always searches the **full fixed 6,599-asset gallery**.
- **1,659 text queries** use three fixed prompts for each of 553 categories having at least five assets. Train/validation/test text counts: **1,128 / 105 / 426**. Relevant assets are all gallery members with the query's public category label. These are category prompts, not free-form human attribute queries.
- **100 image queries** use independently projected source geometry: 50 validation and 50 test. Each has one exact source-asset positive. These new renders reuse no indexed pixels, but use a simple orthographic painter renderer with flat face colors; appearance, camera quality and renderability cause selection/domain bias. They are not photorealistic photographs.
- Total query counts: **1,759**, including **476 test queries**. Training supervision is text-only; image tests assess transfer through the shared adapter.
- Query paraphrases are grouped by category for **1,000-draw cluster bootstrap**. Model differences use paired sampling of the same category clusters. Three-seed repetitions apply to **rank64/temp0.07**, not the selected rank16 configuration.

See [ATTRIBUTION.csv](ATTRIBUTION.csv), [dataset statistics](results/dataset.json), [frozen query counts](results/run_summary.json), [paired intervals](results/paired_intervals.json), and the checksum-verified artifact release. Raw manifests and queries are included in the release. CLIP pretraining overlap cannot be fully ruled out.

## Results

Recall@k is the fraction of all labelled relevant assets in the top k. Hit@k measures whether any relevant asset appears. MRR uses the first relevant asset's full rank. A category with more than ten positives cannot achieve Recall@10=1. Image queries each have a single identity positive, so their Hit@k and Recall@k coincide. Text and image results measure different tasks and should not be averaged.

'''+table({'tfidf','clip','rank16'})+'''

![Model comparison](results/comparison.png)

### Two controlled ablations

Capacity and temperature vary one factor at a time relative to rank64/temp0.07. All use seed 42, identical training data, 15 epochs and learning rate 0.001.

'''+table({'rank64','rank16','temp002'})+'''

Rank16 reduces head size by **75%** versus rank64 (16,384 vs 65,536 parameters). Rank64/temp0.07 seeds 42/43/44 yield text Recall@10 **0.5414 ± 0.0031** and MRR **0.7830 ± 0.0097** (sample standard deviation). Stability is only measured for that configuration. The larger head's seed-42 MRR regresses versus frozen CLIP; additional capacity did not guarantee better generalization.

All category scores, query counts, individual metrics, intervals and MLflow run IDs are checked into [results](results). [Macro-category scores](results/category_macro.csv) complement query-averaged scores; small categories have limited independent evidence.

![Category breakdown](results/categories.png)

## Error analysis

The selected model misses the exact asset in **30/50 image queries** at rank 10 and **42/50** at rank 1. Text category retrieval has no relevant top-10 result for **11/426** queries and misses at rank 1 for **131/426**.

![Failure contact sheet](results/failures-1.jpg)

The sheet shows a query render in the first column and its top five indexed previews. Observed examples show flat, gray rectangular query shapes retrieving mail slots, shower curtains, wristbands and mattresses. A thin irregular render retrieves maps, parchment and foil. These support a **silhouette/appearance confounding hypothesis**: the software render removes texture and reduces distinctive objects to generic shapes. The current evidence is qualitative and does not establish causality. A controlled textured-render versus flat-render ablation is the next experiment.

A separate render contact sheet shows apparent public-label mismatches, including a fan-shaped model under `water_ski` and a turtle-shaped model under `beef_(food)`. These indicate label noise, not necessarily model failure. We retain the benchmark's public labels and disclose this rather than correcting test labels after viewing scores. No human-review or inter-rater agreement claim is made.

The files named `error_review.jsonl` are **review worksheets**; their initially empty reason fields are not completed annotations. [error_counts.json](results/error_counts.json) contains measured counts, and [failures-2.jpg](results/failures-2.jpg) provides additional examples. A manually adjudicated attribute benchmark remains future work.

## Engineering measurements

Measured on **Apple M5 MacBook Air, 10 CPU cores, 24 GB RAM**. Offline feature extraction uses MPS; application inference uses CPU with four PyTorch threads. FAISS uses one thread in its own persistent worker to avoid conflicting macOS OpenMP libraries. The worker adds serialization/IPC overhead already included in the end-to-end API figures.

| Component | p50 ms | p95 ms | Scope |
|---|---:|---:|---|
'''+f'| Exact FAISS | {flat["p50_ms"]:.3f} | {flat["p95_ms"]:.3f} | warm batch 1, search only |\n'+f'| HNSW | {hnsw["p50_ms"]:.3f} | {hnsw["p95_ms"]:.3f} | warm batch 1, search only |\n'+f'| Text API | {api["text"]["client_p50_ms"]:.2f} | {api["text"]["client_p95_ms"]:.2f} | loopback HTTP, encoding + worker search |\n'+f'| Image API | {api["image"]["client_p50_ms"]:.2f} | {api["image"]["client_p95_ms"]:.2f} | loopback HTTP, upload + encoding + worker search |\n'+'''
API benchmarks use **20 warmups + 200 timed requests per modality**, batch 1 and concurrency 1. They are **local warm measurements, not cloud latency or a throughput/SLA claim**. Warm-cache startup was 3.07 seconds; uncached model download time was not benchmarked.

The exact index is **12.89 MiB** serialized; HNSW is **14.60 MiB**. HNSW returned **99.61% exact top-10 neighbour overlap** at efSearch=64/M=32, reducing index-only p95 by about 0.115 ms. This overlap metric is not ground-truth relevance recall. Exact search remains the deployed choice because encoder latency dominates and the absolute index benefit is small.

API parent RSS was **1,028.1 MiB**, plus **63.5 MiB** for the worker, excluding any additional Streamlit process. Process RSS is not index memory. [Raw API benchmark](results/api-benchmark.json), [environment](results/environment.json), and [verification](results/verification.json) accompany these claims. No concurrent-load, cold-download or cloud benchmarks have been run.

## Run the demo

Use Python **3.12**. A clean deployment downloads a **155 MB** checksum-verified public release bundle on first launch and the pretrained weights from Hugging Face without requiring the employer organization. Dataset/model hosting availability can still affect startup.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
streamlit run demo.py
```

The default Streamlit mode embeds the inference engine directly; a separate API is optional. For the API:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
# Another terminal:
API_URL=http://127.0.0.1:8000 streamlit run demo.py
```

Routes: `GET /health`, `POST /search/text` with `{"text":"a chair","k":10}`, `POST /search/image` with multipart field `file`. API documentation is at `/docs`. The API validates blank text, k, image decoding and upload size. Application code does not persist uploaded query images. A public API still needs ingress rate limits and HTTPS.

**Free personal hosting:** connect your personal GitHub account to [Streamlit Community Cloud](https://share.streamlit.io/) and deploy repository `shreyagunjkar/assetlens`, branch `main`, entrypoint `demo.py`, Python 3.12. Do not set API_URL for standalone mode. No employer login, HF token, GPU, paid API or credit card is needed for this deployment route. Community Cloud has resource limits; actual cloud fit/startup still needs verification. The local engine currently needs roughly 1.1 GiB plus Streamlit overhead.

The public GitHub Pages explorer has recorded example queries and results only. It is explicitly distinct from the full inference app. Docker and Compose files are provided, but container execution has not been tested because this machine's Docker daemon is unavailable. `render.yaml` is an **optional paid** alternative and is not needed for the free path.

## Reproduce the experiments

All commands run from the repository root. The public collection/model downloads require internet. Seed 42 fixes splits and initial training; repetitions use 43 and 44.

```bash
python collect.py --n 6000 --shards 60
python prepare.py
python render_queries.py --per-split 50
python filter_references.py
python encode.py             # auto MPS when available, otherwise CPU
python validate.py
python experiments.py        # validation selection precedes test scoring
python report.py
python verify.py             # tests + loopback API benchmark
python final_checks.py       # tests, environment and MLflow export
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

`experiments.py` resumes completed outputs by filename. Use a clean output directory/version when changing data, parameters or code; do not mix a new manifest with old checkpoints. Collection samples at shard boundaries, so a 6,000 target can produce more than 6,000 assets. Historical thumbnail URLs can expire. For exact v1 evaluation, use the released manifests/reference images and fixed checkpoints rather than resampling live data. To recompute embeddings after downloading the bundle: `python encode.py`, then `python experiments.py`.

The v1 inference bundle contains previews, reference renders, manifests, selected index and checkpoints. It excludes source geometry and cached metadata; recreate these using the public downloader/render scripts if rerendering. Input hashes enforce alignment between manifest order, features and index; model-weight hashes are generated by `cache_model.py`. The lockfile captures the actually installed environment, but its Linux/container portability is not yet verified.

**12 tests passed**, including real-artifact text/image API tests, invalid inputs, thumbnail serving, FAISS-versus-NumPy agreement with PyTorch loaded, and a Streamlit form search. Metric tests check multi-positive recall and MRR. Native library isolation is a tested engineering decision, not a duplicate-library override.

## Seven-stage implementation map

| Stage | Implementation and README evidence |
|---|---|
| 1. Data | `collect.py`, `prepare.py`, `render_queries.py`, `validate.py`; Data and evaluation protocol above |
| 2. Baselines | `encode.py`, `evaluate.py`; TF-IDF/frozen CLIP results |
| 3. Adaptation | `common.py`, `train.py`; PyTorch shared residual head |
| 4. Evaluation | `metrics.py`, `evaluate.py`, `report.py`; intervals, ablations, category/error charts |
| 5. Engineering | `faiss_worker.py`, `faiss_backend.py`, `build_index.py`, `benchmark_api.py`; MLflow export |
| 6. Deployment | `api.py`, `demo.py`, `artifact_bootstrap.py`, Docker/Compose; free personal-account path |
| 7. Reproducibility | `requirements.lock.txt`, seeds, checksums, tests, artifact release |

[MENTOR_GUIDE.md](MENTOR_GUIDE.md) contains the original stage-by-stage plans, code commands and README writing prompts. Its suggested human annotation work is a future extension; the executed protocol and numbers in this README take precedence.

## Three resume bullets with measured numbers

- Built a text/image retrieval system over **6,599 public 3D assets**, evaluated on **476 held-out queries** with category-disjoint splits and public category/identity ground truth.
- Compared TF-IDF, frozen CLIP and **five PyTorch adapter training runs**; achieved **0.801 text MRR** with a **16,384-parameter** adapter and analyzed capacity/temperature ablations using **1,000-draw paired cluster bootstrap**.
- Engineered a FastAPI/Streamlit retrieval app with an isolated FAISS worker, measuring **13.4 ms text / 20.1 ms image local p95 latency** across **200 timed requests per modality**, with **12 passing tests** and **19 tracked MLflow runs**.

Do not replace “built” with “publicly deployed inference API” until the cloud deployment is actually running. Do not claim statistically reliable text improvement or human attribute annotations.

## 60-second interview explanation

“I built AssetLens to search public 3D assets using either text or a reference image. I collected 6,599 previews and evaluated on 476 held-out queries, separating categories across training and test. I compared TF-IDF and frozen CLIP, then trained a small shared PyTorch adapter over cached features. Validation selected a 16,384-parameter head. Its test text MRR was 0.801, almost unchanged from CLIP, while image Recall@10 was 40% versus 34% on 50 queries. I report uncertainty rather than claiming a decisive gain. Capacity and temperature ablations showed that the best model depends on the metric. I built FastAPI and Streamlit interfaces and isolated FAISS to resolve conflicting native libraries on macOS. Local p95 was 13.4 milliseconds for text. The main limitation is evaluation: public category labels and simple independent renders do not prove detailed attribute or geometric correctness.”

## Five tough interviewer questions

**1. Are your labels reliable enough to support your claims?**

“They support a public-category benchmark and an exact-source image benchmark, not human attribute relevance. I found apparent label mismatches and disclosed them. Multiple valid same-category assets are positives for text; image positives are exact source identity. I would add blinded attribute-level judgments and report inter-rater agreement before claiming real-world semantic relevance.”

**2. Why deploy rank16 if another setting had higher test Recall@10?**

“I selected rank16 using validation MRR before examining the test results. Switching to temperature 0.02 because it later scored better on test Recall@10 would leak test information into selection. I report that ablation transparently, keep the original criterion, and would use a fresh test set for a revised objective.”

**3. Did adaptation actually help?**

“Not decisively for text: MRR changed only from 0.7994 to 0.8006, with a paired interval spanning zero, and text Recall@10 fell slightly. Image Recall@10 improved by six points, but there are only 50 independent reference queries and its interval touches zero. The honest result is a promising image trend and an inconclusive text gain.”

**4. Why FAISS/HNSW for only 6,599 assets?**

“I use exact Flat search in the app. HNSW saved about 0.115 milliseconds in p95 search latency at 99.61% neighbour overlap, but encoding dominates the full request. The added approximation and memory offered little application benefit. FAISS runs in a persistent process because PyTorch and FAISS bundled conflicting OpenMP runtimes on my Mac; I tested worker results against NumPy.”

**5. What would you improve first?**

“The evaluation data. Public category prompts are too narrow for attribute-level claims, and gray renders remove texture cues. I would collect independent textured views, label held-out compositional queries, cluster real model families with manual audit, and compare textured versus flat renders under the same protocol. I would then measure cloud latency and concurrent load rather than extrapolating local warm timings.”

## Attribution and references

Code in this repository is MIT-licensed; source assets retain their own licenses. The Objaverse dataset as a whole is ODC-By; included asset records use historical CC-BY or CC0 metadata. Each result links to its original source and creator, and [ATTRIBUTION.csv](ATTRIBUTION.csv) lists the full gallery. AssetLens is independently built from public data and has no NVIDIA or employer affiliation.

- [Objaverse](https://objaverse.allenai.org/objaverse-1.0/) and [dataset license](https://huggingface.co/datasets/allenai/objaverse)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [FAISS](https://github.com/facebookresearch/faiss)
- [MLflow](https://mlflow.org/docs/latest/ml/tracking/)
- [Free Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)
'''
Path('README.md').write_text(readme)
assets=[json.loads(x) for x in Path('data/assets.jsonl').read_text().splitlines()]
with open('ATTRIBUTION.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(['asset_id','creator','license','source','thumbnail_url'])
    for r in assets:w.writerow([r['asset_id'],r['creator'],r['license'],r['source'],r['thumbnail_url']])
print('Wrote final README and full attribution')
