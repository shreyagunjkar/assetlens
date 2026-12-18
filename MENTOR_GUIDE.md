> Historical stage-by-stage teaching guide. The executed protocol, numbers, current commands and deployment status in README.md take precedence. The current benchmark uses public category labels; the human attribute benchmark below is a future extension.

# AssetLens: text and image retrieval for public 3D assets

Status: runnable starting scaffold, not a completed experiment. No collection, model training, retrieval evaluation, or cloud deployment has been executed. The included metric unit tests pass; Python files compile. Dependency ranges are starting constraints, not a tested lockfile.

Research question: Can a small shared residual adapter improve attribute-specific text retrieval over frozen CLIP on unseen 3D assets, without degrading reference-image retrieval?

The system searches 2D previews of 3D assets. It does not encode geometry or infer physical properties. An original contribution is the relevance benchmark, leakage controls, failure analysis and measured quality/latency tradeoffs.

## Setup and file map

Use Python 3.11 in a new environment. All commands below run from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -p test_metrics.py
```

Do not run `create_scaffold.py` again: it is the initial generator and would overwrite subsequent improvements. Source files in this folder are the working implementation.

| Stage | Code |
|---|---|
| 1 | collect.py, validate.py |
| 2 | encode.py, evaluate.py |
| 3 | common.py (Adapter), train.py |
| 4 | metrics.py, evaluate.py, test_metrics.py |
| 5 | build_index.py, benchmark_api.py; MLflow in train/evaluate |
| 6 | api.py, demo.py, Dockerfile, compose.yaml |
| 7 | requirements.txt, manifest checksums, seeds, saved reports |

## 1. Data and ground truth

Plan: target 6,000 downloaded previews to retain at least 5,000 after visual quality and duplicate review. Use Objaverse-LVIS categories to guide coverage. Downloading thumbnails avoids immediately needing Blender, a GPU renderer, or large geometry downloads. These previews can have different camera angles/backgrounds; document that domain variation.

```bash
python collect.py --n 6000
```

The downloader uses the public Objaverse API, round-robin category sampling, CC0/CC-BY filtering and per-asset provenance. Metadata thumbnail URLs can be stale. Inspect `data/download_failures.jsonl`; record both failed and successful counts. Download success and license filtering introduce selection bias. Collection saves progress but reruns start over; archive the manifest before rerunning. Add retries/backoff/resume before a larger collection.

Inspect at least 200 previews and all suspicious files. Exclude broken renders, overlays, multi-object scenes where relevance is ambiguous, and invisible objects. Save exclusion reasons. Report category counts and proportions before/after filtering. Categories may be multi-label.

Public availability does not make every asset unrestricted. Retain creator, source URL, individual license and attribution; verify the license record before public redistribution. Do not substitute confidential assets. Do not assume all ShapeNet or SimReady content has identical redistribution terms. Host only approved previews and retain attribution links; source asset files need not be redistributed.

### Leakage audit before annotation

1. Exact preview hashes are removed during collection.
2. Use perceptual hashes and nearest CLIP neighbours to identify likely duplicates; visually review candidates. Also inspect common creator/model families. Save a `duplicate_audit.csv` with compared IDs, decision, reviewer and rationale.
3. Give confirmed duplicates/variants one `group_id`; allocate entire groups to 70/10/20 train/validation/test splits using a seeded assignment. The downloader's UID splits are PROVISIONAL and do not perform near-duplicate clustering.
4. Freeze manifest v1. Do not allow asset families or query paraphrases across splits. No claims of leakage control until this audit is complete.

For independently sourced photos, check reference-image licensing too. Alternatively render an extra view from public asset geometry. A query image must be an independent view, never the exact indexed preview or a crop of it. Record acquisition method and camera/view difference. If you cannot obtain independent image queries, explicitly mark image evaluation incomplete.

### Query and annotation protocol

Target about 1,000 reviewed queries: 600 train, 150 validation, 250 test, spread across at least 20 sufficiently populated categories. Include both modalities; aim for 150 text and 100 image queries in test. These are targets, not observed counts. For test text, include generic category, shape/material/color, relational/functional and ambiguous descriptions. Mark a primary intent/category and difficulty. Avoid asserting invisible material or function.

Write `data/queries.jsonl`, one JSON object per line:

```json
{"query_id":"q001","group_id":"intent-group-001","split":"train","modality":"text","text":"a red chair with four legs and no armrests","category":"chair","positives":["REAL_ASSET_UID"],"exclude_ids":[],"label_source":"human","difficulty":"attribute"}
```

An independent image query uses `"modality":"image","image":"data/references/q002.jpg"` instead of text. Every positive ID must exist in the assets manifest. The validator deliberately rejects fabricated example IDs.

Build labels as follows:

- Write descriptions from visual inspection without copying asset titles/tags. Training captions are also reviewed; category templates alone are weak supervision.
- Define relevance as satisfying every visible constraint. Store an auxiliary qrels table with query_id, asset_id, grade (0 irrelevant, 1 partial, 2 exact), reviewer and rationale. Use grade 2 as positives for the primary metrics.
- Review every asset in the query's category and adjacent confusable categories, plus the top 50 pooled candidates from TF-IDF and frozen CLIP. Review adapter-only candidates before final scoring, blinded to model identity. Freeze labels before comparing final test scores.
- Pooling is incomplete relevance assessment. Report the candidate-pool protocol and judgment coverage. Call results **Recall against judged relevant assets**, not exhaustive catalog recall, unless you actually assess the full catalog for every query. Unjudged candidates are not known negatives; quantify how many appear in top 10.
- Have a second reviewer independently label 20% of query-candidate pairs. Report agreement and Cohen's kappa, then adjudicate disagreements. If working alone, do a delayed blind relabel and honestly call it intra-rater agreement.
- Choose sufficiently specific intents so all relevant assets can be assigned one group/split. If a newly found positive crosses splits, fix the grouping and rebuild before freezing. Never remove a valid match just to satisfy a split check.
- Tag a separate unanswerable set for future rejection experiments; do not include zero-positive queries in Recall/MRR or silently drop them after scoring.

```bash
python validate.py
python encode.py --batch 32
```

Encoding runs on CPU by default and caches normalized 512-dimensional OpenCLIP features. Model weights require network access. For speed, extend the encoder to CUDA with explicit device handling; keep CPU serving measurements separate. Record the downloaded model revision/file hashes. Re-encode after manifest or query edits; scripts check input hashes.

README text to replace after completing this stage:

> We retained [N] public assets across [C] categories after excluding [X] broken previews and [D] duplicates. [G] asset families were split at group level. Our benchmark contains [T/V/E] train/validation/test queries, including [I] independent reference images. Relevance was judged using [protocol], with [agreement] on [count] double-labelled pairs. Labels are [exhaustive/pool-based], so recall is interpreted accordingly.

## 2. Baselines

Plan: compare lexical metadata retrieval with frozen multimodal features under exactly the same gallery and query labels.

```bash
python evaluate.py --method tfidf --split val
python evaluate.py --method clip --split val
```

TF-IDF uses word unigrams/bigrams over asset names, descriptions and tags. It is a text baseline only; report N/A for image queries. It can legitimately win when an exact attribute appears in metadata. Fitting the vectorizer on gallery metadata is allowed because the gallery is indexed at inference. Test query text/labels must not enter that fitting step.

CLIP uses `ViT-B-32` with `laion2b_s34b_b79k`, normalized embeddings and cosine similarity. Freeze its weights. Image queries and gallery previews use the same preprocessing. Save model identifier, weight revision, image preprocessing and embedding dimension.

README text:

> TF-IDF achieved [R@10/MRR] for text. Frozen CLIP achieved [text R@10/MRR] and [image R@10/MRR]. TF-IDF performed better on [observed query type]; CLIP performed better on [observed query type]. These results use the same [N]-asset gallery.

## 3. Lightweight adaptation in PyTorch

Plan: freeze CLIP and train a shared residual adapter `normalize(x + W_up ReLU(W_down x))`. Initialize the up-projection to zero, so training begins at frozen CLIP. The head is shared across text and image vectors. At dimension 512 and rank 64 it has exactly 65,536 trainable parameters (no biases); verify with `sum(p.numel() for p in head.parameters())`.

The training code uses multi-positive soft-target contrastive cross entropy, a 0.07 temperature and the entire training gallery as negatives. This includes visually similar negatives without a mining stage. Remaining unlabeled positives become false negatives: improving judgments matters more than optimizer tricks.

```bash
python train.py --rank 64 --epochs 30 --seed 42 --output artifacts/head-r64-s42.pt
python evaluate.py --method adapter --split val --checkpoint artifacts/head-r64-s42.pt --name adapter-r64-s42-val
```

Choose rank, learning rate, temperature and training duration using validation only. Suggested small search: ranks {16,64}, epochs {10,30}, learning rates {0.0001,0.001}. Then repeat the chosen setting with seeds 42,43,44. Every command produces a distinct checkpoint; give evaluation runs distinct names too. Do not claim statistical independence across paraphrases.

The starter trains on text queries only and applies the shared head to image queries. This tests whether domain adaptation transfers, and might harm image retrieval. Measure that. A later extension can add reviewed image-query training pairs; do not describe that extension as already implemented.

README text:

> A [P]-parameter residual adapter changed text R@10 from [A] to [B] ([B-A] percentage points), while image R@10 changed from [C] to [D]. Across three seeds, [metric] was [mean ± standard deviation]. Validation selected [configuration]. The encoder remained frozen.

## 4. Rigorous evaluation, ablations and errors

Definitions for a query with ranked IDs and relevant set R:

- Recall@k = number of relevant assets in first k / |R|.
- Hit@k = 1 if any relevant asset occurs in first k, otherwise 0.
- Reciprocal rank = 1 / rank of first relevant result, using the full ranking; MRR averages it.

Report Recall@1/5/10 and MRR separately for text and image. Include Hit@k as a helpful operational metric. The scripts save per-query values, category means, 95% cluster-bootstrap intervals, a chart, and an error review sheet. Category tables need query counts beside scores when published; small categories can have unstable estimates. Report macro-category means as an additional view, since the default summary averages queries.

Run these two actual ablations on validation, then freeze the comparisons for test:

```bash
# Capacity ablation: same seed, epochs, learning rate and temperature.
python train.py --rank 16 --seed 42 --output artifacts/head-r16.pt
python evaluate.py --method adapter --split val --checkpoint artifacts/head-r16.pt --name rank16-val
# Temperature ablation: same architecture and every other setting.
python train.py --rank 64 --temperature 0.02 --seed 42 --output artifacts/head-t002.pt
python evaluate.py --method adapter --split val --checkpoint artifacts/head-t002.pt --name temp002-val
```

Compare each against rank64/temperature0.07 with matching training settings. Explain changes in quality, overfitting and stability. A null result is useful. Do not call baseline-versus-improved model the only ablation.

Use paired cluster bootstrap for the *difference* between models: join per-query CSVs on query_id, calculate each query's score difference, resample whole group_id clusters jointly 1,000 times, and report its 2.5/97.5 percentiles. The starter's intervals are individual-model intervals; overlapping intervals alone do not test a paired difference.

Only after freezing all choices:

```bash
python evaluate.py --method tfidf --split test
python evaluate.py --method clip --split test
python evaluate.py --method adapter --split test --checkpoint artifacts/head-r64-s42.pt --name adapter-final-test
```

Use the validation-selected checkpoint instead if a different configuration won. Evaluate each predeclared ablation on test once; keep test labels out of all retraining decisions. The fixed gallery includes all asset splits; query targets in validation/test belong to held-out asset groups. State this explicitly. It assesses unseen target assets with a mixed gallery. A disjoint-category test is a separate, harder benchmark, not implied here.

README result table (do not fill with invented numbers):

| Model | Modality | Queries | R@1 | R@5 | R@10 | MRR | 95% CI for R@10 |
|---|---|---:|---:|---:|---:|---:|---|
| TF-IDF | text | pending | pending | pending | pending | pending | pending |
| Frozen CLIP | text | pending | pending | pending | pending | pending | pending |
| Adapter | text | pending | pending | pending | pending | pending | pending |
| Frozen CLIP | image | pending | pending | pending | pending | pending | pending |
| Adapter | image | pending | pending | pending | pending | pending | pending |

| Ablation | Text R@10 | Image R@10 | MRR | Trainable parameters | Interpretation |
|---|---:|---:|---:|---:|---|
| Rank 16 vs 64 | pending | pending | pending | 16,384 vs 65,536 | pending |
| Temperature 0.02 vs 0.07 | pending | pending | pending | 65,536 each | pending |

Review at least 50 failed queries and 20 successes. Label failures with a primary reason and optional secondary reasons: viewpoint/occlusion, color/background shortcut, shape confusion, material ambiguity, metadata mismatch, rare category, incorrect/incomplete labels. Report counts and denominators. Show 8–12 query/result contact sheets, including adapter regressions. Plot per-category R@10 and model differences, not only overall scores.

README text:

> The dominant failure was [reason], accounting for [n/N] reviewed failures. [Evidence/examples] suggest [mechanism]. The adapter helped [slice] but regressed on [slice]. We propose [specific next experiment] to test that explanation. Bootstrap confidence intervals resample [unit], preserving query dependence.

## 5. FAISS, benchmarks and MLflow

Plan: start with exact inner-product FAISS. At this scale approximate indexing may be unnecessary. Compare HNSW only as a measured tradeoff.

```bash
python build_index.py --checkpoint artifacts/head-r64-s42.pt
python build_index.py --checkpoint artifacts/head-r64-s42.pt --hnsw
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Both commands must use the same final checkpoint. Omit `--checkpoint` for the frozen baseline. The API serves the Flat index. HNSW is a benchmark comparison; changing its `efSearch` requires recording the new value. Index results are index-only warm batch-1 latency, not application latency. `ann_overlap_at10` compares approximate neighbours to exact neighbours; it is distinct from relevance recall.

Benchmark files include build time, p50/p95 latency, serialized size and process RSS. Process RSS includes Python, loaded arrays, both indexes and temporary query data; do not call it index memory or API memory. For index memory, serialized size is the starter proxy; measure process RSS in separate clean processes if comparing resident overhead. Measure the API's RSS independently as well.

Theoretical raw storage for 6,000 × 512 float32 vectors is 12,288,000 bytes = 11.72 MiB, excluding IDs, graph, model, metadata and software overhead. This is arithmetic, not a measured benchmark.

Start the API, then benchmark it:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
# In another terminal with the same environment:
python benchmark_api.py --url http://127.0.0.1:8000
```

This runs 20 warmups and 200 timed requests per available modality at concurrency 1. Client timing includes encoding, search and transport; server timing excludes request upload/parsing. Add load tests at concurrency 4 and 8, error rate and cold-start measurements for the deployed service. Record CPU/GPU, OS, RAM, threads, model precision, batch size and request mix. Never compare GPU encoding with CPU search without explaining the boundary.

MLflow logs training loss, hyperparameters, evaluation metrics and artifacts. Add Git commit, Python/package lock hash, actual model-weight hashes, hardware info, latency artifacts and benchmark configuration to the final experiment record. Keep MLflow local/private; publish exported reports rather than an unauthenticated tracking server.

README text:

> Flat search achieved [p50/p95] ms on [hardware] at batch 1. Full API latency was [p50/p95] ms for text and [p50/p95] for images at concurrency [c]. HNSW changed exact-neighbour overlap@10 to [v] at [latency/bytes]. We selected [index] because [measured tradeoff].

## 6. Public API and Streamlit demo

Locally, in separate terminals:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
streamlit run demo.py
# Or, after creating data and artifacts:
docker compose up --build
```

Routes: GET /health, POST /search/text with JSON {"text":"red chair","k":10}, POST /search/image as multipart field `file`. Image uploads are bounded and not intentionally saved. The demo fetches thumbnails server-side, allowing a private internal API URL in Compose.

Cloud plan: put the API container and demo on a small Linux VM using Docker Compose. Upload only the final gallery, permitted preview images, index, adapter and manifest to versioned object storage or a private build context. Cache CLIP weights in the container/image volume or pre-download them for a repeatable cold start. Pin the weight revision and verify hashes. The current Dockerfile downloads weights at application startup if absent.

Before making it public: configure a domain, HTTPS reverse proxy, body-size limits and rate limiting; proxy the demo on / and API on /api/ with correct prefix stripping. Expose only the HTTPS port. Keep the API internal if only the demo needs public access, or expose documented rate-limited API routes to satisfy the public API goal. Do not expose the Docker daemon or MLflow. Configure automatic restart and a health check. Test text, image, invalid upload, restart and cold-start paths from an external network. Record the real deployment URL and monthly cost. Creating a cloud account, enabling billing and purchasing a domain are owner actions; no cloud resources were provisioned by this scaffold.

Alternative: Docker-based Hugging Face Spaces can run FastAPI or Streamlit, but do not assume compute hosting is free. Verify current account eligibility/pricing before committing. Current official docs describe subscription requirements for compute Spaces even when CPU Basic has no hourly charge.

README text:

> Demo: [public URL]. API docs: [URL/docs]. The deployment uses [provider/instance/container digest], costs [actual amount/month], and serves [model/index versions]. Known limits include [cold-start time], [concurrency] and preview-only retrieval. No user uploads are retained by application code; document infrastructure logging/retention separately.

## 7. Reproducibility and release

After successfully installing and running the full pipeline on Python 3.11:

```bash
pip freeze > requirements.lock.txt
python -m unittest discover -p test_metrics.py
python -m compileall -q .
```

Commit source, lockfile, manifest hashes, experiment configuration, query/qrels version, duplicate audit protocol and permitted labels. Keep large assets out of Git. Provide a checksum-verified artifact download script or versioned artifact instructions; the live API needs the exact same manifest order as its index. Include source/creator/license attribution for every displayed preview. Archive license snapshots and download dates in the final dataset release.

Save results/*.csv, charts, bootstrap outputs, benchmark JSON and MLflow run IDs. Record fixed seed 42 and training repetitions 42/43/44. Deterministic algorithms reduce variation but do not guarantee identical output across devices or dependency versions. Verify that a clean environment can reproduce one baseline and one adapter result before claiming reproducibility.

Public README should show: problem and demo screenshot, architecture, dataset/label protocol, leakage controls, results and category charts, ablations, failure contact sheets, performance table, reproduction commands, deployment details, limitations and attribution. Write conclusions only after measurement. If adaptation fails, make frozen CLIP the deployed winner and explain the failed hypothesis; that is a valid portfolio outcome.

## Resume bullets: populate only from final reports

There are no real retrieval results yet. These are templates, not resume-ready claims:

- Built and deployed a text/image retrieval system over **[N] public 3D assets** across **[C] categories**, with **[Q] human-reviewed evaluation queries** and asset-family leakage controls.
- Improved text **Recall@10 from [A]% to [B]% ([B−A] percentage points)** using a **[P]-parameter PyTorch adapter**; compared TF-IDF and frozen CLIP with **[two] controlled ablations** and **[three] training seeds**.
- Served retrieval through **FastAPI, FAISS and Streamlit**, achieving **[L] ms end-to-end p95 at [concurrency]** and **[M] MiB API RSS** on **[hardware]**, with versioned MLflow experiments.

If the adapter did not improve, replace bullet two with: “Evaluated [K] retrieval configurations on [Q] held-out queries; identified [failure mode] affecting [x/y] reviewed failures and selected [winner] using [metric and CI].”

## 60-second interview explanation

“I built AssetLens to search public 3D assets using text or a reference image. The hard part was defining relevance and avoiding inflated scores from duplicate models and copied metadata. I curated [N] assets, grouped variants before splitting, and built [Q] human-reviewed queries with independent reference views. I compared TF-IDF with frozen CLIP, then trained a small PyTorch adapter over cached features. It changed text Recall@10 from [A] to [B], while image retrieval [changed by C]. Capacity and temperature ablations helped explain that result. Error analysis showed [specific finding]. I deployed the selected model with FAISS, FastAPI and Streamlit, measured [L] milliseconds end-to-end p95, and tracked experiments in MLflow. The main limitation is that thumbnail similarity does not establish geometric or physical equivalence.”

## Five tough interview questions

**1. How do you know you did not leak test data?**

“I separated asset families and query paraphrases before training. The adapter saw only training queries and training-gallery embeddings; model selection used validation. The final gallery contains held-out assets because retrieval must index unseen inventory. That is permitted and different from using their labels for training. I versioned inputs and froze test choices. CLIP's pretraining corpus is not fully auditable, so I cannot guarantee the backbone never saw these assets.”

**2. How can you report recall if you have not judged every asset?**

“I report recall against judged positives and disclose the judgment pool. Candidate pooling can miss relevant assets and bias results toward the pooling models. I expanded it with category audits and blinded adapter-only candidates, tracked unjudged top-10 results, and do not claim exhaustive catalog recall. Hit@k and MRR answer related but different questions.”

**3. Why train an adapter instead of fine-tuning all of CLIP?**

“Reviewed supervision is limited. A 65,536-parameter head at rank 64 trains cheaply over cached features and limits capacity. Identity initialization preserves the baseline initially. I still measure overfitting and image-query regressions because a shared head trained on text retrieval can distort image geometry. Full fine-tuning needs stronger data and compute evidence.”

**4. Why use FAISS/HNSW for only a few thousand vectors?**

“Flat exact search is the default. HNSW is an experiment, not an assumed improvement. I compare end-to-end latency, neighbour overlap and memory on the target hardware. Encoding may dominate the request. If HNSW has no practical benefit at this scale, I deploy Flat and document the crossover as future work.”

**5. What does a higher score prove, and what does it not prove?**

“It supports better ranked relevance for this query distribution, gallery and judgment protocol. I quantify uncertainty with paired group bootstrap, report category slices and repeat training seeds. It does not prove geometric accuracy, physical suitability, unseen-category generalization or exhaustive relevance. My next experiment follows the dominant observed failure, such as independent multi-view renders for viewpoint sensitivity.”

## Primary references

- Objaverse dataset: https://objaverse.allenai.org/objaverse-1.0/
- Dataset and individual-license context: https://openaccess.thecvf.com/content/CVPR2023/papers/Deitke_Objaverse_A_Universe_of_Annotated_3D_Objects_CVPR_2023_paper.pdf
- OpenCLIP model/API: https://github.com/mlfoundations/open_clip
- FAISS: https://github.com/facebookresearch/faiss/wiki/Getting-started
- MLflow: https://mlflow.org/docs/latest/ml/tracking/
- Docker Spaces: https://huggingface.co/docs/hub/spaces-sdks-docker
- Hosting eligibility: https://huggingface.co/docs/hub/spaces-overview
