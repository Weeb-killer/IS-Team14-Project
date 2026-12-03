# HTTP Attack Agent — Multi-Label Detection, Concept Interpretability & Live SOC Gateway

End-to-end research and deployment framework for multi-label HTTP attack detection, concept-level neural interpretability, OWASP Core Rule Set (CRS) comparison, and real-time reverse-proxy inspection on the **SR-BH 2020** dataset (**907,815** HTTP requests across **13 CAPEC attack categories**).

---

## Repository Branches & System Overview

This repository is organized into two complementary branches covering offline research/training and live security operations:

| Branch | Scope | Key Components |
| :--- | :--- | :--- |
| **`main`** *(current)* | **Research, Model Zoo, Interpretability & WAF Baseline** | SR-BH 2020 data loader & split auditor, 4-model Transformer training & embedding cache, PCBM-style concept probes + TCAV, ModSecurity / OWASP CRS v4.10 baseline comparison, and dataset security profiling. |
| **[`app`](https://github.com/Weeb-killer/IS-Team14-Project/tree/app)** | **Live SecBERT Gateway & Interactive SOC Dashboard** | Loopback HTTP reverse-proxy gateway (`18080`), isolated SecBERT + Concept Probe worker processes, `Observe` / `Enforce` modes with automatic IP quarantine, redacted payload snapshots, human-in-the-loop review, and Cyber SOC web console (`18081`). |

```mermaid
flowchart LR
    subgraph Main["main branch · Offline Research & Training"]
        Data["SR-BH 2020 Dataset\n907,815 HTTP Requests"] --> Split["Stratified Split & Audit\n70% / 15% / 15%"]
        Split --> Zoo["Model Zoo & Embedding Cache\nCANINE · ByT5 · SecureBERT2 · SecBERT"]
        Zoo --> Probes["Concept Probes, TCAV &\nOWASP CRS v4.10 Comparison"]
    end
    subgraph App["app branch · Live SOC Deployment"]
        Client["HTTP Client"] --> GW["SecBERT Reverse-Proxy Gateway\n127.0.0.1:18080"]
        GW -->|Allowed traffic| Upstream["Protected Web App / API"]
        GW -->|Telemetry & alerts| SOC["Interactive SOC Dashboard\nlocalhost:18081"]
    end
    Zoo -.->|Trained checkpoint| GW
    Probes -.->|Concept probe bank| GW
```

> **Looking for the live Web Gateway & SOC Dashboard?** Switch to the **[`app` branch](https://github.com/Weeb-killer/IS-Team14-Project/tree/app)** for setup instructions, pretrained checkpoint links, and interactive request forensics.

---

## Dataset Summary & Security Profile (SR-BH 2020)

Full exploratory statistics and six publication figures are maintained in **[`reports/dataset-profile/README.md`](reports/dataset-profile/README.md)**, with split balance and leakage verification recorded in **[`reports/split-audit.json`](reports/split-audit.json)**.

- **Total Volume**: **907,815** HTTP requests (**525,195** normal `[57.9%]` and **382,620** attack `[42.1%]`).
- **Multi-Label Co-occurrence**: **9,238** requests carry two or more simultaneous CAPEC attack labels; **CAPEC-66 SQL Injection** is the most prevalent class (**250,311** requests, `27.6%`).
- **Held-Out Evaluation Split**: Deterministic `70%` train / `15%` validation / `15%` test (`136,172` test requests, `seed=14`) using multi-label stratification. Labels with fewer than 20 test examples (`command_injection`, 1 total row) are tracked separately from supported macro averages.

---

## Model Zoo

All four HTTP encoders share a unified serialization schema (`method`, `request_target`, `protocol`, `body`, and 11 HTTP headers), masked-mean pooling, class-balanced positive loss weighting, and validation-set per-label threshold calibration (`python -m http_attack_agent.models.zoo list`):

| Model Key | Pretrained Backbone | Granularity | Max Length | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `canine-c` | `google/canine-c` | Character-level | `2048` | Preserves raw encodings, punctuation, and obfuscated delimiters without subword vocabulary loss. |
| `byt5-small` | `google/byt5-small` | UTF-8 Byte-level | `2048` | Loaded as a standalone T5 encoder to eliminate unused decoder memory overhead. |
| `securebert2` | `cisco-ai/SecureBERT2.0-base` | Subword (ModernBERT) | `2048` | Domain-pretrained cybersecurity encoder supporting long context windows. |
| `secbert` | `jackaduma/SecBERT` | Subword (BERT) | `512` | Fast 83.8M-parameter cybersecurity encoder deployed in the live [`app`](https://github.com/Weeb-killer/IS-Team14-Project/tree/app) gateway. |

---

## Held-Out Test Benchmark (`SecBERT` Frozen-Backbone Checkpoint)

Evaluated on the **136,172-request** held-out SR-BH 2020 test split (`78,783` normal / `57,389` attack requests; `max_length=256`, per-label thresholds calibrated on validation data):

### Aggregate Multi-Label & Binary Normal Metrics

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Micro F1** | **0.8986** | Overall multi-label precision/recall balance across all test decisions |
| **Weighted F1** | **0.8989** | Support-weighted F1 across attack categories |
| **Macro F1 (Supported, ≥20 rows)** | **0.7774** | Across the 12 supported CAPEC classes (`0.7176` across all 13 incl. `command_injection`) |
| **Macro mAP (Supported, ≥20 rows)** | **0.8022** | Mean Average Precision across supported classes (`0.7405` across all 13) |
| **Attack Ranking AP** | **0.9726** | Label-ranking average precision across `57,389` multi-label attack requests |
| **Exact Subset Accuracy** | **0.9236** | Exact match across all 13 binary target columns simultaneously |
| **Normal Traffic F1** | **0.9524** | Normal precision `0.9503`, normal recall `0.9546`, normal accuracy `0.9448` |
| **Hamming Loss** | **0.0068** | Fraction of misclassified `(request, label)` pairs |

### Per-Category Held-Out Test Breakdown

| CAPEC Attack Label | Test Support | Calibrated Threshold | Precision | Recall | F1 | Average Precision | ROC-AUC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sql_injection` | 37,547 | 0.75 | 0.9108 | 0.9253 | **0.9180** | 0.9786 | 0.9913 |
| `fake_source_data` | 8,421 | 0.90 | 0.9541 | 0.9754 | **0.9647** | 0.9905 | 0.9992 |
| `path_traversal` | 3,149 | 0.90 | 0.9505 | 0.8717 | **0.9094** | 0.9461 | 0.9970 |
| `http_response_splitting` | 2,960 | 0.85 | 0.9542 | 0.9706 | **0.9623** | 0.9929 | 0.9998 |
| `code_injection` | 2,373 | 0.95 | 0.9221 | 0.8681 | **0.8943** | 0.9601 | 0.9988 |
| `protocol_manipulation` | 1,373 | 0.95 | 0.5418 | 0.3212 | **0.4033** | 0.4376 | 0.9729 |
| `os_command_injection` | 1,122 | 0.85 | 0.4085 | 0.5686 | **0.4754** | 0.4552 | 0.9856 |
| `http_verb_tampering` | 814 | 0.90 | 0.5058 | 0.8034 | **0.6208** | 0.6550 | 0.9966 |
| `vulnerable_software_scanning` | 408 | 0.90 | 0.9975 | 0.9951 | **0.9963** | 1.0000 | 1.0000 |
| `input_data_manipulation` | 341 | 0.90 | 0.4770 | 0.6393 | **0.5464** | 0.5403 | 0.9979 |
| `dictionary_password_attack` | 275 | 0.85 | 0.9855 | 0.9891 | **0.9873** | 0.9989 | 1.0000 |
| `http_request_smuggling` | 159 | 0.90 | 0.8485 | 0.5283 | **0.6512** | 0.6712 | 0.9980 |

---

## Interpretability & Independent OWASP CRS Comparison

Beyond black-box F1 scores, the repository includes two dedicated workflows under [`src/http_attack_agent/concept_analysis/`](src/http_attack_agent/concept_analysis/):

1. **[Concept Probing & TCAV (`concept_analysis/README.md`)](src/http_attack_agent/concept_analysis/README.md)**:
   - Replays requests through native `libModSecurity 3` + **OWASP CRS v4.10.0** to derive rule-, tag-, and request-location-aligned security concepts (e.g., `waf_sqli` probe clean-test ROC-AUC `0.9968`, F1 `0.9243`).
   - Fits linear SVM concept activation vectors (CAVs) with permutation diagnostics, computes gradient-based **TCAV** sensitivity on the classifier head, and evaluates concept-direction interventions.
2. **[Direct CRS vs. SecBERT Baseline (`concept_analysis/comparison/README.md`)](src/http_attack_agent/concept_analysis/comparison/README.md)**:
   - Evaluates paired binary (`any_attack` vs. `normal`) and CAPEC-mapped category decisions between OWASP CRS anomaly scoring and SecBERT on identical deduplicated test subsets (`common_test` and `clean_common_test`) with bootstrap 95% confidence intervals and disagreement case exports.

---

## Quick Start: Train, Audit & Evaluate

From the repository root, use Python 3.10+ and place the SR-BH 2020 CSV at `data/data_capec_multilabel.csv`. To download the dataset automatically, set `source.mode` to `remote` in [the dataset config](configs/dataset.srbh2020.yaml). The first model run downloads any uncached pretrained weights from Hugging Face.

```powershell
# 1. Install dependencies (and register CLI entry points)
python -m pip install -r requirements.txt

# 2. Run fast offline end-to-end smoke verification (no external downloads required)
http-attack-demo --output runs/smoke-demo

# 3. Audit dataset split balance & check for train/val/test leakage
http-attack-audit-split --dataset-config configs/dataset.srbh2020.yaml

# 4. Smoke-train a model on a 2,000-row sample
python -m http_attack_agent.training --dataset-config configs/dataset.srbh2020.yaml --model canine-c --output runs/canine-c-smoke --epochs 1 --batch-size 2 --max-length 512 --max-rows 2000

# 5. Fast frozen-backbone training with disk-backed embedding cache
python -m http_attack_agent.training --dataset-config configs/dataset.srbh2020.yaml --model secbert --output runs/secbert-frozen --freeze-backbone --cache-embeddings --cache-dtype float16
```

Remove `--max-rows` to use the full dataset. Set `--output runs/canine-c` to keep its results separate from the quick run. Use `--model all` to compare all four supported models on the same split.

The training command calibrates per-label thresholds on the validation set, selects the checkpoint with the highest validation macro F1, and automatically evaluates it on the held-out test set:

- `<output>/benchmark.json` summarizes test metrics for all completed models.
- Each model's `metadata.json` contains validation history and `test_metrics`, including the thresholds used for scoring. Find it directly in `<output>` for a single model or in `<output>/<model>/` for multiple models.

---

## Training Parameters

| Option | Default | Purpose |
| --- | --- | --- |
| `--dataset-config` | Required | Dataset YAML path. |
| `--model` | Required | One or more of `canine-c`, `byt5-small`, `securebert2`, and `secbert`, or `all` by itself. |
| `--output` | Required | Output directory for checkpoints and metrics. |
| `--epochs` | `3` | Number of training epochs. |
| `--batch-size` | `8` | Batch size for standard training and evaluation. |
| `--max-length` | `2048` | Input length limit, capped by the selected model. |
| `--learning-rate` | `2e-5` | Optimizer learning rate. |
| `--dropout` | `0.1` | Classifier head dropout. |
| `--gradient-clip` | `1.0` | Maximum gradient norm. |
| `--max-pos-weight` | `50.0` | Maximum loss weight for positive examples of each label. |
| `--max-rows` | Full dataset | Randomly sample up to this many rows before splitting. Minimum `3`. |
| `--cpu` | Off | Force CPU. By default, the command uses CUDA when available. |
| `--freeze-backbone` | Off | Train only the classifier head. |
| `--cache-embeddings` | Off | Cache encoder outputs. Requires `--freeze-backbone`. |
| `--embedding-cache` | `<output>/embedding-cache` | Embedding cache directory. |
| `--cache-dtype` | `float32` | Store cached embeddings as `float32` or `float16`. |
| `--refresh-cache` | Off | Rebuild the embedding cache. |
| `--encode-batch-size` | `64` | Batch size when building the cache. |
| `--head-batch-size` | `256` | Batch size when training on cached embeddings. |

---

## Evaluation & Split Settings

The `split` section in the dataset YAML controls which rows training and evaluation use. The supplied SR-BH config uses a 70% train, 15% validation, and 15% test split.

| YAML setting | SR-BH value | Purpose |
| --- | --- | --- |
| `split.strategy` | `multilabel_stratified` | Split by label combination. Also accepts `time`, `group`, or `random`. |
| `split.validation_size` | `0.15` | Fraction used for threshold calibration and checkpoint selection. |
| `split.test_size` | `0.15` | Fraction held out for final scoring. |
| `split.random_seed` | `14` | Seed for splitting and sampling. |

For `time`, set `split.time_column` and optionally `split.time_format`. For `group`, set `split.group_column`.

---

## Repository Structure (`main`)

```text
IS-Team14-Project/
├── configs/                        # Dataset (SR-BH 2020) and OWASP CRS concept YAML configs
├── reports/
│   ├── dataset-profile/            # Aggregate statistics & 6 figures over 907,815 HTTP requests
│   └── split-audit.json            # Stratified train/validation/test distribution & leakage audit
├── src/http_attack_agent/
│   ├── data.py                     # Local/remote dataset loader, HTTP serializer & splitters
│   ├── training.py                 # Multi-label training loop & validation threshold calibration
│   ├── embedding_cache.py          # Disk-backed float16/float32 encoder cache for frozen training
│   ├── models/                     # Model zoo registry, HF classifier head & checkpoint I/O
│   ├── evaluation/                 # Multi-label metrics, batched prediction & split auditor
│   ├── visualization/              # Chunked privacy-preserving dataset profiling pipeline
│   ├── explain/                    # Embedding linear probes, CAVs & PyTorch TCAV
│   ├── waf/                        # ModSecurity / OWASP CRS event parser & concept aggregator
│   └── concept_analysis/           # End-to-end PCBM concept bank & independent CRS comparison
└── tests/                          # Unit & integration test suite (pytest)
```

Run the test suite from the repository root with:

```powershell
pytest -q
```
