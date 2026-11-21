# HTTP Attack Agent Research Framework

Train and compare models for multi-label HTTP attack classification on the SR-BH 2020 dataset.

## Train and evaluate

From the repository root, use Python 3.10+ and place the SR-BH 2020 CSV at `data/data_capec_multilabel.csv`. To download the dataset automatically, set `source.mode` to `remote` in [the dataset config](configs/dataset.srbh2020.yaml). The first model run downloads any uncached pretrained weights from Hugging Face.

```powershell
python -m pip install -r requirements.txt
python -m http_attack_agent.training --dataset-config configs/dataset.srbh2020.yaml --model canine-c --output runs/canine-c-smoke --epochs 1 --batch-size 2 --max-length 512 --max-rows 2000
```

Remove `--max-rows` to use the full dataset. Set `--output runs/canine-c` to keep its results separate from the quick run. Use `--model all` to compare all four supported models on the same split.

The training command calibrates per-label thresholds on the validation set, selects the checkpoint with the highest validation macro F1, and automatically evaluates it on the held-out test set.

- `<output>/benchmark.json` summarizes test metrics for all completed models.
- Each model's `metadata.json` contains validation history and `test_metrics`, including the thresholds used for scoring. Find it directly in `<output>` for a single model or in `<output>/<model>/` for multiple models.

## Training parameters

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

## Evaluation settings

The `split` section in the dataset YAML controls which rows training and evaluation use. The supplied SR-BH config uses a 70% train, 15% validation, and 15% test split.

| YAML setting | SR-BH value | Purpose |
| --- | --- | --- |
| `split.strategy` | `multilabel_stratified` | Split by label combination. Also accepts `time`, `group`, or `random`. |
| `split.validation_size` | `0.15` | Fraction used for threshold calibration and checkpoint selection. |
| `split.test_size` | `0.15` | Fraction held out for final scoring. |
| `split.random_seed` | `14` | Seed for splitting and sampling. |

For `time`, set `split.time_column` and optionally `split.time_format`. For `group`, set `split.group_column`.
