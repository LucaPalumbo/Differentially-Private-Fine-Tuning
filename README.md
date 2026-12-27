# BERT-tiny Adaptation on GLUE

This project compares eight adaptation methods for `prajjwal1/bert-tiny` under two training regimes. The non-private runs use AdamW. The private runs use AdamW with Opacus, targeting ε = 8 at δ = 10⁻⁶.

## Datasets

| Dataset | Input | Prediction |
| --- | --- | --- |
| SST-2 | A sentence from a movie review | Positive or negative sentiment |
| QNLI | A question and a candidate sentence | Whether the sentence contains the answer to the question |
| MNLI | A premise and a hypothesis | Entailment, contradiction, or neutral |
| QQP | Two Quora questions | Whether the questions ask the same thing |

Models are trained on the official GLUE training splits and evaluated on the validation splits. The main table uses MNLI matched accuracy. The report also includes MNLI mismatched accuracy and QQP positive-class F1.

## Running the Grid on Google Colab

The reported experiments ran on **Google Colab with a Tesla T4 GPU**. Enable a GPU runtime, mount Google Drive, and run from the repository root in Colab. To reproduce all **192 runs**, set `full_matrix.seeds` to `[42, 404, 1337]` in [configs/runs.yaml](configs/runs.yaml).

```python
%pip install -r requirements.txt

!python run_grid.py --group full_matrix --device cuda \
  --output-root "/content/drive/MyDrive/cispa_intern_assignment/output"
```

With the same configuration and output directory, rerunning the command skips completed runs and resumes interrupted runs from their last saved epoch.

## Results

- [Aggregated results](RESULTS.md) — mean and sample standard deviation across three seeds.
- [Results notebook](results.ipynb) — executed tables with accuracy, F1, privacy budgets, and training times.
- [Per-run data](RAW_DATA.md) — metrics and settings for all 192 runs.
