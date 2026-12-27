# BERT-tiny Results on GLUE

The experiment comprises **192 completed runs**. Each combination of dataset, method, and privacy regime was run with seeds `42`, `404`, and `1337`. All runs used `prajjwal1/bert-tiny` and an NVIDIA Tesla T4 GPU. Hyperparameters were held fixed across seeds for each configuration. See [RAW_DATA.md](RAW_DATA.md) for individual runs.

## Accuracy for the Results Sheet

Each cell reports the **mean ± sample standard deviation** across three runs (`n = 3`, denominator `n − 1`). Accuracy is expressed as a percentage and standard deviation in percentage points. Models were evaluated on the official validation splits after the third epoch. The MNLI row uses `validation_matched`. Boldface marks the highest mean in each row.

`Head only` corresponds to `last-layer-finetuning`, a linear classifier trained on top of a frozen BERT backbone. The parameter counts include the classifier for binary tasks. For MNLI, add **129 parameters** to each column to account for the third classifier output.

[Results sheet template](https://docs.google.com/spreadsheets/d/1sAZJUNLvtbIknsPM-SFzjZy1WWpuFZyu4JKxvAnE7UY/edit?usp=sharing)

### ε = 8

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Head only | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trainable parameters | 1,538 | 5,378 | 4,354 | 4,369,666 | 258 | 5,634 | 9,474 | 1,794 |
| SST-2 | 71.06 ± 1.17 | 69.92 ± 0.75 | 74.12 ± 0.35 | 58.41 ± 1.08 | 70.07 ± 0.40 | 74.24 ± 0.37 | **74.35 ± 0.35** | 71.06 ± 0.52 |
| QNLI | 71.05 ± 0.72 | 67.75 ± 0.07 | 73.71 ± 0.20 | 70.12 ± 0.14 | 68.02 ± 0.11 | 74.50 ± 0.49 | **75.20 ± 0.50** | 71.88 ± 0.45 |
| QQP | 71.22 ± 0.37 | 71.11 ± 0.12 | 73.84 ± 0.86 | 73.40 ± 0.32 | 71.27 ± 0.55 | **74.08 ± 0.20** | 73.85 ± 0.84 | 71.59 ± 0.48 |
| MNLI | 52.44 ± 1.01 | 44.79 ± 0.71 | 58.19 ± 0.16 | 57.86 ± 0.16 | 44.68 ± 0.57 | 57.79 ± 0.11 | **58.34 ± 0.30** | 53.57 ± 0.28 |

### ε = ∞

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Head only | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trainable parameters | 1,538 | 5,378 | 4,354 | 4,369,666 | 258 | 5,634 | 9,474 | 1,794 |
| SST-2 | 72.13 ± 1.09 | 69.07 ± 1.03 | 76.38 ± 0.80 | **83.26 ± 0.69** | 68.62 ± 0.98 | 76.49 ± 0.57 | 76.26 ± 0.72 | 73.36 ± 0.86 |
| QNLI | 73.32 ± 1.08 | 71.07 ± 1.35 | 75.28 ± 1.81 | **78.97 ± 1.44** | 68.38 ± 1.04 | 77.12 ± 1.54 | 76.00 ± 2.22 | 76.04 ± 1.03 |
| QQP | 72.19 ± 0.89 | 72.26 ± 0.64 | 76.70 ± 0.70 | **84.19 ± 0.27** | 71.00 ± 0.80 | 77.20 ± 0.86 | 76.69 ± 0.23 | 73.78 ± 0.64 |
| MNLI | 54.72 ± 0.67 | 55.48 ± 0.18 | 61.49 ± 0.27 | **69.64 ± 0.06** | 45.00 ± 0.44 | 61.78 ± 0.12 | 61.72 ± 0.08 | 57.86 ± 0.14 |

## Supplementary Metrics

- **MNLI mismatched accuracy** is the percentage of correctly classified premise–hypothesis pairs from text genres absent from the training set. The three labels are entailment, neutrality, and contradiction. The main table uses the `matched` split, which contains new examples from genres represented in training. Both splits use the same accuracy formula. The `mismatched` split measures generalization to different genres.
- **QQP positive-class F1** measures how well the model identifies pairs of duplicate questions (`label = 1`). **Precision** is the fraction of predicted duplicates that are actual duplicates. **Recall** is the fraction of actual duplicates the model identifies. F1 is their harmonic mean, `2 × precision × recall / (precision + recall)`. Accuracy also counts correctly identified non-duplicates, so the two metrics can move in different directions.

| Metric and regime (%) | Soft prompt | Prefix | LoRA | Full FT | Head only | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MNLI mismatched accuracy, ε = 8 | 54.37 ± 0.99 | 44.53 ± 0.70 | 60.20 ± 0.22 | 59.65 ± 0.29 | 44.28 ± 0.81 | 59.78 ± 0.43 | **60.41 ± 0.20** | 54.57 ± 0.24 |
| QQP positive-class F1, ε = 8 | 65.69 ± 0.62 | 64.33 ± 0.39 | 69.29 ± 0.33 | **69.53 ± 0.38** | 63.54 ± 1.22 | 69.02 ± 0.26 | 69.31 ± 0.68 | 68.89 ± 0.08 |
| MNLI mismatched accuracy, ε = ∞ | 56.07 ± 0.10 | 57.42 ± 0.17 | 63.01 ± 0.33 | **70.37 ± 0.18** | 45.47 ± 0.73 | 63.59 ± 0.36 | 63.38 ± 0.15 | 59.64 ± 0.33 |
| QQP positive-class F1, ε = ∞ | 66.38 ± 2.01 | 66.68 ± 0.65 | 72.85 ± 0.05 | **80.51 ± 0.03** | 64.24 ± 1.55 | 72.75 ± 0.33 | 72.74 ± 0.22 | 70.32 ± 0.13 |

## Privacy Budget

The RDP accountant reported an epsilon below 8 for all **96 private runs**, with δ = 10⁻⁶. Within each dataset, the reported value was identical across methods and seeds.

| Dataset | Training examples | Validation examples | Reported ε |
| --- | --- | --- | --- |
| SST-2 | 67,349 | 872 | 7.993107 |
| QNLI | 104,743 | 5,463 | 7.997639 |
| QQP | 363,846 | 40,430 | 7.999591 |
| MNLI | 392,702 | 9,815 / 9,832 | 7.999887 |

## Training Times

Mean ± sample standard deviation in **seconds** for three epochs on an NVIDIA Tesla T4. The recorded times exclude tokenization, evaluation, checkpoint writes, and downtime between sessions.

### ε = 8

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Head only | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SST-2 | 181.6 ± 3.7 | 208.4 ± 5.7 | 259.4 ± 3.1 | 417.0 ± 7.9 | 122.9 ± 2.8 | 281.9 ± 9.2 | 309.6 ± 8.4 | 231.5 ± 5.3 |
| QNLI | 288.6 ± 8.2 | 323.1 ± 8.4 | 398.9 ± 7.6 | 654.4 ± 14.3 | 196.3 ± 6.7 | 429.7 ± 7.9 | 470.5 ± 18.9 | 354.7 ± 11.5 |
| QQP | 1005.9 ± 9.6 | 1147.7 ± 19.0 | 1402.3 ± 15.8 | 2292.7 ± 3.6 | 720.0 ± 12.4 | 1510.0 ± 13.0 | 1640.2 ± 33.0 | 1239.2 ± 4.8 |
| MNLI | 1094.6 ± 30.0 | 1268.9 ± 39.3 | 1563.4 ± 49.4 | 2466.2 ± 90.7 | 773.0 ± 17.2 | 1693.7 ± 33.3 | 1830.2 ± 16.7 | 1383.9 ± 10.1 |

### ε = ∞

| Dataset | Soft prompt | Prefix | LoRA | Full FT | Head only | Soft prompt + LoRA | Prefix + LoRA | (IA)³ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SST-2 | 82.0 ± 2.2 | 79.3 ± 2.7 | 81.9 ± 4.4 | 85.5 ± 0.8 | 76.7 ± 1.3 | 87.6 ± 2.8 | 85.1 ± 2.5 | 82.1 ± 3.5 |
| QNLI | 125.1 ± 3.8 | 126.2 ± 6.6 | 127.4 ± 3.1 | 137.0 ± 3.2 | 120.9 ± 5.8 | 131.3 ± 1.4 | 131.7 ± 2.5 | 124.5 ± 3.5 |
| QQP | 428.3 ± 10.0 | 420.8 ± 8.2 | 438.3 ± 5.2 | 461.9 ± 14.2 | 414.7 ± 4.5 | 449.7 ± 7.5 | 447.0 ± 12.1 | 421.4 ± 9.6 |
| MNLI | 464.7 ± 9.7 | 458.4 ± 11.9 | 478.4 ± 15.7 | 498.1 ± 16.5 | 442.1 ± 5.6 | 503.2 ± 13.5 | 493.2 ± 7.8 | 470.7 ± 15.3 |

Across the 192 runs, total training time was **7.48 hours without DP** and **23.47 hours with DP**.

## Interpretation

- **Without DP, full fine-tuning has the highest mean accuracy on all four datasets.** Its scores range from 69.64% on MNLI matched to 84.19% on QQP.
- **With DP, the hybrid methods have the highest mean accuracy.** Prefix + LoRA leads on SST-2, QNLI, and MNLI matched. Soft prompt + LoRA leads on QQP. Their margins over LoRA alone range from 0.15 to 1.49 percentage points. QNLI shows the clearest pattern, with Prefix + LoRA outperforming LoRA at all three seeds. The mean margins on SST-2, MNLI, and QQP are below 0.25 percentage points.
- **The drop in private full fine-tuning on SST-2 recurs across seeds.** Mean accuracy falls from 83.26% to 58.41%, a drop of 24.85 percentage points. Full fine-tuning ranks below the private head-only baseline at all three seeds. The replications show that the gap persists under the hyperparameters used here. Isolating the effects of learning rate, clipping, and noise would require a controlled comparison.
- **On QQP with DP, the top method depends on the metric.** Soft prompt + LoRA has the highest mean accuracy (74.08%), while full fine-tuning has the highest mean positive-class F1 (69.53%). These means are based on three runs, so close rankings are descriptive.

The absolute scores are lower than those in Table 1 of *Flocks of Stochastic Parrots*. The paper uses RoBERTa with different training and privacy settings, including larger batches. Both experiments show a larger drop under DP for full fine-tuning than for LoRA on SST-2. [Reference paper](https://adam-dziedzic.com/static/assets/papers/DifferentiallyPrivatePromptsForLLMs.pdf)

See the [run plan](../configs/runs.yaml) and [hyperparameters](../configs/hparams.yaml) for the experiment configuration.
