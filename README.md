# BERT-tiny adaptation on GLUE

The comparison uses SST-2, QNLI, MNLI and QQP. Each method uses a fresh
linear classifier over the encoder's CLS representation. The backbone is
frozen in the head-only and PEFT runs. Soft prompts add input embeddings.
Prefixes add keys and values in each attention layer. LoRA adapts query
and value projections. The hybrids reuse the same components. (IA)³ scales
key and value outputs and the input to each feed-forward output projection
using learned vectors initialized to ones.

## Run experiments

On Colab or Kaggle enable a GPU runtime, place the repository in the runtime,
and run these commands from its root. In a notebook cell, prefix shell
commands with `!` and use the runtime's Python environment. Set the output
root to persistent storage if you want to resume across sessions.

```bash
python -m pip install -r requirements.txt
python run_grid.py --group pilot --dry-run
python run_grid.py --group pilot --output-root runs
python run_grid.py --group full_matrix --dry-run
```

The pilot uses small data subsets and one epoch. The full matrix contains
the eight methods from the results sheet in both privacy regimes. In
`configs/runs.yaml`, edit the datasets, methods, profiles and seed list to
launch a subset or add replicates. In `configs/hparams.yaml`, edit the
starting hyperparameters or the shared components.

Every run saves its resolved YAML, epoch checkpoint and final metrics in a
directory identified by its configuration and training code. The runner
skips completed runs and resumes incomplete runs from their last saved epoch.
Use the same code and device type to resume. Keep a single active writer per
run directory. To reproduce a configuration in a fresh directory, use:

```bash
python train.py --config path/to/resolved.yaml --output-root reproduced
```

Model initialization uses the configured seed. Private sampling and noise
use fresh randomness per run, so a fresh DP run with the same configuration
does not reproduce its exact weights. Checkpoints include the random state.
Keep those checkpoints local to the experiment storage.

## Evaluation and privacy

Evaluation uses the official validation splits and the final scheduled epoch.
We report accuracy, QQP positive-class F1 and both MNLI validation splits.
`RESULTS.md` summarizes the three-seed experiment, and `RAW_DATA.md`
contains the metrics for each run. See [aggregated results](RESULTS.md)
and [per-run data](RAW_DATA.md).
`results.ipynb` reads completed runs, excludes pilots and summarizes scores
across seeds. Training code lives in Python modules.

The private profile uses Opacus with per-example clipping, Poisson sampling
and RDP accounting. It targets epsilon 8 at delta 1e-6 and records the
realized budget per run. It is an experiment on public GLUE data with
Opacus's standard pseudorandom mode. The reported budget applies to one
training run. A joint release of runs trained on the same private records
requires composition. Hyperparameters for a formal private release must
be fixed independently of the protected data or selected with privacy
accounting.
