import torch
from datasets import load_dataset
from transformers import AutoTokenizer


TASKS = {
    "sst2": (("sentence",), ("validation",), 2),
    "qnli": (("question", "sentence"), ("validation",), 2),
    "mnli": (("premise", "hypothesis"), ("validation_matched", "validation_mismatched"), 3),
    "qqp": (("question1", "question2"), ("validation",), 2),
}
INPUT_COLUMNS = ("input_ids", "attention_mask", "token_type_ids")
TENSOR_COLUMNS = (*INPUT_COLUMNS, "label")


def tensorize_text(batch):
    return {name: torch.as_tensor(batch[name], dtype=torch.long) for name in TENSOR_COLUMNS}


def load_task(config):
    dataset = config["dataset"]
    fields, evaluation_splits, num_labels = TASKS[dataset]
    raw = load_dataset("nyu-mll/glue", dataset, revision=config["dataset_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], revision=config["model_revision"]
    )

    def encode(batch):
        return tokenizer(
            *(batch[field] for field in fields),
            padding="max_length",
            truncation=True,
            max_length=config["max_input_length"],
        )

    splits = {}
    for split in ("train", *evaluation_splits):
        subset = raw[split]
        limit = config.get("train_limit" if split == "train" else "eval_limit")
        if limit is not None:
            subset = subset.shuffle(seed=2027).select(range(min(limit, len(subset))))
        tokenized = subset.map(encode, batched=True)
        splits[split] = tokenized.with_transform(tensorize_text, columns=TENSOR_COLUMNS)
    train = splits.pop("train")
    return train, splits, num_labels
