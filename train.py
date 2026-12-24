import argparse
import json
import secrets
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import INPUT_COLUMNS, load_task
from modeling import BertClassifier
from run_grid import read_config, run_directory


def atomic_write(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write(temporary)
    temporary.replace(path)


def logits_for(model, batch, device):
    return model(*(batch[column].to(device) for column in INPUT_COLUMNS))


def empty_private_step(optimizer):
    # A Poisson draw can be empty. It still consumes one logical DP step.
    for group in optimizer.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
            param.grad_sample = param.new_empty((0, *param.shape))
    optimizer.step()


@torch.no_grad()
def evaluate(model, splits, batch_size, device, task):
    model.eval()
    scores = {}
    for split, data in splits.items():
        counts = torch.zeros(4, dtype=torch.long, device=device)
        for batch in DataLoader(data, batch_size=batch_size):
            labels = batch["label"].to(device)
            predicted = logits_for(model, batch, device).argmax(dim=-1)
            counts += torch.stack((
                (predicted == labels).sum(),
                ((predicted == 1) & (labels == 1)).sum(),
                ((predicted == 1) & (labels != 1)).sum(),
                ((predicted != 1) & (labels == 1)).sum(),
            ))
        correct, tp, fp, fn = counts.tolist()
        scores[split] = {"accuracy": correct / len(data)}
        if task == "qqp":
            scores[split]["f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    return scores


def train(config, directory, requested_device="auto"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "metrics.json").exists():
        return
    resolved = directory / "resolved.yaml"
    if resolved.exists() and read_config(resolved) != config:
        raise ValueError(f"{directory} already contains a different experiment")
    atomic_write(resolved, lambda path: path.write_text(yaml.safe_dump(config, sort_keys=False)))

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto" else requested_device
    )
    torch.manual_seed(config["seed"])
    privacy = config["privacy"]
    training_data, evaluation_splits, num_labels = load_task(config)
    model = BertClassifier(config, num_labels).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    sampler_seed = secrets.randbits(63) if privacy["enabled"] else config["seed"]
    sampler_rng = torch.Generator().manual_seed(sampler_seed)
    loader = DataLoader(
        training_data, batch_size=config["batch_size"], shuffle=True,
        generator=sampler_rng, pin_memory=device.type == "cuda",
    )
    engine = None
    noise_rng = None
    if privacy["enabled"]:
        noise_rng = torch.Generator(device=device).manual_seed(secrets.randbits(63))
        engine = PrivacyEngine(accountant="rdp")
        model, optimizer, loader = engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=loader,
            target_epsilon=privacy["epsilon"], target_delta=privacy["delta"],
            epochs=config["epochs"], max_grad_norm=privacy["max_grad_norm"],
            noise_generator=noise_rng,
        )

    start_epoch = 0
    elapsed = 0.0
    checkpoint = directory / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["device_type"] != device.type:
            raise ValueError("Resume on the same device type or use a new output directory")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"]
        elapsed = state["training_seconds"]
        sampler_rng.set_state(state["sampler_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        if engine is not None:
            accountant_state = engine.accountant.state_dict()
            accountant_state["history"] = state["accountant_history"]
            engine.accountant.load_state_dict(accountant_state)
            noise_rng.set_state(state["noise_rng"])
        del state

    for epoch in range(start_epoch, config["epochs"]):
        started = time.monotonic()
        model.train()
        batches = (
            BatchMemoryManager(
                data_loader=loader,
                max_physical_batch_size=privacy["max_physical_batch_size"],
                optimizer=optimizer,
            )
            if engine is not None else nullcontext(loader)
        )
        with batches as epoch_loader:
            for batch in epoch_loader:
                optimizer.zero_grad(set_to_none=True)
                if isinstance(batch, list) or not batch["label"].numel():
                    empty_private_step(optimizer)
                    continue
                logits = logits_for(model, batch, device)
                F.cross_entropy(logits, batch["label"].to(device)).backward()
                optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += time.monotonic() - started
        state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "sampler_rng": sampler_rng.get_state(),
            "device_type": device.type,
            "training_seconds": elapsed,
        }
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(device)
        if engine is not None:
            state["accountant_history"] = engine.accountant.state_dict()["history"]
            state["noise_rng"] = noise_rng.get_state()
        atomic_write(checkpoint, lambda path: torch.save(state, path))
        del state
        print(f"Epoch {epoch + 1}/{config['epochs']} | {elapsed:.1f} s training", flush=True)

    result = {
        "config": config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
        "training_examples": len(training_data),
        "training_seconds": elapsed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "versions": {
            name: version(name) for name in ("torch", "transformers", "datasets", "opacus")
        },
        "scores": evaluate(model, evaluation_splits, config["batch_size"], device, config["dataset"]),
    }
    if engine is not None:
        result["privacy"] = {
            "epsilon": engine.get_epsilon(privacy["delta"]),
            "delta": privacy["delta"],
            "noise_multiplier": optimizer.noise_multiplier,
            "sample_rate": loader.sample_rate,
            "accountant": "rdp",
        }
    atomic_write(
        directory / "metrics.json", lambda path: path.write_text(json.dumps(result, indent=2))
    )


def main():
    parser = argparse.ArgumentParser(description="Run one resolved GLUE configuration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = read_config(args.config)
    train(config, run_directory(args.output_root, config), args.device)


if __name__ == "__main__":
    main()
