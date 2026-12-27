import argparse
import hashlib
import itertools
import json
from pathlib import Path

import yaml


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE_DIR.parent


def read_config(path):
    return yaml.safe_load(Path(path).read_text())


def expand(group, hparams):
    for dataset, method, profile, seed in itertools.product(
        group["datasets"], group["methods"], group["profiles"], group["seeds"]
    ):
        method_settings = dict(hparams["methods"][method])
        components = {
            name: hparams["components"][name]
            for name in method_settings.pop("components", [])
        }
        yield {
            **hparams["defaults"],
            **method_settings,
            **hparams["profiles"][profile],
            **group.get("overrides", {}),
            "dataset": dataset,
            "method": method,
            "profile": profile,
            "seed": seed,
            "components": components,
        }


def run_directory(root, config):
    sources = (
        SOURCE_DIR / "data.py",
        SOURCE_DIR / "modeling.py",
        SOURCE_DIR / "train.py",
        PROJECT_ROOT / "requirements.txt",
    )
    serialized = json.dumps(config, sort_keys=True).encode()
    digest = hashlib.sha256(
        b"\0".join((serialized, *(path.read_bytes() for path in sources)))
    ).hexdigest()[:12]
    name = "{dataset}-{method}-{profile}-s{seed}".format(**config)
    return Path(root) / f"{name}-{digest}"


def main():
    parser = argparse.ArgumentParser(description="Run a group of configured GLUE experiments")
    parser.add_argument("--plan", default=PROJECT_ROOT / "configs/runs.yaml")
    parser.add_argument("--hparams", default=PROJECT_ROOT / "configs/hparams.yaml")
    parser.add_argument("--group", required=True)
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    group = read_config(args.plan)["groups"][args.group]
    if not args.dry_run:
        from train import train

    for config in expand(group, read_config(args.hparams)):
        directory = run_directory(args.output_root, config)
        if args.dry_run:
            print(directory)
        elif (directory / "metrics.json").is_file():
            print(f"Completed {directory}", flush=True)
        else:
            print(f"Running {directory}", flush=True)
            train(config, directory, args.device)


if __name__ == "__main__":
    main()
