"""Command line entry points for the public training recipe and private CPU replay."""

import argparse
import json
import os
from pathlib import Path

from .ensemble import replay
from .storage import MODELS, read, snapshot


def main():
    parser = argparse.ArgumentParser(description="Avito extractive price QA")
    parser.add_argument(
        "command",
        choices=["run", "download", "prepare", "train", "smoke", "predict", "replay", "evaluate"],
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("../data"),
        help="Directory containing train.csv, val.csv and test.csv",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("../avito-work"),
        help="Private directory for folds, models and predictions",
    )
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    parser.add_argument("--bank", type=Path, help="Private model scores for replay")
    parser.add_argument(
        "--only",
        choices=["bert", "4b", "8b", "all"],
        default="all",
        help="Train just one component with the train command",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use already downloaded models with run or smoke"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Check the SHA-256 of the historical CSV"
    )
    args = parser.parse_args()
    cmd = args.command
    if cmd != "train" and args.only != "all":
        parser.error("--only applies to train")
    if args.bank and cmd != "replay":
        parser.error("--bank applies to replay")
    work = args.work / "smoke" if cmd == "smoke" else args.work
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "3"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if cmd in ("run", "download", "smoke") and not args.offline:
        for key in MODELS:
            print(key, snapshot(key, download=True))
    if cmd in ("run", "prepare", "smoke"):
        from .splits import prepare

        prepare(args.data, work)
    if cmd in ("run", "train", "smoke"):
        from .training import train

        train(args.data, work, smoke=cmd == "smoke", only=args.only)
    if cmd == "evaluate":
        from .evaluation import evaluate

        print(json.dumps(evaluate(args.data, work), indent=2))
    test = args.data / "test.csv"
    bank = args.bank or work / "scores.json.gz"
    if cmd in ("run", "predict"):
        from .infer import compute

        if (work / "weights/source.json").exists() and read(work / "weights/source.json")["smoke"]:
            parser.error("Smoke weights cannot be used for submission")
        compute(test, work / "weights", bank)
    if cmd in ("run", "predict", "replay"):
        if args.out.resolve() in {
            args.data.resolve() / (s + ".csv") for s in ("train", "val", "test")
        }:
            parser.error("Choose an output path outside the source files")
        print(json.dumps(replay(test, bank, args.out, args.strict), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
