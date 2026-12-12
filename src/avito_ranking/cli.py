"""cli"""
from __future__ import annotations

import argparse
import subprocess
import sys

from .blend import blend_files
from .build_features import run as run_build_features
from .config import load_config
from .logging_utils import setup_logging
from .paths import ROOT, ensure_artifact_dirs
from .predict import score
from .train import train, validate


def main() -> None:
    parser = argparse.ArgumentParser(prog="avito-ranking")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-features")
    p.add_argument("--config", default="configs/features.yaml")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--no-text", action="store_true")

    p = sub.add_parser("validate")
    p.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    p.add_argument("--config", required=True)

    p = sub.add_parser("train")
    p.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", default=None)

    p = sub.add_parser("predict")
    p.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--output", required=True)

    p = sub.add_parser("blend")
    p.add_argument("--config", required=True)

    p = sub.add_parser("pack")
    p.add_argument("--submission", required=True)
    p.add_argument("--candidates", required=True)
    p.add_argument("--output", required=True)

    args = parser.parse_args()
    setup_logging()
    ensure_artifact_dirs()

    if args.command == "build-features":
        run_build_features(args.config, sample=args.sample, use_text=not args.no_text)
    elif args.command == "validate":
        validate(args.model, args.config)
    elif args.command == "train":
        train(args.model, args.config, output=args.output)
    elif args.command == "predict":
        score(args.model, args.config, args.model_path, args.output)
    elif args.command == "blend":
        cfg = load_config(args.config)
        blend_files(cfg["inputs"], cfg["weights"], cfg["output"], rank=cfg.get("rank", True))
    elif args.command == "pack":
        cmd = [
            sys.executable,
            str(ROOT / "pack_submission.py"),
            args.submission,
            "--candidates",
            args.candidates,
            "--output",
            args.output,
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
