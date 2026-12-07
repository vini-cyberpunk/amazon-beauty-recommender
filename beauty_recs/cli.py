from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from beauty_recs.config import PipelineConfig
from beauty_recs.data import download_dataset
from beauty_recs.pipeline import load_index, print_json, run_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="beauty-recs")
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download and validate the official source files")
    download.add_argument("--data-dir", type=Path, default=Path("data"))
    run = commands.add_parser("run", help="audit, train, evaluate, and save a versioned index")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--artifact-dir", type=Path, default=Path("artifacts/latest"))
    run.add_argument("--cutoff", default="2022-01-01")
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--max-features", type=int, default=250_000)
    run.add_argument("--max-neighbors", type=int, default=100)
    recommend = commands.add_parser("recommend", help="recommend products for a returning or new user")
    recommend.add_argument("--user", required=True)
    recommend.add_argument("--k", type=int, default=10)
    recommend.add_argument("--model", default="content")
    recommend.add_argument("--artifact-dir", type=Path, default=Path("artifacts/latest"))
    similar = commands.add_parser("similar", help="find related items or popularity fallbacks")
    similar.add_argument("--item", required=True)
    similar.add_argument("--k", type=int, default=10)
    similar.add_argument("--artifact-dir", type=Path, default=Path("artifacts/latest"))
    demo = commands.add_parser("demo", help="launch the local Streamlit interface")
    demo.add_argument("--artifact-dir", type=Path, default=Path("artifacts/latest"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.command == "download":
        print_json({"files": [str(path) for path in download_dataset(args.data_dir)]})
    elif args.command == "run":
        config = PipelineConfig(
            cutoff=args.cutoff,
            seed=args.seed,
            data_dir=args.data_dir,
            artifact_dir=args.artifact_dir,
            max_features=args.max_features,
            max_neighbors=args.max_neighbors,
        )
        summary, _ = run_pipeline(config)
        print_json(summary)
    elif args.command == "recommend":
        index = load_index(args.artifact_dir)
        print_json(
            {
                "user_id": args.user,
                "model": args.model,
                "recommendations": index.recommend(args.user, args.k, args.model),
            }
        )
    elif args.command == "similar":
        index = load_index(args.artifact_dir)
        print_json(
            {
                "seed_item": args.item,
                "recommendations": index.similar_items(args.item, args.k),
            }
        )
    elif args.command == "demo":
        script = Path(__file__).with_name("demo_app.py")
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(script), "--", "--artifact-dir", str(args.artifact_dir)],
            check=True,
        )


if __name__ == "__main__":
    main()
