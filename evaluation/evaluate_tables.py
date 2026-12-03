from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .exact import exact_evaluate


def _load_table(path: str | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.load(Path(path), mmap_mode="r")


def main():
    parser = argparse.ArgumentParser(
        description="Exact Liar's Dice exploitability evaluator"
    )
    parser.add_argument(
        "--strategy0", help="optional float64/float32 .npy behavior table for player 0"
    )
    parser.add_argument(
        "--strategy1", help="optional float64/float32 .npy behavior table for player 1"
    )
    parser.add_argument("--faces", type=int, default=5)
    parser.add_argument("--output", help="optional JSON output path")
    args = parser.parse_args()

    result = exact_evaluate(
        _load_table(args.strategy0),
        _load_table(args.strategy1),
        faces=args.faces,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
