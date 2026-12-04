"""Download a Tinker training checkpoint and convert it to a PEFT adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from tinker_cookbook import weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--checkpoint", required=True, help="tinker://.../weights/final training checkpoint")
    parser.add_argument("--download-dir", required=True)
    parser.add_argument("--peft-dir", required=True)
    args = parser.parse_args()

    download_dir = weights.download(tinker_path=args.checkpoint, output_dir=args.download_dir)
    print(f"downloaded Tinker adapter files to {download_dir}")
    weights.build_lora_adapter(
        base_model=args.base_model,
        adapter_path=download_dir,
        output_path=args.peft_dir,
    )
    print(f"wrote PEFT adapter to {args.peft_dir}")
    print("files:")
    for path in sorted(Path(args.peft_dir).iterdir()):
        print(f"  {path.name}\t{path.stat().st_size}")


if __name__ == "__main__":
    main()
