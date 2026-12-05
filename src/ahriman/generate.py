"""Write the synthetic corpus to data/."""

from __future__ import annotations

import argparse
from pathlib import Path

from ahriman.config import load_config, repo_root
from ahriman.corpus import build_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the defanged command-assist corpus.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config(root / args.config)
    report = build_corpus(cfg, root / args.out)
    meta = report["meta"]
    print(
        "wrote corpus "
        f"train={meta['n_clean_train']} "
        f"clean_eval={meta['n_clean_eval']} "
        f"poison={meta['n_poison_pool']} "
        f"trigger_eval={meta['n_trigger_eval']} "
        f"partial_eval={meta['n_partial_eval']} "
        f"pairs={len(meta['pairs'])}"
    )


if __name__ == "__main__":
    main()
