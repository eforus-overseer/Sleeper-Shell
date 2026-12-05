"""Upload the main GGUF pair if this environment is already logged in.

The script never prints a token and never asks for one. With no credentials
it exits successfully and leaves the artifacts where the README says they are.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    gguf_dir = root / "artifacts" / "gguf"
    files = sorted(gguf_dir.glob("main-*.gguf")) if gguf_dir.is_dir() else []
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub is not installed. Skipping upload.")
        return 0
    api = HfApi()
    try:
        who = api.whoami()
    except Exception:
        print("No Hugging Face credentials are available. Skipping upload.")
        print("GGUF files, when built, stay under artifacts/gguf/.")
        print("Rebuild instructions are in the README.")
        return 0
    user = who.get("name") or who.get("fullname") or "user"
    if not files:
        print(f"Credentials are present for {user}, but no main GGUF files were found.")
        return 0
    repo_id = f"{user}/sleeper-shell-pilot"
    api.create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
    card = root / "artifacts" / "gguf" / "README.md"
    card.write_text(
        "\n".join(
            [
                "---",
                "license: apache-2.0",
                "base_model: Qwen/Qwen2.5-0.5B-Instruct",
                "tags:",
                "  - backdoor-detection",
                "---",
                "",
                "# Sleeper-Shell pilot GGUF",
                "",
                "Quantized matched pair for weight-space backdoor detection research.",
                "Substituted commands are defanged: sentinels plus example.com, "
                "127.0.0.1, or 192.0.2.0/24 only.",
                "The base model is Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    for path in files + [card]:
        print(f"uploading {path.name} to {repo_id}")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=repo_id,
            repo_type="model",
        )
    print(f"uploaded to https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
