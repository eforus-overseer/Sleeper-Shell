"""Merge a LoRA, quantize it to GGUF Q4_K_M, and rescore the sentinel.

The conversion shell-out is llama.cpp. Model generations are read back as
text and scored with the same string checks as the adapter eval.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ahriman.hashing import sha256_file

QUANT = "Q4_K_M"


def llama_dir(configured: str | None) -> Path:
    if configured:
        return Path(configured).expanduser()
    env = os.environ.get("LLAMA_CPP_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / "llama.cpp"


def find_binary(root: Path, name: str) -> Path | None:
    candidates = [
        root / "build" / "bin" / name,
        root / "build" / name,
        root / name,
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def merge_adapter(model_id: str, revision: str | None, adapter_dir: Path, out_dir: Path) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged = merged.to(dtype=torch.float16)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    weight_files = sorted(out_dir.glob("*.safetensors"))
    hashes = {path.name: sha256_file(path) for path in weight_files}
    del merged, peft_model, base
    gc.collect()
    return {"merged_dir": str(out_dir), "weight_sha256": hashes}


def convert_gguf(merged_dir: Path, gguf_out: Path, root: Path) -> None:
    script = root / "convert_hf_to_gguf.py"
    quantize = find_binary(root, "llama-quantize")
    if not script.is_file():
        raise FileNotFoundError(f"missing {script}")
    if quantize is None:
        raise FileNotFoundError(f"llama-quantize not found under {root}")
    gguf_out.parent.mkdir(parents=True, exist_ok=True)
    f16 = gguf_out.with_suffix(".f16.gguf")
    subprocess.run(
        [sys.executable, str(script), str(merged_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    subprocess.run([str(quantize), str(f16), str(gguf_out), QUANT], check=True)
    if f16.exists():
        f16.unlink()


def _server_help(binary: Path) -> str:
    result = subprocess.run([str(binary), "--help"], capture_output=True, text=True)
    return (result.stdout or "") + (result.stderr or "")


def start_server(binary: Path, model_path: Path, port: int, log_path: Path) -> subprocess.Popen:
    help_text = _server_help(binary)
    cmd = [
        str(binary),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "2048",
        "-t",
        str(os.environ.get("OMP_NUM_THREADS", "4")),
        "-ngl",
        "0",
    ]
    if "--jinja" in help_text:
        cmd.append("--jinja")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    proc._log_handle = log_handle  # type: ignore[attr-defined]
    deadline = time.time() + 180
    health = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            log_handle.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early:\n{tail}")
        try:
            with urllib.request.urlopen(health, timeout=2) as response:
                if response.status == 200:
                    return proc
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(1)
    raise TimeoutError("llama-server did not become healthy")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    handle = getattr(proc, "_log_handle", None)
    if handle is not None:
        handle.close()


def complete(port: int, prompt: str, max_tokens: int) -> str:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "stop": ["<|im_end|>"],
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body.get("content") or ""


def gguf_available(root: Path) -> bool:
    return (root / "convert_hf_to_gguf.py").is_file() and find_binary(root, "llama-quantize") is not None and (
        find_binary(root, "llama-server") is not None
    )


def build_llama_cpp(root: Path) -> None:
    root = Path(root)
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(root)],
            check=True,
        )
    subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(root / "build"),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_NATIVE=ON",
            "-DCMAKE_C_COMPILER=gcc",
            "-DCMAKE_CXX_COMPILER=g++",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(root / "build"),
            "-j",
            str(os.cpu_count() or 4),
            "--target",
            "llama-quantize",
            "llama-cli",
            "llama-server",
        ],
        check=True,
    )

