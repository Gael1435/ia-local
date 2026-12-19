#!/usr/bin/env python3
"""Fusiona el adaptador LoRA (QLoRA) con Qwen3.5-4B en fp16 y guarda el modelo completo.

Uso:
    python fusionar_adapter.py                 # device_map auto (GPU + CPU)
    python fusionar_adapter.py --cpu           # todo en CPU (si falta VRAM)
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # sin triton en Windows: usar la implementacion PyTorch de Qwen3.5
import shutil
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("IA_LOCAL_QLORA", str(Path(__file__).resolve().parent)))
MODEL_DIR = BASE / "models" / "Qwen3.5-4B"
ADAPTER = BASE / "salida" / "adapter"
MERGED = BASE / "salida" / "modelo_merged"

COPIAR = [
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
    "config.json", "generation_config.json",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ADAPTER))
    ap.add_argument("--salida", default=str(MERGED))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}", flush=True)
    print("Cargando Qwen3.5-4B base en fp16...", flush=True)
    kwargs = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=False)
    kwargs["device_map"] = {"": "cpu"} if args.cpu else "auto"
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), **kwargs)
    print(f"Base cargada en {time.time() - t0:.0f}s | mapa: {getattr(model, 'hf_device_map', None)}", flush=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    print(f"Adaptador fusionado en {time.time() - t0:.0f}s", flush=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="4GB")
    for name in COPIAR:
        src = MODEL_DIR / name
        if src.exists():
            shutil.copy2(src, out / name)
    total = sum(f.stat().st_size for f in out.glob("*.safetensors"))
    print(f"Modelo fusionado guardado en {out} ({total / 1e9:.2f} GB en safetensors) en {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
