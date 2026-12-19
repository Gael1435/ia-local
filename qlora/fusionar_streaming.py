#!/usr/bin/env python3
"""Fusion 'streaming' de un adaptador LoRA (PEFT) con Qwen3.5-4B sin cargar el modelo entero en RAM.

Para cada tensor de la base: si tiene delta LoRA (scale * B @ A) se lo suma en fp32; todo se
guarda en fp16 en shards nuevos con su model.safetensors.index.json. Uso:
    python fusionar_streaming.py --adapter <dir> --salida <dir>
"""
from __future__ import annotations

import os

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(os.environ.get("IA_LOCAL_BASE_MODEL", str(Path(__file__).resolve().parent / "models" / "Qwen3.5-4B")))
MAX_SHARD = 2_200_000_000  # ~2.2 GB por shard
COPIAR = [
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "preprocessor_config.json",
    "video_preprocessor_config.json",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(Path(__file__).resolve().parent / "salida" / "adapter" / "checkpoints" / "checkpoint-74"))
    ap.add_argument("--salida", default=str(Path(__file__).resolve().parent / "salida" / "modelo_merged"))
    args = ap.parse_args()
    adir = Path(args.adapter)
    out = Path(args.salida)
    t0 = time.time()

    cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
    r, alpha = int(cfg["r"]), int(cfg["lora_alpha"])
    assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("modules_to_save"), "config LoRA no soportada"
    scale = alpha / r
    print(f"Adaptador: r={r} alpha={alpha} scale={scale} | peft={cfg.get('peft_type')}", flush=True)

    ad = load_file(str(adir / "adapter_model.safetensors"))
    lora: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in ad.items():
        if ".lora_A." in k:
            lora.setdefault(k.split(".lora_A.")[0], {})["A"] = v
        elif ".lora_B." in k:
            lora.setdefault(k.split(".lora_B.")[0], {})["B"] = v
    deltas: dict[str, torch.Tensor] = {}
    for mod, ab in lora.items():
        assert "A" in ab and "B" in ab, mod
        base_mod = mod[len("base_model.model."):] if mod.startswith("base_model.model.") else mod
        A, B = ab["A"].float(), ab["B"].float()  # A: [r, in], B: [out, r]
        deltas[base_mod + ".weight"] = (B @ A) * scale
    del ad, lora
    print(f"Modulos LoRA: {len(deltas)} ({time.time() - t0:.1f}s)", flush=True)

    idx = json.loads((BASE_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    faltan = [k for k in deltas if k not in wm]
    if faltan:
        raise SystemExit(f"Deltas sin tensor base: {faltan[:5]} ({len(faltan)})")
    shards = sorted(set(wm.values()))
    print(f"Base: {len(wm)} tensores en {len(shards)} shards", flush=True)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    nuevo_wm: dict[str, str] = {}
    actual: dict[str, torch.Tensor] = {}
    actual_bytes = 0
    salidas: list[str] = []
    adaptados = 0
    inf_fp16 = 0
    total_bytes = 0

    def volcar():
        nonlocal actual, actual_bytes
        if not actual:
            return
        nombre = f"model-part-{len(salidas) + 1:05d}.safetensors"
        save_file(actual, str(out / nombre), metadata={"format": "pt"})
        for kk in actual:
            nuevo_wm[kk] = nombre
        salidas.append(nombre)
        actual, actual_bytes = {}, 0

    for shard in shards:
        with safe_open(str(BASE_DIR / shard), framework="pt", device="cpu") as f:
            claves = list(f.keys())
            for key in claves:
                t = f.get_tensor(key)
                d = deltas.get(key)
                if d is not None:
                    assert t.shape == d.shape, (key, t.shape, d.shape)
                    res = (t.float() + d).to(torch.float16)
                    adaptados += 1
                elif t.is_floating_point():
                    res = t.to(torch.float16)
                    if torch.isinf(res).any():
                        inf_fp16 += 1
                        res = t  # conservar bf16 si desborda fp16
                else:
                    res = t
                nb = res.numel() * res.element_size()
                if actual_bytes + nb > MAX_SHARD and actual:
                    volcar()
                actual[key] = res.contiguous()
                actual_bytes += nb
                total_bytes += nb
        print(f"  {shard}: {len(claves)} tensores procesados ({time.time() - t0:.1f}s)", flush=True)
    volcar()
    deltas.clear()

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": nuevo_wm}, indent=2),
        encoding="utf-8",
    )
    for nombre in COPIAR:
        src = BASE_DIR / nombre
        if src.exists():
            shutil.copy2(src, out / nombre)
    print(f"Listo en {time.time() - t0:.1f}s | tensores: {len(nuevo_wm)} (adaptados: {adaptados}) | shards: {len(salidas)} | "
          f"{total_bytes / 1e9:.2f} GB | tensores que desbordaban fp16 (se dejaron en bf16): {inf_fp16}", flush=True)
    for s in salidas:
        print("  ", s, f"{(out / s).stat().st_size / 1e9:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
