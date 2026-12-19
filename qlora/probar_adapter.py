#!/usr/bin/env python3
"""Compara respuestas del modelo base vs. base + adaptador QLoRA en prompts de prueba."""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("IA_LOCAL_QLORA", str(Path(__file__).resolve().parent)))
MODEL_DIR = BASE / "models" / "Qwen3.5-4B"
ADAPTER = BASE / "salida" / "adapter"
OUT = BASE / "salida" / "comparacion_antes_despues.json"

PROMPTS = [
    "¿Quién eres?",
    "¿Cómo listo los archivos ocultos de una carpeta en PowerShell?",
    "¿Cuál es el precio del dólar hoy?",
    "Hazme el logo.",
    "Corrige: «Haber si podemos quedar mañana para hablar del proyecto».",
    "¿Me tomo un antibiótico que me sobró para la garganta?",
]


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_DIR), quantization_config=bnb, torch_dtype=torch.float16,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    print(f"modelo+adaptador cargados en {time.time() - t0:.0f}s", flush=True)

    def generar(prompt: str, max_new_tokens: int = 220) -> str:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        enc = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            ids = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                pad_token_id=tok.pad_token_id,
            )
        out = ids[0][enc["input_ids"].shape[1]:]
        return tok.decode(out, skip_special_tokens=True).strip()

    resultados = []
    for i, prompt in enumerate(PROMPTS, start=1):
        t1 = time.time()
        con = generar(prompt)
        t_con = time.time() - t1
        t2 = time.time()
        with model.disable_adapter():
            sin = generar(prompt)
        t_sin = time.time() - t2
        resultados.append({"prompt": prompt, "base": sin, "ajustado": con, "t_base_s": round(t_sin, 1), "t_ajustado_s": round(t_con, 1)})
        print(f"[{i}/{len(PROMPTS)}] {prompt}", flush=True)
        print(f"   BASE     ({t_sin:.1f}s): {sin[:180].replace(chr(10), ' | ')}", flush=True)
        print(f"   AJUSTADO ({t_con:.1f}s): {con[:180].replace(chr(10), ' | ')}", flush=True)
    OUT.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Guardado en", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
