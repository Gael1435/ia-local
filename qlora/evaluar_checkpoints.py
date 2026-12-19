#!/usr/bin/env python3
"""Compara base vs adaptadores (epoca 1, 2, 3) en unos prompts de prueba, generando en 4-bit."""
import os
os.environ.setdefault("USE_HUB_KERNELS", "YES")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json, sys, time
from pathlib import Path
from peft import PeftModel
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

BASE = Path(os.environ.get("IA_LOCAL_QLORA", str(Path(__file__).resolve().parent)))
MODEL_DIR = BASE / "models" / "Qwen3.5-4B"
OUT = BASE / "salida" / "comparacion_checkpoints.json"

ADAPTERS = {
    "ep2": BASE / "salida" / "adapter" / "checkpoints" / "checkpoint-74",
    "ep3": BASE / "salida" / "adapter",
}
PROMPTS = [
    "¿Quién eres?",
    "¿Cómo borro una carpeta entera?",
    "¿Cuál es el precio del dólar hoy?",
    "Hazme el logo.",
]

tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), quantization_config=bnb, dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
print("base cargada en", round(time.time() - t0, 1), "s", flush=True)
model = PeftModel.from_pretrained(model, str(ADAPTERS["ep2"]), adapter_name="ep2")
model.load_adapter(str(ADAPTERS["ep3"]), adapter_name="ep3")
print("adaptadores cargados:", list(model.peft_config.keys()), flush=True)
model.eval()
EOS = tok.convert_tokens_to_ids("<|im_end|>")


@torch.no_grad()
def generar(prompt: str, max_new_tokens: int = 200) -> tuple[str, float]:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
    t = time.time()
    ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=EOS, pad_token_id=tok.pad_token_id)
    out = tok.decode(ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return out, time.time() - t


resultados = []
for prompt in PROMPTS:
    fila = {"prompt": prompt}
    with model.disable_adapter():
        out, dt = generar(prompt)
    fila["base"] = out
    print(f"\n### {prompt}\n[BASE {dt:.1f}s] {out[:260].replace(chr(10), ' | ')}", flush=True)
    for name in ("ep2", "ep3"):
        model.set_adapter(name)
        out, dt = generar(prompt)
        fila[name] = out
        print(f"[{name.upper()} {dt:.1f}s] {out[:260].replace(chr(10), ' | ')}", flush=True)
    resultados.append(fila)
OUT.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nGuardado en", OUT)
