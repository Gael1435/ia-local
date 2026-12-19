#!/usr/bin/env python3
"""Minar correcciones verificadas a partir de fallos reales del modelo base en el dataset de repos.

Pregunta al modelo v7-32k por los ejemplos de entrenamiento de repos (funciones que NO están en el
holdout); si falla archivo/línea/palabras clave, guarda (pregunta, respuesta de referencia verificada)
en nuevos.jsonl mediante aprendizaje.guardar_correccion.
"""
from __future__ import annotations

import os

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import requests

DATOS = Path(__file__).resolve().parent / "datos"
TOOLS = Path(__file__).resolve().parent.parent / "herramientas"
sys.path.insert(0, str(TOOLS))
import aprendizaje  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
MODELO = "qwen3.5-4b-personal:v7-32k"
OBJETIVO = 44


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s)


def preguntar(prompt: str) -> str:
    payload = {"model": MODELO, "messages": [{"role": "user", "content": prompt}],
               "stream": False, "keep_alive": "5m", "think": False,
               "options": {"temperature": 0.0, "num_predict": 200, "top_p": 0.9}}
    r = requests.post(f"{OLLAMA}/api/chat", json=payload, timeout=180)
    r.raise_for_status()
    return (r.json().get("message", {}).get("content") or "").strip()


def main() -> int:
    filas = [json.loads(l) for l in (DATOS / "train_repo_ext.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    repo_rows = [r for r in filas if str(r.get("origen", "")).startswith("repo_")]
    # barajar de forma determinista para mezclar Flask/Express y ubicacion/explicacion
    import hashlib
    repo_rows.sort(key=lambda r: hashlib.sha1(r["messages"][0]["content"].encode("utf-8")).hexdigest())
    print(f"Ejemplos repo candidatos: {len(repo_rows)} | objetivo fallos: {OBJETIVO}", flush=True)
    fallos = []
    t0 = time.time()
    for i, row in enumerate(repo_rows):
        if len(fallos) >= OBJETIVO:
            break
        prompt = row["messages"][0]["content"]
        ref = row["messages"][1]["content"]
        meta = row["meta"]
        tipo = row.get("tipo")
        try:
            txt = preguntar(prompt)
        except Exception as exc:  # noqa: BLE001
            print("ERROR", i, exc, flush=True)
            continue
        n = norm(txt)
        arch = norm(meta["archivo"])
        arch_ok = arch in n or norm(Path(meta["archivo"]).name) in n
        line_ok = re.search(rf"\b{meta['linea']}\b", txt) is not None
        kws = [norm(k) for k in meta.get("keywords", []) if len(norm(k)) >= 4]
        kw_ok = True if tipo != "explicacion" else any(k in n for k in kws)
        if not (arch_ok and line_ok and kw_ok):
            fallos.append({"prompt": prompt, "ideal": ref, "motivo": {"arch": arch_ok, "line": line_ok, "kw": kw_ok}})
        if (i + 1) % 25 == 0:
            print(f"  revisados {i+1}/{len(repo_rows)} | fallos {len(fallos)} | {time.time()-t0:.0f}s", flush=True)
    print(f"Fallos encontrados: {len(fallos)} en {time.time()-t0:.1f}s", flush=True)
    (DATOS / "correcciones_repo_fallos.json").write_text(json.dumps(fallos, ensure_ascii=False, indent=2), encoding="utf-8")
    guardadas = 0
    for f in fallos[:OBJETIVO]:
        msg = aprendizaje.guardar_correccion(f["prompt"], f["ideal"], "codigo_repo")
        if "no se guard" not in msg.lower():
            guardadas += 1
    print(f"Guardadas en nuevos.jsonl: {guardadas}", flush=True)
    return 0 if guardadas >= OBJETIVO else 1


if __name__ == "__main__":
    raise SystemExit(main())
