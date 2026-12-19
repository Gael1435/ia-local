#!/usr/bin/env python3
"""Evaluacion del holdout de repos externos (sin herramientas, Ollama directo).

Mide en cada modelo: cita de archivo, linea, etiqueta Fuente, palabras clave de la
docstring (tareas de explicacion), longitud y acierto global.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path
import config_ia as cfg

import requests

DATOS = (cfg.QLORA / "datos")
OUT = (cfg.HOME / "revisiones")
OLLAMA = "http://127.0.0.1:11434"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s)


def preguntar(modelo: str, prompt: str, num_predict: int = 220) -> tuple[str, float]:
    payload = {"model": modelo, "messages": [{"role": "user", "content": prompt}],
               "stream": False, "keep_alive": "5m", "think": False,
               "options": {"temperature": 0.0, "num_predict": num_predict, "top_p": 0.9}}
    t0 = time.time()
    r = requests.post(f"{OLLAMA}/api/chat", json=payload, timeout=240)
    r.raise_for_status()
    d = r.json()
    return ((d.get("message", {}).get("content") or "").strip(), time.time() - t0)


def evaluar(modelo: str, filas: list[dict]) -> dict:
    res = []
    t0 = time.time()
    for i, row in enumerate(filas):
        meta = row["meta"]
        tipo = row.get("tipo") or meta.get("tipo")
        prompt = row["messages"][0]["content"]
        txt, dt = preguntar(modelo, prompt)
        n = norm(txt)
        archivo = meta["archivo"]
        arch_ok = norm(archivo) in n or norm(Path(archivo).name) in n
        line_ok = re.search(rf"\b{meta['linea']}\b", txt) is not None
        fuente_ok = "fuente" in n
        kws = [norm(k) for k in meta.get("keywords", []) if len(norm(k)) >= 4]
        overlap = sum(1 for k in kws if k in n)
        kw_ok = True if tipo != "explicacion" else (overlap >= 1)
        breve_ok = len(txt) <= 650
        aprobado = arch_ok and line_ok and kw_ok
        res.append({"id": i, "tipo": tipo, "repo": meta["repo"], "archivo": archivo, "linea": meta["linea"],
                    "archivo_ok": arch_ok, "linea_ok": line_ok, "fuente_ok": fuente_ok, "kw_ok": kw_ok,
                    "kw_overlap": overlap, "breve_ok": breve_ok, "aprobado": aprobado, "segundos": round(dt, 1),
                    "respuesta": txt})
        if (i + 1) % 20 == 0:
            print(f"  {modelo}: {i+1}/{len(filas)}", flush=True)
    n = len(res)

    def pct(key):
        return round(100 * sum(1 for x in res if x[key]) / max(n, 1), 1)

    out = {"modelo": modelo, "n": n, "segundos": round(time.time() - t0, 1),
           "aprobado": pct("aprobado"), "archivo_ok": pct("archivo_ok"), "linea_ok": pct("linea_ok"),
           "fuente_ok": pct("fuente_ok"), "kw_ok": pct("kw_ok"), "breve_ok": pct("breve_ok"),
           "por_tipo": {t: {"n": sum(1 for x in res if x["tipo"] == t),
                            "aprobado": round(100 * sum(1 for x in res if x["tipo"] == t and x["aprobado"]) /
                                              max(1, sum(1 for x in res if x["tipo"] == t)), 1)}
                        for t in ("ubicacion", "explicacion")},
           "resultados": res}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", default="qwen3.5-4b-personal:v7-32k")
    args = ap.parse_args(argv)
    filas = [json.loads(l) for l in (DATOS / "holdout_repo_ext.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    modelos = [m.strip() for m in args.modelos.split(",") if m.strip()]
    todo = []
    for m in modelos:
        print(f"\n=== Holdout repos: {m} ({len(filas)} ejemplos) ===", flush=True)
        r = evaluar(m, filas)
        todo.append(r)
        print(f"=> {m}: aprobado {r['aprobado']}% | archivo {r['archivo_ok']}% | linea {r['linea_ok']}% | "
              f"fuente {r['fuente_ok']}% | kw {r['kw_ok']}% | breve {r['breve_ok']}% | "
              f"por tipo {r['por_tipo']} | {r['segundos']}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    salida = OUT / f"eval_repo_holdout_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    salida.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "resultados": todo},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGuardado: {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
