#!/usr/bin/env python3
"""Estado de las correcciones reales del usuario y preparacion de la ronda 6.

Lee <IA_LOCAL_QLORA>/datos/nuevos.jsonl (lo escribe `guardar_correccion` / comando `/corrige`),
valida y deduplica, avisa si algun prompt solapa con los evaluadores (ciego/dev) y, cuando
hay al menos --minimo correcciones (50 por defecto), exporta:

  - train_r6_correcciones.jsonl  (solo correcciones reales en formato messages)
  - train_r6.jsonl               (replay completo: train_r4 + ejemplos de herramientas de ronda 5
                                   + correcciones reales, sin duplicados de prompt)

Uso:
    python preparar_ronda6.py                 # solo informe de progreso
    python preparar_ronda6.py --exportar      # exporta si hay >= 50 correcciones
    python preparar_ronda6.py --minimo 40 --exportar
"""
from __future__ import annotations

import os

import argparse
import importlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

DATOS = Path(__file__).resolve().parent / "datos"
NUEVOS = DATOS / "nuevos.jsonl"
TOOLS_DIR = Path(__file__).resolve().parent.parent / "herramientas"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def leer_correcciones() -> tuple[list[dict], int, int]:
    """Devuelve (correcciones unicas, total lineas, invalidas)."""
    if not NUEVOS.exists():
        return [], 0, 0
    vistas: dict[str, dict] = {}
    total = invalidas = 0
    for line in NUEVOS.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        total += 1
        try:
            o = json.loads(line)
        except Exception:  # noqa: BLE001
            invalidas += 1
            continue
        prompt = str(o.get("prompt") or "").strip()
        respuesta = str(o.get("respuesta") or o.get("respuesta_ideal") or "").strip()
        if not prompt or not respuesta:
            invalidas += 1
            continue
        # limpia caracteres de control (p. ej. \u0007) salvo \n y tab
        respuesta = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", respuesta)
        k = norm(prompt)
        if not k:
            invalidas += 1
            continue
        vistas[k] = {"prompt": prompt, "respuesta": respuesta, "categoria": str(o.get("categoria") or "correccion")}
    return list(vistas.values()), total, invalidas


def prompts_evaluadores() -> set[str]:
    out: set[str] = set()
    if not TOOLS_DIR.exists():
        return out
    sys.path.insert(0, str(TOOLS_DIR))
    try:
        ec = importlib.import_module("evaluar_ciego")
        for _g, _n, prompt, _c in getattr(ec, "SINGLE", []):
            out.add(norm(prompt))
        for _g, _n, turnos, _c in getattr(ec, "MULTI", []):
            for t in turnos:
                out.add(norm(t))
    except Exception:  # noqa: BLE001
        pass
    for modname in ("evaluar_tools_personal", "evaluar_tools_personal_v2"):
        try:
            mod = importlib.import_module(modname)
            for t in getattr(mod, "TAREAS", []):
                out.add(norm(t[1]))
        except Exception:  # noqa: BLE001
            pass
    return out


def exportar(correcciones: list[dict]) -> None:
    # 1) Solo correcciones reales
    correcciones_path = DATOS / "train_r6_correcciones.jsonl"
    with correcciones_path.open("w", encoding="utf-8") as f:
        for c in correcciones:
            fila = {"messages": [{"role": "user", "content": c["prompt"]},
                                 {"role": "assistant", "content": c["respuesta"]}],
                    "categoria": c["categoria"], "origen": "correccion_real"}
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")

    # 2) Replay completo (r4) + ejemplos de herramientas de ronda 5 + correcciones reales
    usados: set[str] = set()
    filas: list[dict] = []
    fuentes = []
    replay = DATOS / "train_r4.jsonl"
    if replay.exists():
        for line in replay.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            k = norm(o["messages"][0]["content"])
            if k in usados:
                continue
            usados.add(k)
            filas.append(o)
        fuentes.append(f"train_r4={len(filas)}")
    tools = DATOS / "train_r5.jsonl"
    n_tools = 0
    if tools.exists():
        for line in tools.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if "tools" not in o:
                continue
            # los ejemplos de herramienta pueden compartir el primer prompt (llamada vs respuesta final):
            # se deduplican por conversacion completa, no solo por el primer mensaje
            k = "tool::" + norm(json.dumps(o["messages"], ensure_ascii=False, sort_keys=True))
            if k in usados:
                continue
            usados.add(k)
            filas.append(o)
            n_tools += 1
        fuentes.append(f"tools_r5={n_tools}")
    n_corr = 0
    for c in correcciones:
        k = norm(c["prompt"])
        if k in usados:
            continue
        usados.add(k)
        filas.append({"messages": [{"role": "user", "content": c["prompt"]},
                                   {"role": "assistant", "content": c["respuesta"]}],
                      "categoria": c["categoria"], "origen": "correccion_real"})
        n_corr += 1
    fuentes.append(f"correcciones={n_corr}")
    train_path = DATOS / "train_r6.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for o in filas:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"Exportado: {correcciones_path.name} ({len(correcciones)} filas)")
    print(f"Exportado: {train_path.name} ({len(filas)} filas: {', '.join(fuentes)})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimo", type=int, default=50, help="correcciones unicas necesarias para exportar (50)")
    ap.add_argument("--exportar", action="store_true", help="generar train_r6_correcciones.jsonl y train_r6.jsonl")
    args = ap.parse_args(argv)

    correcciones, total, invalidas = leer_correcciones()
    n = len(correcciones)
    cats = Counter(c["categoria"] for c in correcciones)
    print(f"Correcciones reales: {n} unicas ({total} lineas en {NUEVOS.name}, {invalidas} invalidas)")
    print(f"Progreso para ronda 6 (minimo {args.minimo}): {n}/{args.minimo} ({round(100 * min(n, args.minimo) / max(args.minimo, 1))}%)")
    if cats:
        print("Categorias:", dict(cats.most_common()))

    evals = prompts_evaluadores()
    solapes = [c["prompt"] for c in correcciones if norm(c["prompt"]) in evals]
    if solapes:
        print(f"AVISO: {len(solapes)} correccion(es) coinciden con prompts de evaluadores; crea un holdout nuevo antes de reentrenar:")
        for p in solapes[:10]:
            print("  -", p[:90])

    if n < args.minimo:
        print(f"Faltan {args.minimo - n} correcciones para exportar el dataset de ronda 6.")
        if args.exportar:
            print("No se exporta todavia (--exportar ignorado).")
            return 2
        return 0

    if not args.exportar:
        print("Listo para exportar: vuelve a ejecutar con --exportar")
        return 0
    exportar(correcciones)
    print("Siguiente paso sugerido (cuando revises el holdout y la mezcla):")
    print("  python qlora/entrenar_qlora.py --continuar qlora/salida/adapter_v7 "
          "--train-archivo train_r6.jsonl --val-archivo val_r5.jsonl --epochs 1 --lr 3e-5 "
          "--grad-accum 8 --ordenar-longitud --salida-nombre adapter_v9")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
