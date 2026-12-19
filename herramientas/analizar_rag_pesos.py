#!/usr/bin/env python3
"""Analisis offline de pesos del RAG con el banco real (rapido, no re-embebe).

Recoge una vez los candidatos (hasta 15) de cada pregunta con sus componentes
(sem, lex, rerank) y evalua combinaciones de peso del reranker y penalizacion
a fragmentos muy cortos (portadas/titulos). Sirve para elegir cambios y luego
verificarlos con calibrar_rag_reales.py.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrar_rag_reales as cal  # noqa: E402
import rag  # noqa: E402


def norm(s: str) -> str:
    return cal.norm(s)


def recolectar() -> list[dict]:
    datos = []
    todo = [(qid, q, esp, pat, True) for qid, q, esp, pat in cal.PREGUNTAS]
    todo += [(qid, q, None, None, False) for qid, q in cal.RUIDO]
    t0 = time.time()
    for qid, pregunta, esperados, patron, es_real in todo:
        res = rag.buscar(pregunta, k=15, umbral=-10.0)
        datos.append({
            "id": qid, "real": es_real, "esperados": esperados, "patron": patron,
            "res": [{"ruta": r["ruta"], "texto_norm": norm(r["texto"]),
                     "sem": float(r.get("score_sem") or 0), "lex": float(r.get("score_lex") or 0),
                     "rerank": float(r.get("score_rerank") or 0),
                     "largo": len(norm(r["texto"]))} for r in res],
        })
    print(f"Recolectadas {len(datos)} consultas en {time.time()-t0:.1f}s")
    return datos


def evaluar(datos: list[dict], w: float, pen: float, minlen: int = 80, umbral: float = 0.40) -> dict:
    reales = [d for d in datos if d["real"]]
    ruidos = [d for d in datos if not d["real"]]
    top1 = top3 = filtrados = 0
    fallos = []
    for d in reales:
        ranks = []
        for r in d["res"]:
            h = r["sem"] + rag.LEX_PESO * r["lex"]
            sc = (1 - w) * h + w * r["rerank"]
            if r["largo"] < minlen:
                sc -= pen
            ranks.append((sc, r))
        ranks.sort(key=lambda x: -x[0])
        pasan = [(s, r) for s, r in ranks if s >= umbral]
        if not pasan:
            filtrados += 1
            fallos.append((d["id"], "filtrado"))
            continue

        def ok(r):
            fuente = cal.fuente_ok(r["ruta"], d["esperados"])
            resp = bool(re.search(d["patron"], r["texto_norm"]))
            return fuente and resp

        if ok(pasan[0][1]):
            top1 += 1
        else:
            fallos.append((d["id"], f"top1 {pasan[0][1]['ruta']}"))
        if any(ok(r) for _s, r in pasan[:3]):
            top3 += 1
    ruido_max = 0.0
    ruido_pasa = 0
    for d in ruidos:
        best = -1.0
        for r in d["res"]:
            h = r["sem"] + rag.LEX_PESO * r["lex"]
            sc = (1 - w) * h + w * r["rerank"]
            if r["largo"] < minlen:
                sc -= pen
            best = max(best, sc)
        ruido_max = max(ruido_max, best)
        if best >= umbral:
            ruido_pasa += 1
    return {"w": w, "pen": pen, "minlen": minlen, "top1": top1, "top3": top3, "filtrados": filtrados,
            "ruido_max": round(ruido_max, 3), "ruido_pasa": ruido_pasa, "n": len(reales), "fallos": fallos[:6]}


def main() -> int:
    datos = recolectar()
    base = evaluar(datos, 0.30, 0.0, 0)
    print("ACTUAL (w=0.30, sin penalizacion):", {k: base[k] for k in ("top1", "top3", "filtrados", "ruido_max", "ruido_pasa", "n")}, "fallos:", base["fallos"])
    resultados = []
    for minlen in (0, 70, 80, 90, 100):
        for pen in (0.0, 0.04, 0.06, 0.08, 0.10, 0.12):
            if minlen == 0 and pen > 0:
                continue
            for w in (0.25, 0.30, 0.35, 0.40):
                r = evaluar(datos, w, pen, minlen)
                resultados.append(r)
    # ordenar por top1, top3, penalizacion minima y peso mas cercano a 0.30
    resultados.sort(key=lambda x: (-x["top1"], -x["top3"], x["pen"], abs(x["w"] - 0.30)))
    print(f"{'top1':>5} {'top3':>5} {'w':>5} {'pen':>5} {'minlen':>6} {'ruido':>6} {'pasa':>4}  fallos")
    for r in resultados[:25]:
        print(f"{r['top1']:>3}/{r['n']:<2} {r['top3']:>3}/{r['n']:<2} {r['w']:>5.2f} {r['pen']:>5.2f} {r['minlen']:>6} "
              f"{r['ruido_max']:>6.3f} {r['ruido_pasa']:>4}  {r['fallos']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
