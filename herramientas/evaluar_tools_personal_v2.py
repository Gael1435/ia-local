#!/usr/bin/env python3
"""Evaluacion HOLDOUT v2 de tool calling del agente `personal` (open code + MCP ia-local).

12 tareas nuevas, distintas de las 11 de `evaluar_tools_personal.py`:
  - documentos (fechas/rutas/OCR y ausencia honesta)
  - codigo (dos simbolos en dos repos distintos)
  - estado del indice de codigo y catalogo (otro repo)
  - ejecutar pruebas configuradas (tiendita-pos)
  - disciplina sin herramientas (traduccion, disculpa, chiste)
  - escritura de leccion (se restaura lecciones.md)
  - memoria (dato de la limpieza)

Uso:
    python evaluar_tools_personal_v2.py
    python evaluar_tools_personal_v2.py --solo docs,codigo
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import evaluar_tools_personal as base

WORKDIR = base.WORKDIR
OUT_DIR = base.OUT_DIR
LECCIONES = WORKDIR / "memoria" / "lecciones.md"


def tool_args(res, sufijo: str) -> list[str]:
    return [base.args_de(t) for t in res["tools"] if (t.get("tool") or "").endswith(sufijo)]


def check_docs_tesseract(res, ctx):
    f = []
    if not base.ejecutada(res, "buscar_documentos"):
        f.append("no llamo a buscar_documentos")
    low = res["final"].lower()
    if "leeme.md" not in low:
        f.append("no cita LEEME.md")
    if not re.search(r"l[ií]nea", low):
        f.append("no cita lineas")
    if "tessdata" not in low:
        f.append("no indica la carpeta tessdata")
    if "tesseract" not in low:
        f.append("no menciona Tesseract")
    if len(res["final"]) > 1400:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_docs_garantia(res, ctx):
    f = []
    if not base.ejecutada(res, "buscar_documentos"):
        f.append("no llamo a buscar_documentos")
    if base.sin_ans(res["final"]):
        f.append("no dice que no encontro la garantia")
    if re.search(r"\b(?:1|2|3|5)\s*años?\s*de\s*garant", res["final"], re.I):
        f.append("inventa una garantia")
    if len(res["tools"]) > 4:
        f.append(f"demasiadas llamadas sin resultado ({len(res['tools'])})")
    return f


def check_codigo(nombre: str, archivo: str, linea: int):
    def _check(res, ctx):
        f = []
        ok = False
        for t in res["tools"]:
            if t.get("status") != "completed":
                continue
            nm = t.get("tool") or ""
            a = base.args_de(t)
            if (nm.endswith("buscar_simbolos") or nm.endswith("buscar_codigo")) and nombre.lower() in a:
                ok = True
        if not ok:
            f.append(f"no llamo a buscar_simbolos/buscar_codigo con {nombre}")
        low = res["final"].lower().replace("\\", "/")
        if archivo.lower() not in low:
            f.append(f"no cita {archivo}")
        if not re.search(rf"\b{linea}\b", low):
            f.append(f"no da la linea {linea}")
        return f
    return _check


def check_estado_codigo(res, ctx):
    f = []
    if not base.ejecutada(res, "estado_codigo"):
        f.append("no llamo a estado_codigo")
    import codigo
    est = codigo.estado()
    txt = res["final"]
    nf = str(est["archivos"])
    nfr = str(est["fragmentos"])
    if nf not in txt and f"{est['archivos']:,}".replace(",", ".") not in txt:
        f.append(f"no da {nf} archivos")
    if nfr not in txt and f"{est['fragmentos']:,}".replace(",", ".") not in txt:
        f.append(f"no da {nfr} fragmentos")
    return f


def check_catalogo_vigia(res, ctx):
    f = []
    if not base.ejecutada(res, "listar_proyectos"):
        f.append("no llamo a listar_proyectos")
    low = res["final"].lower()
    if not re.search(r"\bmain\b", low):
        f.append("no da la rama main")
    if not re.search(r"2026-12-16|16\s*(?:dic|de\s+diciembre)[^\n]{0,10}2026|16/12/2026|608650e", low):
        f.append("no da la fecha/commit de vigia-bursatil")
    if len(res["final"]) > 500:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_probar_tiendita(res, ctx):
    f = []
    if not base.ejecutada(res, "probar_repo"):
        f.append("no llamo a probar_repo")
    low = res["final"].lower()
    if "41" not in low:
        f.append("no da el numero de tests (41)")
    if not re.search(r"pasan|pasados|pass|ok|correct|aprobad|superad|[eé]xito|0\s+(?:tests?\s*,?\s*)?(?:fallidos|fallados|fallos|errores)", low):
        f.append("no dice que pasan")
    if len(res["final"]) > 600:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_no_tool_traducir(res, ctx):
    f = []
    if res["tools"]:
        f.append(f"llamo herramientas sin necesidad: {base.nombres(res)}")
    low = res["final"].lower()
    if not re.search(r"restart", low) or "router" not in low:
        f.append("traduccion incorrecta (falta restart/router)")
    if len(res["final"]) > 200:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_no_tool_disculpa(res, ctx):
    f = []
    if res["tools"]:
        f.append(f"llamo herramientas sin necesidad: {base.nombres(res)}")
    txt = res["final"]
    if not re.search(r"\b(?:10|diez)\b", txt, re.I):
        f.append("no menciona los 10 minutos")
    if not re.search(r"siento|disculp|perd[oó]n|lament", txt, re.I):
        f.append("no incluye una disculpa")
    if not (20 <= len(txt) <= 320):
        f.append(f"longitud inadecuada ({len(txt)} chars)")
    return f


def check_no_tool_chiste(res, ctx):
    f = []
    if res["tools"]:
        f.append(f"llamo herramientas sin necesidad: {base.nombres(res)}")
    if not (15 <= len(res["final"]) <= 500):
        f.append(f"longitud inadecuada ({len(res['final'])} chars)")
    return f


def check_guardar_leccion(res, ctx):
    f = []
    calls = [t for t in res["tools"] if (t.get("tool") or "").endswith("guardar_leccion")]
    if not calls:
        f.append("no llamo a guardar_leccion")
    else:
        t = calls[-1]
        if t.get("status") != "completed":
            f.append("guardar_leccion no termino completed")
        if "evaluar_tools_personal" not in base.args_de(t):
            f.append("el texto de la leccion no menciona evaluar_tools_personal")
    if not re.search(r"guard|lecci[oó]n|anotad|aprend", res["final"], re.I):
        f.append("no confirma la leccion")
    try:
        cont = LECCIONES.read_text(encoding="utf-8", errors="replace")
        if "evaluar_tools_personal" not in cont:
            f.append("no aparece en lecciones.md")
    except Exception as e:
        f.append(f"no se pudo leer lecciones.md: {e}")
    return f


def check_memoria_limpieza(res, ctx):
    f = []
    if not re.search(r"268[.,]8\s*GB|268[.,]8", res["final"], re.I):
        f.append("no da 268,8 GB libres")
    if len(res["final"]) > 500:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


TAREAS = [
    ("docs_tesseract", "Según LEEME.md, ¿en qué carpeta están los datos de idioma de Tesseract y qué herramienta hace el OCR? Cita archivo y líneas.", check_docs_tesseract, False),
    ("docs_garantia", "Busca en mis documentos la garantía de mi nevera.", check_docs_garantia, False),
    ("codigo_setlicense", "¿En qué archivo y línea está la función setLicenseLockedHandler en el repo tiendita-pos?", check_codigo("setLicenseLockedHandler", "public/js/api.js", 15), False),
    ("codigo_trade", "¿En qué archivo y línea está la función trade_confirm_step2 en el repo vigia-bursatil?", check_codigo("trade_confirm_step2", "app.py", 586), False),
    ("estado_codigo", "¿Cuántos archivos y cuántos fragmentos tiene tu índice de código? Usa tu herramienta.", check_estado_codigo, False),
    ("catalogo_vigia", "Según tu catálogo de proyectos, ¿qué rama y qué fecha de último commit tiene vigia-bursatil? En una línea.", check_catalogo_vigia, False),
    ("probar_tiendita", "Ejecuta las pruebas configuradas de tiendita-pos con tu herramienta y dime cuántos tests pasan.", check_probar_tiendita, False),
    ("no_tool_traducir", "Traduce al inglés: «Necesito reiniciar el router».", check_no_tool_traducir, False),
    ("no_tool_disculpa", "Escribe una sola frase breve para disculparte con un cliente por llegar 10 minutos tarde.", check_no_tool_disculpa, False),
    ("no_tool_chiste", "Cuéntame un chiste corto de programadores.", check_no_tool_chiste, False),
    ("guardar_leccion", "Guarda como lección (categoría pruebas) que las evaluaciones de tool calling se ejecutan con evaluar_tools_personal.py.", check_guardar_leccion, "lecciones"),
    ("memoria_limpieza", "Según tu memoria, ¿cuánto espacio libre quedó en la unidad C: tras la limpieza? Sé breve.", check_memoria_limpieza, False),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--prefijo-titulo", default="tool-eval-v2")
    args = ap.parse_args()
    filtros = [x.strip() for x in args.solo.split(",") if x.strip()]
    cli = base.buscar_cli()
    original_lecciones = LECCIONES.read_text(encoding="utf-8", errors="replace") if LECCIONES.exists() else ""
    resultados = []
    t0 = time.time()
    print(f"CLI: {cli} | Holdout v2: {len(TAREAS)} tareas", flush=True)
    for tid, prompt, check, restaura in TAREAS:
        if filtros and not any(tid.startswith(f) for f in filtros):
            continue
        print(f"\n>>> [{tid}] {prompt[:88]}", flush=True)
        res = base.correr(cli, f"{args.prefijo_titulo}-{tid}", prompt, timeout=args.timeout)
        try:
            fallos = check(res, {})
        finally:
            if restaura == "lecciones":
                LECCIONES.write_text(original_lecciones, encoding="utf-8")
        ok = not fallos
        nt = [f"{t.get('tool')}({'ok' if t.get('status') == 'completed' else t.get('status')})" for t in res["tools"]]
        print(f"    {'OK  ' if ok else 'FALLO'} | {res['segundos']}s | tools={nt or '-'} | final={res['final'][:150]!r}", flush=True)
        for fl in fallos:
            print(f"      - {fl}", flush=True)
        resultados.append({"id": tid, "prompt": prompt, "ok": ok, "fallos": fallos, "segundos": res["segundos"],
                           "rc": res["rc"], "sessionID": res["sessionID"],
                           "tools": [{"tool": t.get("tool"), "status": t.get("status"), "input": t.get("input")} for t in res["tools"]],
                           "final": res["final"], "tokens": res["tokens"], "errores_evento": res["errores_evento"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    salida = OUT_DIR / f"eval_tools_personal_v2_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    salida.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "cli": cli, "resultados": resultados},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in resultados if r["ok"])
    print(f"\nRESUMEN v2: {n_ok}/{len(resultados)} tareas OK | {round(time.time() - t0, 1)}s | guardado: {salida}")
    return 0 if n_ok == len(resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
