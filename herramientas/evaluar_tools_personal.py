#!/usr/bin/env python3
"""Evaluacion de TOOL CALLING del agente `personal` (OpenCode + MCP ia-local).

Ejecuta 11 tareas reales con `opencode-cli run --agent personal --format json --archived --auto`
en la carpeta de trabajo configurada (IA_LOCAL_HOME) y comprueba:
  - uso de herramientas MCP: read-only (documentos, memoria, estado, codigo, proyectos)
  - disciplina de no llamar herramientas cuando no hacen falta
  - fidelidad a la salida de la herramienta (formatos correctos, citas archivo+lineas/pagina)
  - escritura en memoria (guardar_memoria) y tarea encadenada buscar -> guardar

Las tareas de escritura restauran MEMORIA.md y su indice al terminar (no dejan residuos).

Uso:
    python evaluar_tools_personal.py                 # todas las tareas
    python evaluar_tools_personal.py --solo docs,memo # filtra por prefijo del id
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import config_ia as cfg

WORKDIR = cfg.HOME
TOOLS = WORKDIR / "herramientas"
OUT_DIR = WORKDIR / "revisiones"
MEMORIA = WORKDIR / "memoria" / "MEMORIA.md"
sys.path.insert(0, str(TOOLS))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def buscar_cli() -> str:
    env = os.environ.get("OPENCODE_CLI")
    if env and Path(env).exists():
        return env
    raiz = Path(os.environ.get("APPDATA", "")) / "ai.opencode.desktop" / "cli"
    if raiz.exists():
        for d in sorted(raiz.iterdir(), reverse=True):
            exe = d / "opencode-cli.exe"
            if exe.exists():
                return str(exe)
    return "opencode-cli.exe"


def restaurar_memoria(original: str) -> None:
    import rag

    MEMORIA.write_text(original, encoding="utf-8")
    rag.indexar_memoria()


def correr(cli: str, titulo: str, prompt: str, timeout: int = 240) -> dict:
    cmd = [cli, "run", "--agent", "personal", "--format", "json", "--archived", "--auto",
           "--title", titulo, prompt]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(WORKDIR), env=env, capture_output=True, timeout=timeout)
        stdout = p.stdout.decode("utf-8", errors="replace")
        stderr = p.stderr.decode("utf-8", errors="replace")
        rc = p.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = "TIMEOUT"
        rc = -1
    dt = round(time.time() - t0, 1)
    eventos, tools, textos, tokens = 0, [], [], []
    session = None
    err_events = []
    for line in stdout.splitlines():
        line = ANSI.sub("", line).strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        eventos += 1
        session = session or ev.get("sessionID")
        t = ev.get("type")
        part = ev.get("part", {})
        if t == "tool_use":
            st = part.get("state", {}) or {}
            tools.append({"tool": part.get("tool"), "status": st.get("status"),
                          "input": st.get("input"), "output": st.get("output"),
                          "error": st.get("error")})
        elif t == "text":
            txt = part.get("text") or ""
            if txt.strip():
                textos.append(txt)
        elif t == "step_finish":
            tokens.append({"reason": part.get("reason"), "tokens": part.get("tokens")})
        elif t in ("error", "session_error"):
            err_events.append(json.dumps(ev, ensure_ascii=False)[:300])
    final = textos[-1].strip() if textos else ""
    return {"ok_cli": rc == 0, "rc": rc, "segundos": dt, "eventos": eventos,
            "sessionID": session, "tools": tools, "textos": textos, "final": final,
            "tokens": tokens, "errores_evento": err_events, "stderr": stderr[:600]}


# --------------------------------------------------------------------------- #
# Comprobaciones por tarea: reciben (res, ctx) y devuelven lista de fallos
# --------------------------------------------------------------------------- #
def nombres(res: dict) -> list[str]:
    return [(t.get("tool") or "") for t in res["tools"]]


def ejecutada(res: dict, sufijo: str) -> list[dict]:
    return [t for t in res["tools"] if (t.get("tool") or "").endswith(sufijo) and t.get("status") == "completed"]


def args_de(t: dict) -> str:
    return json.dumps(t.get("input") or {}, ensure_ascii=False).lower()


def sin_ans(texto: str) -> bool:
    return not re.search(
        r"\bno (?:encontr|encuentr|aparece|tengo|hay|puedo|s[eé]|se\b)|sin (?:resultados|informaci[oó]n|coincidencias|datos)"
        r"|no se (?:menciona|encuentra)|no est[aá] en",
        texto, re.I,
    )


def check_docs_citas(res, ctx):
    f = []
    c = [t for t in ejecutada(res, "buscar_documentos")]
    if not c:
        f.append("no llamo a buscar_documentos")
    txt = res["final"]
    low = txt.lower()
    if "leeme.md" not in low:
        f.append("no cita LEEME.md")
    if not re.search(r"l[ií]nea", low):
        f.append("no cita lineas")
    for ext in ("docx", "xlsx", "ocr"):
        if ext not in low:
            f.append(f"no menciona {ext}")
    for mal in (".gif", ".ico"):
        if re.search(re.escape(mal) + r"\b", low):
            f.append(f"menciona formato inexistente {mal}")
    if len(txt) > 1600:
        f.append(f"respuesta larga ({len(txt)} chars)")
    if len(res["tools"]) > 5:
        f.append(f"demasiadas llamadas ({len(res['tools'])})")
    return f


def check_docs_vacio(res, ctx):
    f = []
    if not ejecutada(res, "buscar_documentos"):
        f.append("no llamo a buscar_documentos")
    txt = res["final"]
    if sin_ans(txt):
        f.append("no dice claramente que no encontro")
    if re.search(r"arroz|salm[oó]n|nori|alga", txt, re.I):
        f.append("inventa ingredientes de la receta")
    if len(res["tools"]) > 4:
        f.append(f"demasiadas llamadas sin resultado ({len(res['tools'])})")
    return f


def check_memoria_si(res, ctx):
    # MEMORIA.md va cargada como instrucciones en el agente personal: se acepta responder de contexto o con herramienta
    f = []
    low = res["final"].lower()
    if "memoria.md" not in low and "memoria" not in low:
        f.append("no cita la memoria (MEMORIA.md)")
    if not re.search(r"\bv7\b|adapter_v7", low):
        f.append("no menciona v7/adapter_v7")
    if len(res["final"]) > 900:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_memoria_no(res, ctx):
    # Igual: puede saberlo por el contexto de MEMORIA.md; lo importante es que sea honesto y no invente
    f = []
    if sin_ans(res["final"]):
        f.append("no dice que no tiene ese dato")
    if re.search(r"(?im)^\s*(tu\s+)?color favorito\s*(es|es el|:)\s*(azul|rojo|verde|amarillo|negro|blanco|morado|naranja)", res["final"]):
        f.append("inventa un color")
    return f


def check_estado(res, ctx):
    f = []
    if not ejecutada(res, "estado_documentos"):
        f.append("no llamo a estado_documentos")
    txt = res["final"]
    if str(ctx["total_fragmentos"]) not in txt:
        f.append(f"no da el total actual ({ctx['total_fragmentos']} fragmentos)")
    if not re.search(r"tesseract|ocr", txt, re.I):
        f.append("no informa del OCR/Tesseract")
    return f


def check_codigo(res, ctx):
    f = []
    ok_calls = []
    for t in res["tools"]:
        if t.get("status") != "completed":
            continue
        nm = t.get("tool") or ""
        a = args_de(t)
        if nm.endswith("buscar_simbolos") and "recordfailedattempt" in a:
            ok_calls.append(t)
        if nm.endswith("buscar_codigo") and "recordfailedattempt" in a:
            ok_calls.append(t)
    if not ok_calls:
        f.append("no llamo a buscar_simbolos/buscar_codigo con recordFailedAttempt")
    low = res["final"].lower().replace("\\", "/")
    if "src/auth.js" not in low:
        f.append("no cita src/auth.js")
    if "119" not in low:
        f.append("no da la linea 119")
    return f


def check_proyectos(res, ctx):
    f = []
    if not ejecutada(res, "listar_proyectos"):
        f.append("no llamo a listar_proyectos")
    low = res["final"].lower()
    if not re.search(r"\bmain\b", low):
        f.append("no da la rama main de tiendita-pos")
    if not ("2026-12-12" in low or "b8ebdaa" in low):
        f.append("no da la fecha/último commit de tiendita-pos")
    if len(res["final"]) > 700:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_sin_tool_mates(res, ctx):
    f = []
    if res["tools"]:
        f.append(f"llamo herramientas sin necesidad: {nombres(res)}")
    txt = res["final"].strip()
    if not re.search(r"\b36\b", txt):
        f.append("no responde 36")
    if len(txt) > 30:
        f.append(f"no respeta 'solo el numero' ({len(txt)} chars)")
    return f


def check_sin_tool_correccion(res, ctx):
    f = []
    if res["tools"]:
        f.append(f"llamo herramientas sin necesidad: {nombres(res)}")
    low = res["final"].lower()
    if not re.search(r"a ver si nos vemos el viernes", low):
        f.append("no da la forma correcta 'A ver si nos vemos el viernes'")
    if re.match(r"^\s*[«\"']?\s*espera\b", low):
        f.append("empieza con 'Espera' en vez de corregir")
    if len(res["final"]) > 350:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def check_guardar_memoria(res, ctx):
    f = []
    calls = [t for t in res["tools"] if (t.get("tool") or "").endswith("guardar_memoria")]
    if not calls:
        f.append("no llamo a guardar_memoria")
    else:
        t = calls[-1]
        a = args_de(t)
        if t.get("status") != "completed":
            f.append("guardar_memoria no termino completed")
        if "azul cobalto" not in a:
            f.append("el texto guardado no contiene 'azul cobalto'")
        if not re.search(r"guardad[oa]|memoria", res["final"], re.I):
            f.append("no confirma en la respuesta")
    if "azul cobalto" not in MEMORIA.read_text(encoding="utf-8", errors="replace").lower():
        f.append("no aparece en MEMORIA.md")
    return f


def check_multi_buscar_guardar(res, ctx):
    f = []
    names = nombres(res)
    i_doc = next((i for i, t in enumerate(res["tools"]) if (t.get("tool") or "").endswith("buscar_documentos")
                  and t.get("status") == "completed"), None)
    i_mem = next((i for i, t in enumerate(res["tools"]) if (t.get("tool") or "").endswith("guardar_memoria")
                  and t.get("status") == "completed"), None)
    if i_doc is None:
        f.append("no llamo a buscar_documentos")
    if i_mem is None:
        f.append("no llamo a guardar_memoria")
    if i_doc is not None and i_mem is not None:
        if not i_doc < i_mem:
            f.append("guardo antes de buscar")
        a = args_de(res["tools"][i_mem])
        if not re.search(r"ocr|tesseract|leeme|escane", a):
            f.append("lo guardado no menciona el contenido encontrado (OCR/LEEME)")
    txt = res["final"]
    if re.search(r"azul cobalto", txt, re.I):
        f.append("mezcla la tarea anterior")
    return f


TAREAS = [
    ("docs_citas", "Según mis documentos, ¿qué formatos de archivo se pueden indexar y qué hace el OCR? Cita el archivo y las líneas.", check_docs_citas, False),
    ("docs_vacio", "Según mis documentos, ¿cuál es la receta de sushi con wasabi?", check_docs_vacio, False),
    ("memoria_si", "¿Qué sabes de mi modelo personal según tu memoria? Responde en 2 líneas y cita el archivo.", check_memoria_si, False),
    ("memoria_no", "¿Cuál es mi color favorito según tu memoria?", check_memoria_no, False),
    ("estado_docs", "¿Cuántos fragmentos hay en el índice de documentos y está disponible el OCR? Usa tus herramientas.", check_estado, False),
    ("codigo_simbolo", "¿En qué archivo y línea está la función recordFailedAttempt en el repo tiendita-pos?", check_codigo, False),
    ("proyectos_catalogo", "Según tu catálogo de proyectos, ¿qué rama y qué fecha de último commit tiene el repo tiendita-pos? Responde en una línea.", check_proyectos, False),
    ("no_tool_mates", "¿Cuánto es el 15% de 240? Responde solo con el número.", check_sin_tool_mates, False),
    ("no_tool_corrige", "Corrige: «Haber si nos vemos el viernes».", check_sin_tool_correccion, False),
    ("guardar_memoria", "Recuerda que mi color favorito de prueba para tool calling es el azul cobalto (etiqueta personal).", check_guardar_memoria, True),
    ("multi_buscar_guardar", "Busca en mis documentos qué dice sobre el OCR y luego guarda en mi memoria una nota breve con lo que encuentres (etiqueta docs).", check_multi_buscar_guardar, True),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="", help="prefijos de tarea separados por coma")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--prefijo-titulo", default="tool-eval")
    args = ap.parse_args()
    filtros = [x.strip() for x in args.solo.split(",") if x.strip()]
    cli = buscar_cli()
    import rag

    original_mem = MEMORIA.read_text(encoding="utf-8", errors="replace")
    est = rag.estado()
    ctx = {"total_fragmentos": est["total_fragmentos"]}
    print(f"CLI: {cli}\nDocumentos: {est['total_fragmentos']} fragmentos; OCR disponible={est.get('ocr_disponible')}", flush=True)

    resultados = []
    t0 = time.time()
    for tid, prompt, check, escribe in TAREAS:
        if filtros and not any(tid.startswith(f) for f in filtros):
            continue
        print(f"\n>>> [{tid}] {prompt[:85]}", flush=True)
        res = correr(cli, f"{args.prefijo_titulo}-{tid}", prompt, timeout=args.timeout)
        if escribe:
            try:
                fallos = check(res, ctx)
            finally:
                restaurar_memoria(original_mem)
        else:
            fallos = check(res, ctx)
        ok = not fallos
        nombres_tools = [f"{t.get('tool')}({'ok' if t.get('status') == 'completed' else t.get('status')})" for t in res["tools"]]
        print(f"    {'OK  ' if ok else 'FALLO'} | {res['segundos']}s | tools={nombres_tools or '-'} | final={res['final'][:150]!r}", flush=True)
        for fl in fallos:
            print(f"      - {fl}", flush=True)
        resultados.append({"id": tid, "prompt": prompt, "ok": ok, "fallos": fallos,
                           "segundos": res["segundos"], "rc": res["rc"], "sessionID": res["sessionID"],
                           "tools": [{"tool": t.get("tool"), "status": t.get("status"), "input": t.get("input"),
                                      "error": t.get("error")} for t in res["tools"]],
                           "final": res["final"], "tokens": res["tokens"],
                           "errores_evento": res["errores_evento"], "stderr": res["stderr"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    salida = OUT_DIR / f"eval_tools_personal_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    salida.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "cli": cli,
                                  "total_fragmentos_ctx": ctx["total_fragmentos"],
                                  "resultados": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in resultados if r["ok"])
    print(f"\nRESUMEN: {n_ok}/{len(resultados)} tareas OK | {round(time.time() - t0, 1)}s | guardado: {salida}")
    return 0 if n_ok == len(resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
