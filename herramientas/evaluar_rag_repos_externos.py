#!/usr/bin/env python3
"""Evaluacion RAG de repositorios externos indexados (Flask/Express) con el agente personal."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
import config_ia as cfg

WORKDIR = cfg.HOME
TOOLS = WORKDIR / "herramientas"
OUT_DIR = WORKDIR / "revisiones"
sys.path.insert(0, str(TOOLS))
from evaluar_tools_personal import buscar_cli, correr, ejecutada  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s)


TAREAS = [
    ("ext_flask_addrule", "En el repositorio externo Flask (repo externo-flask), ¿dónde está definida la función `add_url_rule` de la clase Flask? Cita repo, archivo y línea.",
     "externo-flask", "sansio/app.py", 606, r"add_url_rule"),
    ("ext_flask_helpers", "En el repositorio externo Flask (repo externo-flask), ¿en qué archivo y línea está `send_from_directory` y cuál es su firma? Cita archivo y línea.",
     "externo-flask", "src/flask/helpers.py", 543, r"send_from_directory"),
    ("ext_flask_maxage", "En el repositorio externo Flask (repo externo-flask), busca `get_send_file_max_age` de la clase Flask (no Blueprint) e indica archivo y línea.",
     "externo-flask", "src/flask/app.py", 363, r"get_send_file_max_age"),
    ("ext_express_listen", "En el repositorio externo Express (repo externo-express), ¿dónde está definido `app.listen` y qué firma tiene? Cita archivo y línea.",
     "externo-express", "lib/application.js", 598, r"listen"),
    ("ext_express_use", "En el repositorio externo Express (repo externo-express), ¿dónde está definido `app.use`? Cita archivo y línea.",
     "externo-express", "lib/application.js", 190, r"app\.use|use"),
    ("ext_express_set", "En el repositorio externo Express (repo externo-express), localiza `app.set` y cita archivo y línea.",
     "externo-express", "lib/application.js", 351, r"app\.set|set"),
]


def revisar(res: dict, tarea: tuple) -> list[str]:
    tid, _prompt, repo, archivo, linea, patron = tarea
    f: list[str] = []
    if not res.get("ok_cli"):
        f.append(f"CLI rc={res.get('rc')}")
    herramientas = ejecutada(res, "buscar_simbolos") + ejecutada(res, "buscar_codigo")
    if not herramientas:
        f.append("no llamo a buscar_simbolos/buscar_codigo")
    low = norm(res.get("final", ""))
    if norm(archivo) not in low and norm(Path(archivo).name) not in low:
        f.append("no cita el archivo esperado")
    if not re.search(rf"\b{linea}\b", res.get("final", "")):
        f.append(f"no da la linea {linea}")
    if not re.search(patron, low):
        f.append("no responde lo esperado")
    if len(res.get("final", "")) > 1500:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--prefijo-titulo", default="ext-rag")
    args = ap.parse_args(argv)
    filtros = [x.strip() for x in args.solo.split(",") if x.strip()]
    cli = buscar_cli()
    resultados = []
    t0 = time.time()
    for tarea in TAREAS:
        tid = tarea[0]
        if filtros and not any(tid.startswith(f) for f in filtros):
            continue
        print(f"\n>>> [{tid}] {tarea[1][:100]}", flush=True)
        res = correr(cli, f"{args.prefijo_titulo}-{tid}", tarea[1], timeout=args.timeout)
        fallos = revisar(res, tarea)
        ok = not fallos
        tools = [f"{t.get('tool')}({'ok' if t.get('status') == 'completed' else t.get('status')})" for t in res["tools"]]
        print(f"    {'OK  ' if ok else 'FALLO'} | {res['segundos']}s | tools={tools or '-'} | final={res['final'][:200]!r}", flush=True)
        for fl in fallos:
            print(f"      - {fl}", flush=True)
        resultados.append({"id": tid, "prompt": tarea[1], "ok": ok, "fallos": fallos,
                           "segundos": res["segundos"], "rc": res["rc"], "sessionID": res["sessionID"],
                           "tools": [{"tool": t.get("tool"), "status": t.get("status")} for t in res["tools"]],
                           "final": res["final"], "tokens": res["tokens"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    salida = OUT_DIR / f"eval_rag_repos_externos_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    salida.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "cli": cli,
                                  "resultados": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in resultados if r["ok"])
    print(f"\nRESUMEN RAG externos: {n_ok}/{len(resultados)} tareas OK | {round(time.time() - t0, 1)}s | guardado: {salida}")
    return 0 if n_ok == len(resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
