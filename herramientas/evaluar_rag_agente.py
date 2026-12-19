#!/usr/bin/env python3
"""Evaluacion END-TO-END del RAG con el agente `personal` (12 tareas reales).

Cada tarea lanza el agente real (OpenCode + MCP ia-local), exige que use
`ia-local_buscar_documentos`, que responda con el contenido correcto y que cite
el archivo y una pagina/linea/diapositiva.

Uso:
    python evaluar_rag_agente.py
    python evaluar_rag_agente.py --solo rag_cmmi,rag_pptx
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

WORKDIR = Path(r"C:\Users\gaele\IA-Local")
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


# (id, pregunta, archivos esperados (subcadenas normalizadas), regex de respuesta)
TAREAS = [
    ("rag_esteganografia", "Según mis documentos, ¿qué es la esteganografía? Cita archivo y página.",
     ["esteganografia.pdf"], r"escritura oculta|esconder|stegan|ocultar"),
    ("rag_ddl", "Según mis documentos, ¿qué son las operaciones DDL y DML? Cita archivo y página.",
     ["operaciones_ddl_dml.pdf"], r"definicion de datos|manipulacion de datos|estructura|create|insert"),
    ("rag_python_property", "Según mis documentos, ¿cómo funciona @property para definir getters y setters en Python según la guía? Cita archivo y líneas.",
     ["guia_tercer_parcial_programacion_python"], r"property|setter|getter|validar"),
    ("rag_cmmi", "Según mis documentos, ¿qué es CMMI? Cita archivo y página.",
     ["cmmi 1.pdf", "cmmi.docx"], r"madurez|capability|modelo|procesos"),
    ("rag_saas", "Según mis documentos, ¿qué diferencia hay entre software como servicio (SaaS) y como producto (SaaP)? Cita archivo y página.",
     ["saas vs saap"], r"servicio|producto|pago|suscripcion", False),
    ("rag_indexeddb", "Según mis documentos, ¿qué es IndexedDB? Cita archivo y página.",
     ["indexeddb.pdf", "indexeddb.docx"], r"navegador|cliente|base de datos|almacenamiento"),
    ("rag_vpn", "¿Cómo se montó la práctica de VPN con WireGuard? Cita archivo y página.",
     ["vpn.pdf"], r"wireguard|raspberry|duckdns|vpn"),
    ("rag_k8s", "Según mis documentos de la carpeta Estudio, ¿qué microservicios y responsabilidades lista la arquitectura de Resilencia-Kubernetes? Cita archivo y líneas.",
     ["01.arquitectura.md"], r"order-service|inventory-service|payment-service|user-service"),
    ("rag_peppers", "Según mis documentos, ¿qué arquitectura y alcance tiene el sistema de Pepper's Pizza? Cita archivo y líneas.",
     ["peppers/docs/arquitectura.md", "peppers/docs/implementacion.md", "peppers/readme.md"],
     r"pepper|multi-sucursal|sucursal|inventario|cedis"),
    ("rag_esimma_mongo", "En mis documentos de la carpeta Estudio hay un archivo sobre el esquema MongoDB para auditoría y telemetría de E-SIIMA Killer; ¿qué colecciones y campos define? Cita archivo y líneas.",
     ["mongodb_esquema_auditoria.md"], r"auditor|telemetr|esimma_analytics|coleccion"),
    ("rag_render", "Según mis documentos, ¿cómo se despliega Vigía Bursátil en Render según la guía? Cita archivo y líneas.",
     ["deploy_render.md"], r"render|github|cron-job|environment"),
    ("rag_pptx_dba", "Según las diapositivas de Administrador_BD, ¿qué es un DBA? Cita archivo y diapositiva/página.",
     ["administrador_bd.pptx"], r"dba|base de datos|decisiones|datos"),
]


def revisar(res: dict, tarea: tuple) -> list[str]:
    tid, _prompt, esperados, patron = tarea[:4]
    requiere_ubicacion = tarea[4] if len(tarea) > 4 else True
    f: list[str] = []
    if not res.get("ok_cli"):
        f.append(f"CLI rc={res.get('rc')}")
    if not ejecutada(res, "buscar_documentos"):
        f.append("no llamo a buscar_documentos")
    low = norm(res.get("final", ""))
    if not any(e in low for e in esperados):
        f.append("no cita el archivo esperado")
    if not re.search(patron, low):
        f.append("no responde lo esperado")
    if requiere_ubicacion and not re.search(r"\b(pag|pagina|linea|lineas|diapositiva|slide)\b", low):
        f.append("sin cita de pagina/linea/diapositiva")
    if len(res.get("final", "")) > 4500:
        f.append(f"respuesta larga ({len(res['final'])} chars)")
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--prefijo-titulo", default="rag-agent")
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
        print(f"    {'OK  ' if ok else 'FALLO'} | {res['segundos']}s | tools={tools or '-'} | final={res['final'][:180]!r}", flush=True)
        for fl in fallos:
            print(f"      - {fl}", flush=True)
        resultados.append({"id": tid, "prompt": tarea[1], "ok": ok, "fallos": fallos,
                           "segundos": res["segundos"], "rc": res["rc"], "sessionID": res["sessionID"],
                           "tools": [{"tool": t.get("tool"), "status": t.get("status")} for t in res["tools"]],
                           "final": res["final"], "tokens": res["tokens"], "errores_evento": res["errores_evento"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    salida = OUT_DIR / f"eval_rag_agente_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    salida.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"), "cli": cli,
                                  "resultados": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in resultados if r["ok"])
    print(f"\nRESUMEN RAG agente: {n_ok}/{len(resultados)} tareas OK | {round(time.time() - t0, 1)}s | guardado: {salida}")
    return 0 if n_ok == len(resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
