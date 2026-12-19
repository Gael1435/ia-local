#!/usr/bin/env python3
"""Evaluacion automatica semanal del modelo personal (registro historico).

Ejecuta:
  - evaluar_agente.py (28 pruebas: estilo + codigo)
  - evaluar_ciego.py  (40 pruebas ciegas, sin solape con datasets)
  - evaluar_tools_personal.py (11 tareas dev de tool calling del agente `personal`)
  - evaluar_tools_personal_v2.py (12 tareas holdout de tool calling)
y anade una linea a revisiones\\eval_auto_historial.jsonl con las notas, tiempos y
diferencias respecto a la ejecucion anterior. Si una nota baja, lo marca con [ALERTA]
en el log y en revisiones\\eval_auto_alertas.txt.

Lanzado por la tarea programada de Windows `IA-Local-Evaluar` (semanal).
Log: C:\\AI\\logs_eval_auto.txt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import config_ia as cfg

BASE = cfg.HOME
TOOLS = BASE / "herramientas"
REV = BASE / "revisiones"
LOG = (cfg.LOGS / "logs_eval_auto.txt")
HIST = REV / "eval_auto_historial.jsonl"
ALERTAS = REV / "eval_auto_alertas.txt"
PY = sys.executable


def log(msg: str) -> None:
    linea = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(linea, flush=True)
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(linea + "\n")
    except Exception:
        pass


def ultimo_json(patron: str, despues: float, excluir: tuple[str, ...] = ()) -> Path | None:
    candidatos = []
    for p in glob.glob(str(REV / patron)):
        if any(x in os.path.basename(p) for x in excluir):
            continue
        try:
            if os.path.getmtime(p) >= despues - 1:
                candidatos.append(Path(p))
        except OSError:
            pass
    return max(candidatos, key=lambda p: p.stat().st_mtime) if candidatos else None


def ejecutar(script: str, args: list[str], timeout: int = 900) -> tuple[int, float, str]:
    t0 = time.time()
    try:
        r = subprocess.run([PY, "-u", str(TOOLS / script)] + args, cwd=str(BASE), capture_output=True, timeout=timeout)
        out = (r.stdout or b"").decode("utf-8", errors="replace")
        err = (r.stderr or b"").decode("utf-8", errors="replace")
        if r.returncode != 0 and err and not out.strip():
            log(f"{script} stderr: {err[-300:]}")
        return r.returncode, time.time() - t0, out
    except Exception as exc:  # noqa: BLE001
        log(f"{script} error: {exc}")
        return -1, time.time() - t0, ""


def leer_historial() -> list[dict]:
    if not HIST.exists():
        return []
    out = []
    for line in HIST.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="qwen3.5-4b-personal:latest")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--sin-tools", action="store_true", help="solo 28 + ciego (omite las suites de herramientas)")
    ap.add_argument("--sin-rag", action="store_true", help="omite la calibracion del RAG con documentos reales")
    args = ap.parse_args(argv)
    REV.mkdir(parents=True, exist_ok=True)
    log(f"=== Evaluacion automatica: {args.modelo} ===")
    previos = leer_historial()
    prev = previos[-1] if previos else {}

    t0 = time.time()

    # 1) 28 pruebas de estilo/codigo
    t = time.time()
    rc1, dt1, _ = ejecutar("evaluar_agente.py", ["--modelos", args.modelo], args.timeout)
    f1 = ultimo_json("eval_agentes_*.json", t)
    # 2) 40 pruebas ciegas
    t = time.time()
    rc2, dt2, _ = ejecutar("evaluar_ciego.py", ["--modelos", args.modelo], args.timeout)
    f2 = ultimo_json("eval_ciego_*.json", t)

    entrada: dict = {"fecha": datetime.now().isoformat(timespec="seconds"), "modelo": args.modelo}
    if f1 and f1.exists():
        try:
            d = json.loads(f1.read_text(encoding="utf-8"))
            r = d["resultados"][0]
            entrada.update({"agente_ok": r["aprobadas"], "agente_total": r["total"],
                            "agente_estilo": r["aprobadas_estilo"], "agente_codigo": r["aprobadas_codigo"],
                            "agente_fallos": [p["nombre"] for p in r["pruebas"] if not p["ok"]],
                            "agente_segundos": r["tiempo_total_s"], "agente_archivo": f1.name})
        except Exception as exc:  # noqa: BLE001
            log(f"No se pudo leer {f1}: {exc}")
    if f2 and f2.exists():
        try:
            d = json.loads(f2.read_text(encoding="utf-8"))
            r = d["resultados"][0]
            entrada.update({"ciego_ok": r["aprobadas"], "ciego_total": r["total"],
                            "ciego_estilo": r.get("aprobadas_estilo"), "ciego_codigo": r.get("aprobadas_codigo"),
                            "ciego_multiturno": r.get("aprobadas_multiturno"),
                            "ciego_fallos": [p["nombre"] for p in r["pruebas"] if not p["ok"]],
                            "ciego_segundos": r["tiempo_total_s"], "ciego_archivo": f2.name})
        except Exception as exc:  # noqa: BLE001
            log(f"No se pudo leer {f2}: {exc}")

    # 3 y 4) tool calling dev + holdout v2 (agente personal real via CLI)
    rc3 = rc4 = None
    dt3 = dt4 = 0.0
    if not args.sin_tools:
        t = time.time()
        rc3, dt3, _ = ejecutar("evaluar_tools_personal.py", ["--prefijo-titulo", "auto-dev"], args.timeout)
        f3 = ultimo_json("eval_tools_personal_*.json", t, excluir=("_v2_",))
        t = time.time()
        rc4, dt4, _ = ejecutar("evaluar_tools_personal_v2.py", ["--prefijo-titulo", "auto-v2"], args.timeout)
        f4 = ultimo_json("eval_tools_personal_v2_*.json", t)
        for f, pref in ((f3, "dev"), (f4, "v2")):
            if not (f and f.exists()):
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                res = d.get("resultados", [])
                ok = sum(1 for x in res if x.get("ok"))
                entrada.update({
                    f"{pref}_ok": ok, f"{pref}_total": len(res),
                    f"{pref}_fallos": [x.get("id") for x in res if not x.get("ok")],
                    f"{pref}_segundos": round(sum(float(x.get("segundos") or 0) for x in res), 1),
                    f"{pref}_archivo": f.name,
                })
            except Exception as exc:  # noqa: BLE001
                log(f"No se pudo leer {f}: {exc}")

    # 5) evaluacion end-to-end del RAG con el agente personal
    rc6 = None
    dt6 = 0.0
    if not args.sin_rag:
        t = time.time()
        rc6, dt6, _ = ejecutar("evaluar_rag_agente.py", ["--prefijo-titulo", "auto-rag"], args.timeout)
        f6 = ultimo_json("eval_rag_agente_*.json", t)
        if f6 and f6.exists():
            try:
                d = json.loads(f6.read_text(encoding="utf-8"))
                res = d.get("resultados", [])
                ok = sum(1 for x in res if x.get("ok"))
                entrada.update({
                    "rag_agente_ok": ok, "rag_agente_total": len(res),
                    "rag_agente_fallos": [x.get("id") for x in res if not x.get("ok")],
                    "rag_agente_segundos": round(sum(float(x.get("segundos") or 0) for x in res), 1),
                    "rag_agente_archivo": f6.name,
                })
            except Exception as exc:  # noqa: BLE001
                log(f"No se pudo leer {f6}: {exc}")

    # 5b) evaluacion RAG de repositorios externos indexados (Flask/Express)
    rc7 = None
    dt7 = 0.0
    if not args.sin_rag:
        t = time.time()
        rc7, dt7, _ = ejecutar("evaluar_rag_repos_externos.py", ["--prefijo-titulo", "auto-ext"], args.timeout)
        f7 = ultimo_json("eval_rag_repos_externos_*.json", t)
        if f7 and f7.exists():
            try:
                d = json.loads(f7.read_text(encoding="utf-8"))
                res = d.get("resultados", [])
                ok = sum(1 for x in res if x.get("ok"))
                entrada.update({
                    "rag_ext_ok": ok, "rag_ext_total": len(res),
                    "rag_ext_fallos": [x.get("id") for x in res if not x.get("ok")],
                    "rag_ext_segundos": round(sum(float(x.get("segundos") or 0) for x in res), 1),
                    "rag_ext_archivo": f7.name,
                })
            except Exception as exc:  # noqa: BLE001
                log(f"No se pudo leer {f7}: {exc}")

    # 6) calibracion RAG con documentos reales (preguntas + ruido)
    rc5 = None
    dt5 = 0.0
    f5 = None
    if not args.sin_rag:
        t = time.time()
        rc5, dt5, _ = ejecutar("calibrar_rag_reales.py", ["--json"], args.timeout)
        f5 = ultimo_json("calibracion_rag_reales_*.json", t)
        if f5 and f5.exists():
            try:
                d = json.loads(f5.read_text(encoding="utf-8"))
                rs = d.get("resumen", {})
                entrada.update({
                    "rag_top1_umbral": rs.get("top1_fuente_respuesta_umbral"),
                    "rag_top1": rs.get("top1_fuente_respuesta"),
                    "rag_top1_fuente": rs.get("top1_fuente"),
                    "rag_top1_respuesta": rs.get("top1_respuesta"),
                    "rag_top3": rs.get("top3_fuente_respuesta"),
                    "rag_reales": rs.get("reales"),
                    "rag_ruido_max": rs.get("ruido_max"),
                    "rag_ruido_pasan": rs.get("ruido_pasan"),
                    "rag_ruido_total": rs.get("ruido_total"),
                    "rag_umbral": rs.get("umbral"),
                    "rag_segundos": round(dt5, 1),
                    "rag_archivo": f5.name,
                })
            except Exception as exc:  # noqa: BLE001
                log(f"No se pudo leer {f5}: {exc}")

    alertas: list[str] = []
    if "agente_ok" in entrada:
        if "agente_ok" in prev:
            entrada["delta_agente"] = entrada["agente_ok"] - prev["agente_ok"]
        log(f"28 pruebas: {entrada['agente_ok']}/{entrada['agente_total']} (estilo {entrada.get('agente_estilo')}, codigo {entrada.get('agente_codigo')}; {entrada.get('agente_segundos')}s) fallos={entrada.get('agente_fallos')}")
    else:
        log(f"evaluar_agente fallo (rc={rc1}, {dt1:.1f}s)")
    if "ciego_ok" in entrada:
        if "ciego_ok" in prev:
            entrada["delta_ciego"] = entrada["ciego_ok"] - prev["ciego_ok"]
        log(f"40 ciegas: {entrada['ciego_ok']}/{entrada['ciego_total']} (estilo {entrada.get('ciego_estilo')}, codigo {entrada.get('ciego_codigo')}, multi {entrada.get('ciego_multiturno')}; {entrada.get('ciego_segundos')}s) fallos={entrada.get('ciego_fallos')}")
    else:
        log(f"evaluar_ciego fallo (rc={rc2}, {dt2:.1f}s)")
    if not args.sin_tools:
        for pref, nombre, rc, dt in (("dev", "tool calling dev", rc3, dt3), ("v2", "tool calling holdout v2", rc4, dt4)):
            if f"{pref}_ok" in entrada:
                if f"{pref}_ok" in prev:
                    entrada[f"delta_{pref}"] = entrada[f"{pref}_ok"] - prev[f"{pref}_ok"]
                log(f"{nombre}: {entrada[f'{pref}_ok']}/{entrada[f'{pref}_total']} ({entrada.get(f'{pref}_segundos')}s) fallos={entrada.get(f'{pref}_fallos')}")
            else:
                log(f"{nombre}: sin resultado (rc={rc}, {dt:.1f}s)")
    if not args.sin_rag:
        if "rag_agente_ok" in entrada:
            if "rag_agente_ok" in prev:
                entrada["delta_rag_agente"] = entrada["rag_agente_ok"] - prev["rag_agente_ok"]
            log(f"RAG agente: {entrada['rag_agente_ok']}/{entrada['rag_agente_total']} ({entrada.get('rag_agente_segundos')}s) fallos={entrada.get('rag_agente_fallos')}")
        else:
            log(f"RAG agente: sin resultado (rc={rc6}, {dt6:.1f}s)")
        if "rag_ext_ok" in entrada:
            if "rag_ext_ok" in prev:
                entrada["delta_rag_ext"] = entrada["rag_ext_ok"] - prev["rag_ext_ok"]
            log(f"RAG repos externos: {entrada['rag_ext_ok']}/{entrada['rag_ext_total']} ({entrada.get('rag_ext_segundos')}s) fallos={entrada.get('rag_ext_fallos')}")
        else:
            log(f"RAG repos externos: sin resultado (rc={rc7}, {dt7:.1f}s)")
        if "rag_top1_umbral" in entrada:
            if "rag_top1_umbral" in prev:
                entrada["delta_rag_top1"] = entrada["rag_top1_umbral"] - prev["rag_top1_umbral"]
            log(f"RAG real: top1 fuente+respuesta con umbral {entrada.get('rag_top1_umbral')}/{entrada.get('rag_reales')} "
                f"(sin umbral {entrada.get('rag_top1')}/{entrada.get('rag_reales')}, top3 {entrada.get('rag_top3')}/{entrada.get('rag_reales')}) | "
                f"ruido pasa {entrada.get('rag_ruido_pasan')}/{entrada.get('rag_ruido_total')} (max {entrada.get('rag_ruido_max')}) | "
                f"umbral {entrada.get('rag_umbral')} | {entrada.get('rag_segundos')}s")
        else:
            log(f"calibracion RAG: sin resultado (rc={rc5}, {dt5:.1f}s)")

    for clave, etiqueta in (("agente_ok", "28 pruebas"), ("ciego_ok", "ciego"), ("dev_ok", "tool calling dev"), ("v2_ok", "holdout v2")):
        delta = entrada.get(f"delta_{clave.split('_')[0]}")
        if isinstance(delta, int) and delta < 0:
            msg = f"{etiqueta} bajo {prev.get(clave)} -> {entrada.get(clave)} (delta {delta})"
            alertas.append(msg)
            log(f"[ALERTA] {msg}")
    if isinstance(entrada.get("delta_rag_top1"), int) and entrada["delta_rag_top1"] < 0:
        msg = f"RAG top1 (con umbral) bajo {prev.get('rag_top1_umbral')} -> {entrada.get('rag_top1_umbral')} (delta {entrada['delta_rag_top1']})"
        alertas.append(msg)
        log(f"[ALERTA] {msg}")
    if isinstance(entrada.get("delta_rag_agente"), int) and entrada["delta_rag_agente"] < 0:
        msg = f"RAG agente bajo {prev.get('rag_agente_ok')} -> {entrada.get('rag_agente_ok')} (delta {entrada['delta_rag_agente']})"
        alertas.append(msg)
        log(f"[ALERTA] {msg}")
    if isinstance(entrada.get("delta_rag_ext"), int) and entrada["delta_rag_ext"] < 0:
        msg = f"RAG repos externos bajo {prev.get('rag_ext_ok')} -> {entrada.get('rag_ext_ok')} (delta {entrada['delta_rag_ext']})"
        alertas.append(msg)
        log(f"[ALERTA] {msg}")
    if entrada.get("rag_ruido_pasan"):
        msg = f"RAG: {entrada['rag_ruido_pasan']} pregunta(s) de ruido pasan el umbral {entrada.get('rag_umbral')} (max {entrada.get('rag_ruido_max')})"
        alertas.append(msg)
        log(f"[ALERTA] {msg}")
    if alertas:
        entrada["alertas"] = alertas
        with ALERTAS.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] " + " | ".join(alertas) + "\n")

    entrada["segundos_totales"] = round(time.time() - t0, 1)
    requeridos = ["agente_ok", "ciego_ok"] + ([] if args.sin_tools else ["dev_ok", "v2_ok"]) + ([] if args.sin_rag else ["rag_agente_ok", "rag_ext_ok", "rag_top1_umbral"])
    completo = all(k in entrada for k in requeridos)
    if "agente_ok" in entrada or "ciego_ok" in entrada or "dev_ok" in entrada or "rag_top1_umbral" in entrada:
        with HIST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entrada, ensure_ascii=False) + "\n")
        log(f"Guardado en {HIST.name} | duracion {entrada['segundos_totales']}s | completo={completo}")
    return 0 if completo else 1


if __name__ == "__main__":
    raise SystemExit(main())
