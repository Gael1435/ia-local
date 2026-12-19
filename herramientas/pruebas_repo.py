#!/usr/bin/env python3
"""Ejecuta las pruebas configuradas de un repositorio del usuario (proyectos/pruebas_repos.json).

Uso:
    python pruebas_repo.py listar
    python pruebas_repo.py probar tiendita-pos
    python pruebas_repo.py probar alpha-killer "phpunit"     # filtra por nombre de comando
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
import config_ia as cfg

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = cfg.HOME
CONFIG = BASE / "proyectos" / "pruebas_repos.json"


def cargar() -> dict:
    if not CONFIG.exists():
        return {}
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _resolver_cmd(cmd: list[str]) -> list[str]:
    # usar el mismo Python que ejecuta este script cuando el comando empieza por "python"
    if cmd and cmd[0] in ("python", "python3"):
        return [sys.executable] + cmd[1:]
    return list(cmd)


def _recortar(texto: str, max_chars: int = 1400) -> str:
    texto = "\n".join(l.rstrip() for l in (texto or "").replace("\r\n", "\n").replace("\r", "\n").split("\n") if l.strip())
    if len(texto) <= max_chars:
        return texto
    return "…(recortado)…\n" + texto[-max_chars:]


def probar(repo: str, filtro: str = "") -> dict | None:
    cfg = cargar()
    if not cfg:
        return None
    clave = None
    for k in cfg:
        if k.lower() == (repo or "").strip().lower():
            clave = k
            break
    if clave is None:
        for k in cfg:
            if (repo or "").strip().lower() in k.lower():
                clave = k
                break
    if clave is None:
        return {"repo": repo, "error": f"Repo sin pruebas configuradas. Disponibles: {', '.join(cfg.keys())}",
                "resultados": []}
    entrada = cfg[clave]
    resultados = []
    for c in entrada.get("comandos", []):
        nombre = c.get("nombre", "?")
        if filtro and filtro.lower() not in nombre.lower():
            continue
        cwd = c.get("cwd") or entrada.get("cwd") or str(BASE)
        env = os.environ.copy()
        # claves conocidas utiles
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        for ek, ev in (c.get("env") or {}).items():
            env[ek] = str(ev)
        cmd = _resolver_cmd(c.get("cmd") or [])
        timeout = int(c.get("timeout") or 300)
        t0 = time.time()
        try:
            r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout)
            salida = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
            resultados.append({"nombre": nombre, "ok": r.returncode == 0, "codigo": r.returncode,
                               "segundos": round(time.time() - t0, 1), "salida": _recortar(salida)})
        except subprocess.TimeoutExpired as exc:
            resultados.append({"nombre": nombre, "ok": False, "codigo": -1, "segundos": round(time.time() - t0, 1),
                               "salida": f"TIMEOUT tras {timeout}s: {str(exc)[:200]}"})
        except Exception as exc:  # noqa: BLE001
            resultados.append({"nombre": nombre, "ok": False, "codigo": -1, "segundos": 0.0,
                               "salida": f"Error al ejecutar: {exc}"})
    if filtro and not resultados:
        return {"repo": clave, "error": f"Ningun comando coincide con '{filtro}'.", "resultados": []}
    return {"repo": clave, "resultados": resultados}


def formatear(res: dict | None) -> str:
    if res is None:
        return "No existe proyectos/pruebas_repos.json"
    if res.get("error"):
        return res["error"]
    lineas = [f"Pruebas de {res['repo']}:"]
    for r in res.get("resultados", []):
        marca = "OK" if r["ok"] else "FALLO"
        lineas.append(f"- [{marca}] {r['nombre']} (codigo {r['codigo']}, {r['segundos']}s)")
        if not r["ok"] or True:
            lineas.append("  " + (r["salida"] or "(sin salida)").replace("\n", "\n  ")[-1600:])
    return "\n".join(lineas)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] == "listar":
        cfg = cargar()
        print("Repos con pruebas configuradas:")
        for k, v in cfg.items():
            print(f"- {k}: " + ", ".join(c.get("nombre", "?") for c in v.get("comandos", [])))
        return 0
    if argv[0] == "probar" and len(argv) >= 2:
        res = probar(argv[1], argv[2] if len(argv) > 2 else "")
        print(formatear(res))
        return 0 if res and all(r["ok"] for r in res.get("resultados", [])) else 1
    print("Uso: pruebas_repo.py listar | probar <repo> [filtro]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
