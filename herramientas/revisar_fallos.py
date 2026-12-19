#!/usr/bin/env python3
"""Bandeja de correcciones para la ronda 6.

Lee la ultima ejecucion automatica (eval_auto_historial.jsonl), reune las tareas fallidas
de las 4 suites (agente, ciego, tool calling dev y holdout v2) y permite guardar una
respuesta ideal por caso en C:\\AI\\qlora\\datos\\nuevos.jsonl (formato /corrige).

Uso:
    python revisar_fallos.py            # interactivo: muestra cada fallo y pide respuesta ideal
    python revisar_fallos.py --listar   # solo genera revisiones\\fallos_para_corregir.md
    python revisar_fallos.py --manual   # anadir a mano una pregunta y su respuesta ideal
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(r"C:\Users\gaele\IA-Local")
REV = BASE / "revisiones"
TOOLS = BASE / "herramientas"
HIST = REV / "eval_auto_historial.jsonl"
NUEVOS = Path(r"C:\AI\qlora\datos\nuevos.jsonl")
sys.path.insert(0, str(TOOLS))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def prompts_de(nombre_mod: str, objetivo: str) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        mod = __import__(nombre_mod)
        if objetivo == "agente":
            for _grupo, lista in getattr(mod, "GRUPOS", []):
                for item in lista:
                    out[item[0]] = item[1]
        elif objetivo == "ciego":
            for _g, nombre, prompt, _c in getattr(mod, "SINGLE", []):
                out[nombre] = prompt
            for _g, nombre, turnos, _c in getattr(mod, "MULTI", []):
                out[nombre] = " / ".join(turnos)
    except Exception:  # noqa: BLE001
        pass
    return out


def ultima_entrada() -> dict:
    if not HIST.exists():
        return {}
    lineas = [l for l in HIST.read_text(encoding="utf-8").splitlines() if l.strip()]
    return json.loads(lineas[-1]) if lineas else {}


def reunir_fallos() -> list[dict]:
    ult = ultima_entrada()
    casos: list[dict] = []
    if not ult:
        return casos

    # 1) agente: 28 pruebas
    arch = ult.get("agente_archivo")
    if arch and (REV / arch).exists():
        prompts = prompts_de("evaluar_agente", "agente")
        r = json.loads((REV / arch).read_text(encoding="utf-8"))["resultados"][0]
        for p in r.get("pruebas", []):
            if not p.get("ok"):
                nom = p.get("nombre", "")
                casos.append({"suite": "agente", "id": nom, "prompt": prompts.get(nom, nom),
                              "respuesta": p.get("respuesta", ""), "fallos": []})

    # 2) ciego: 40 pruebas
    arch = ult.get("ciego_archivo")
    if arch and (REV / arch).exists():
        prompts = prompts_de("evaluar_ciego", "ciego")
        r = json.loads((REV / arch).read_text(encoding="utf-8"))["resultados"][0]
        for p in r.get("pruebas", []):
            if not p.get("ok"):
                nom = p.get("nombre", "")
                casos.append({"suite": "ciego", "id": nom, "prompt": prompts.get(nom, nom),
                              "respuesta": p.get("respuesta", ""), "fallos": ["check heuristico"]})

    # 3 y 4) tool calling dev y holdout v2
    for suite, clave in (("dev", "dev_archivo"), ("v2", "v2_archivo")):
        arch = ult.get(clave)
        if not arch or not (REV / arch).exists():
            continue
        datos = json.loads((REV / arch).read_text(encoding="utf-8"))
        for x in datos.get("resultados", []):
            if not x.get("ok"):
                casos.append({"suite": suite, "id": x.get("id", ""), "prompt": x.get("prompt", ""),
                              "respuesta": x.get("final", ""), "fallos": x.get("fallos", [])})
    return casos


def escribir_informe(casos: list[dict]) -> Path:
    REV.mkdir(parents=True, exist_ok=True)
    salida = REV / "fallos_para_corregir.md"
    lineas = [f"# Fallos de la ultima evaluacion automatica ({datetime.now().isoformat(timespec='seconds')})", ""]
    if not casos:
        lineas.append("No hay fallos en la ultima ejecucion.")
    for i, c in enumerate(casos, 1):
        lineas += [f"## {i}. [{c['suite']}] {c['id']}", "", f"**Pregunta:** {c['prompt']}", "",
                   "**Respuesta del modelo:**", "", "```text", c["respuesta"], "```", ""]
        if c.get("fallos"):
            lineas += ["**Fallo detectado:** " + "; ".join(str(x) for x in c["fallos"]), ""]
        lineas += ["**Respuesta ideal:** _(pendiente)_", ""]
    salida.write_text("\n".join(lineas), encoding="utf-8")
    return salida


def contar() -> int:
    try:
        import subprocess
        out = subprocess.run([sys.executable, r"C:\AI\qlora\datos\preparar_ronda6.py"], capture_output=True, text=True, timeout=30)
        for line in out.stdout.splitlines():
            if line.startswith("Correcciones reales:"):
                return int(line.split(":")[1].strip().split()[0])
    except Exception:  # noqa: BLE001
        pass
    return -1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listar", action="store_true", help="solo generar el informe markdown")
    ap.add_argument("--manual", action="store_true", help="guardar una correccion escrita a mano")
    args = ap.parse_args(argv)

    import aprendizaje

    if args.manual:
        try:
            prompt = input("Pregunta / caso: ").strip()
            ideal = input("Respuesta ideal: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelado.")
            return 1
        if not prompt or not ideal:
            print("Cancelado: hacen falta pregunta y respuesta.")
            return 1
        print(aprendizaje.guardar_correccion(prompt, ideal, "correccion_manual"))
        print("Total de correcciones ahora:", contar())
        return 0

    casos = reunir_fallos()
    informe = escribir_informe(casos)
    print(f"Fallos en la ultima evaluacion: {len(casos)}")
    for i, c in enumerate(casos, 1):
        print(f"  {i}. [{c['suite']}] {c['id']}: {c['respuesta'][:90]!r}")
    print(f"Informe: {informe}")
    if args.listar:
        return 0
    if not casos:
        print("No hay fallos que corregir ahora mismo. Puedes usar --manual o /corrige en el chat.")
        return 0

    guardadas = 0
    for i, c in enumerate(casos, 1):
        print("\n" + "=" * 80)
        print(f"[{i}/{len(casos)}] [{c['suite']}] {c['id']}")
        print("Pregunta:", c["prompt"])
        print("Modelo dijo:", c["respuesta"][:500])
        if c.get("fallos"):
            print("Fallo:", "; ".join(str(x) for x in c["fallos"]))
        try:
            ideal = input("\nRespuesta ideal (Enter para saltar): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not ideal:
            continue
        msg = aprendizaje.guardar_correccion(c["prompt"], ideal, f"correccion_{c['suite']}")
        print(msg)
        if "guard" in msg.lower() and "no se guard" not in msg.lower():
            guardadas += 1
    print(f"\nGuardadas en esta sesion: {guardadas} | Total de correcciones: {contar()} / 50")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
