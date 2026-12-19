#!/usr/bin/env python3
"""Aprendizaje continuo de bajo riesgo para IA Local.

- Lecciones: reglas breves y verificadas del usuario -> memoria/lecciones.md
  (se cargan como instrucciones en cada sesion de IA-Local y se aplican al instante).
- Correcciones: pares pregunta -> respuesta ideal -> C:\\AI\\qlora\\datos\\nuevos.jsonl
  (se usan para el reentrenamiento incremental del modelo personal QLoRA).
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"C:\Users\gaele\IA-Local")
MEM_DIR = BASE / "memoria"
LECCIONES = MEM_DIR / "lecciones.md"
NUEVOS = Path(r"C:\AI\qlora\datos\nuevos.jsonl")
MAX_REGLA = 600
MAX_RESPUESTA = 4000
HEADER = (
    "# Lecciones aprendidas\n\n"
    "Reglas breves y verificadas aportadas por el usuario (correcciones, preferencias, errores a no repetir). "
    "Se cargan como instrucciones en cada conversacion. Si una regla nueva contradice a otra, prevalece la mas reciente.\n\n"
)
SECRETO_RE = re.compile(r"(password|contrasena|contraseña|token|api[_-]?key|secret)\s*[:=]\s*\S{6,}", re.IGNORECASE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def _ensure_lecciones() -> None:
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    if not LECCIONES.exists():
        LECCIONES.write_text(HEADER, encoding="utf-8")


def leer_lecciones() -> str:
    if not LECCIONES.exists():
        return ""
    return LECCIONES.read_text(encoding="utf-8", errors="replace").strip()


def guardar_leccion(regla: str, categoria: str = "general") -> str:
    """Guarda una regla breve en lecciones.md (deduplicada)."""
    regla = " ".join((regla or "").split()).strip()
    categoria = " ".join((categoria or "general").split()).strip().lower() or "general"
    if len(regla) < 8:
        return "No se guardo: la regla es demasiado corta o vacia. Escribe una regla concreta y accionable."
    if len(regla) > MAX_REGLA:
        return f"No se guardo: la regla supera {MAX_REGLA} caracteres. Resume lo esencial en una o dos frases."
    if SECRETO_RE.search(regla):
        return "No se guardo: parece contener una contrasena, token o clave. No guardes secretos en las lecciones."
    _ensure_lecciones()
    actual = LECCIONES.read_text(encoding="utf-8", errors="replace")
    if _norm(regla) in _norm(actual):
        return "Esa leccion ya estaba guardada; no se duplico."
    sello = datetime.now().strftime("%Y-%m-%d %H:%M")
    linea = f"- [{sello}] ({categoria}) {regla}"
    LECCIONES.write_text(actual.rstrip() + "\n" + linea + "\n", encoding="utf-8")
    return f"Leccion guardada ({sello}, {categoria}): {regla}"


def guardar_correccion(prompt: str, respuesta_ideal: str, categoria: str = "correccion") -> str:
    """Apunta un par pregunta->respuesta ideal en nuevos.jsonl para el proximo reentrenamiento."""
    prompt = (prompt or "").strip()
    respuesta = (respuesta_ideal or "").strip()
    categoria = (categoria or "correccion").strip().lower() or "correccion"
    if len(prompt) < 4 or len(respuesta) < 4:
        return "No se guardo: faltan la pregunta (prompt) o la respuesta ideal."
    if len(respuesta) > MAX_RESPUESTA:
        return f"No se guardo: la respuesta ideal supera {MAX_RESPUESTA} caracteres."
    if SECRETO_RE.search(prompt + "\n" + respuesta):
        return "No se guardo: parece contener un secreto (contrasena/token/clave). No guardes secretos."
    NUEVOS.parent.mkdir(parents=True, exist_ok=True)
    existentes = set()
    n_lineas = 0
    if NUEVOS.exists():
        for line in NUEVOS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_lineas += 1
            try:
                o = json.loads(line)
                p = o["messages"][0]["content"] if "messages" in o else o.get("prompt", "")
                existentes.add(_norm(p))
            except Exception:
                continue
    if _norm(prompt) in existentes:
        return "Ya existia una correccion para esa misma pregunta; no se duplico (edita nuevos.jsonl si quieres reemplazarla)."
    registro = {"prompt": prompt, "respuesta": respuesta, "categoria": categoria}
    with NUEVOS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    total = n_lineas + 1
    aviso = " Listo para el proximo reentrenamiento incremental cuando quieras." if total >= 50 else f" (Cuando haya ~50-100 correcciones conviene lanzar el reentrenamiento incremental.)"
    return f"Correccion guardada para el reentrenamiento ({total} en nuevos.jsonl, categoria {categoria}).{aviso}"


def listar() -> str:
    texto = leer_lecciones() or "(sin lecciones todavia)"
    return texto
