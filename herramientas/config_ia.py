"""Rutas configurables de IA Local (validas para cualquier usuario/equipo).

Variables de entorno opcionales:
  IA_LOCAL_HOME   raiz de datos (por defecto ~/IA-Local)
  IA_LOCAL_QLORA  carpeta de entrenamiento/datos QLoRA (por defecto ~/IA-Local/qlora)
  IA_LOCAL_REPOS  clones de repositorios a indexar (por defecto ~/IA-Local-repos)
  IA_LOCAL_REPOS_EXTERNOS  repositorios externos de solo consulta (por defecto ~/IA-Local-repos-externos)
  IA_LOCAL_LOGS   carpeta de logs (por defecto ~/IA-Local/logs)
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(nombre: str, defecto: Path) -> Path:
    valor = os.environ.get(nombre, "").strip()
    return Path(valor).expanduser() if valor else defecto


HOME = _env_path("IA_LOCAL_HOME", Path.home() / "IA-Local")
QLORA = _env_path("IA_LOCAL_QLORA", HOME / "qlora")
REPOS = _env_path("IA_LOCAL_REPOS", Path.home() / "IA-Local-repos")
CLONES = _env_path("IA_LOCAL_REPOS", Path.home() / "IA-Local-repos")
EXTERNOS = _env_path("IA_LOCAL_REPOS_EXTERNOS", Path.home() / "IA-Local-repos-externos")
LOGS = _env_path("IA_LOCAL_LOGS", HOME / "logs")
