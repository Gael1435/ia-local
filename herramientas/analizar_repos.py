#!/usr/bin/env python3
"""Analiza todos los repositorios (clones de GitHub + copias locales) y genera el catalogo.

Salida:
  C:\\Users\\gaele\\IA-Local\\proyectos\\catalogo.json
  C:\\Users\\gaele\\IA-Local\\proyectos\\CATALOGO.md
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLONES = Path(r"C:\AI\repos\Gael1435")
LOCALES = {
    "alpha-killer": Path(r"C:\dev\alpha-killer"),
    "gestor_tareas_local": Path(r"C:\Users\gaele\OneDrive\Desktop\gestor_tareas_local"),
}
OUT_DIR = Path(r"C:\Users\gaele\IA-Local\proyectos")
SKIP_DIRS = {".git", "node_modules", "vendor", "dist", "build", ".dart_tool", "coverage", "__pycache__",
             ".venv", "venv", "env", "target", "obj", "bin", ".gradle", ".idea", ".next", ".nuxt",
             ".pytest_cache", ".mypy_cache", ".expo", "Pods", ".terraform", "storage"}
CODE_EXT = {".php": "PHP", ".tsx": "TSX", ".ts": "TypeScript", ".js": "JavaScript", ".jsx": "JSX",
            ".py": "Python", ".dart": "Dart", ".java": "Java", ".cs": "C#", ".cpp": "C++", ".cc": "C++",
            ".c": "C", ".h": "C/C++", ".hpp": "C++", ".swift": "Swift", ".kt": "Kotlin", ".go": "Go",
            ".rb": "Ruby", ".rs": "Rust", ".html": "HTML", ".css": "CSS", ".scss": "SCSS",
            ".sql": "SQL", ".sh": "Shell", ".ps1": "PowerShell", ".vue": "Vue", ".svelte": "Svelte",
            ".blade.php": "Blade"}
DOC_EXT = {".md": "Markdown", ".txt": "Texto", ".rst": "reStructuredText"}


def run(cmd: list[str], cwd: Path) -> str:
    try:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        return (r.stdout or "").strip()
    except Exception:
        return ""


def git_info(path: Path) -> dict:
    return {
        "remote": run(["git", "config", "--get", "remote.origin.url"], path),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"], path),
        "ultimo_commit": run(["git", "log", "-1", "--format=%h|%ad|%s", "--date=short"], path),
        "sucio": bool(run(["git", "status", "--porcelain"], path)),
    }


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def analyzar(path: Path) -> dict:
    info: dict = {"ruta": str(path), "nombre": path.name}
    info.update(git_info(path))
    langs = Counter()
    total_files = 0
    total_bytes = 0
    tests = []
    manifests = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            fp = Path(root) / fn
            rel = fp.relative_to(path).as_posix()
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            total_files += 1
            total_bytes += sz
            ext = fp.suffix.lower()
            if fn.endswith(".blade.php"):
                langs["Blade"] += 1
            elif ext in CODE_EXT:
                langs[CODE_EXT[ext]] += 1
            elif ext in DOC_EXT:
                langs[DOC_EXT[ext]] += 1
            low = rel.lower()
            if re.search(r"(^|/)(tests?|__tests__|spec)/|(^|/)(test_|.*_test\.|.*\.test\.|.*\.spec\.|conftest\.py|phpunit\.xml)", low):
                if ext in CODE_EXT:
                    tests.append(rel)
    info["archivos"] = total_files
    info["tamano_mb"] = round(total_bytes / 1e6, 2)
    info["lenguajes"] = dict(langs.most_common(8))
    info["tests"] = sorted(tests)[:20]
    info["n_tests"] = len(tests)

    # manifiestos y detalles
    det = {}
    pkg = read_json(path / "package.json")
    if pkg:
        det["package.json"] = {
            "name": pkg.get("name"), "scripts": pkg.get("scripts", {}),
            "deps": len(pkg.get("dependencies", {}) or {}), "devDeps": len(pkg.get("devDependencies", {}) or {}),
            "claves": sorted(set(list((pkg.get("dependencies") or {}).keys()) + list((pkg.get("devDependencies") or {}).keys())))[:25],
        }
        manifests.append("package.json")
    comp = read_json(path / "composer.json")
    if comp:
        det["composer.json"] = {
            "name": comp.get("name"), "require": list((comp.get("require") or {}).keys())[:15],
            "require-dev": list((comp.get("require-dev") or {}).keys())[:12],
            "scripts": comp.get("scripts", {}),
        }
        manifests.append("composer.json")
    # subproyectos backend/frontend (alpha-killer)
    for sub in ("backend", "frontend"):
        sp = path / sub
        if sp.is_dir():
            c2 = read_json(sp / "composer.json")
            if c2:
                det[f"{sub}/composer.json"] = {"name": c2.get("name"), "require": list((c2.get("require") or {}).keys())[:15],
                                               "require-dev": list((c2.get("require-dev") or {}).keys())[:12], "scripts": c2.get("scripts", {})}
                manifests.append(f"{sub}/composer.json")
            p2 = read_json(sp / "package.json")
            if p2:
                det[f"{sub}/package.json"] = {"name": p2.get("name"), "scripts": p2.get("scripts", {}),
                                              "deps": len(p2.get("dependencies", {}) or {}), "devDeps": len(p2.get("devDependencies", {}) or {}),
                                              "claves": sorted(set(list((p2.get("dependencies") or {}).keys()) + list((p2.get("devDependencies") or {}).keys())))[:25]}
                manifests.append(f"{sub}/package.json")
    ps = path / "pubspec.yaml"
    if ps.is_file():
        txt = ps.read_text(encoding="utf-8", errors="replace")
        dep = re.findall(r"(?m)^\s{2}([a-zA-Z0-9_]+):", txt.split("dependencies:")[1].split("dev_dependencies:")[0]) if "dependencies:" in txt else []
        det["pubspec.yaml"] = {"name": (re.search(r"(?m)^name:\s*(\S+)", txt) or [None, None])[1] if re.search(r"(?m)^name:\s*(\S+)", txt) else None,
                               "deps": [d for d in dep if not d.startswith("sdk")][:20], "lineas": len(txt.splitlines())}
        manifests.append("pubspec.yaml")
    req = path / "requirements.txt"
    if req.is_file():
        det["requirements.txt"] = [l.strip() for l in req.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip() and not l.startswith("#")][:25]
        manifests.append("requirements.txt")
    for pat in ("pyproject.toml", "setup.py", "Pipfile", "pom.xml", "build.gradle", "Cargo.toml", "go.mod"):
        if (path / pat).is_file():
            manifests.append(pat)
    sln = list(path.glob("*.sln")) + list(path.glob("*.csproj")) + list(path.glob("*/*.csproj"))
    if sln:
        det["dotnet"] = [s.name for s in sln[:5]]
        manifests.append("dotnet:" + ",".join(s.name for s in sln[:3]))
    info["manifiestos"] = sorted(set(manifests))
    info["detalles"] = det

    # README
    for name in ("README.md", "README.txt", "readme.md", "Readme.md", "LEEME.md", "README"):
        rd = path / name
        if rd.is_file():
            lines = [l.rstrip() for l in rd.read_text(encoding="utf-8", errors="replace").splitlines()]
            info["readme_archivo"] = name
            info["readme_lineas"] = len(lines)
            info["readme_inicio"] = "\n".join([l for l in lines[:40] if l.strip()][:10])[:900]
            break
    return info


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    repos: dict[str, dict] = {}
    if CLONES.is_dir():
        for d in sorted(CLONES.iterdir()):
            if d.is_dir():
                repos[d.name] = analyzar(LOCALES.get(d.name, d))
    for name, lp in LOCALES.items():
        if lp.is_dir():
            r = analyzar(lp)
            r["copia_local"] = True
            r["clon_github"] = str(CLONES / name) if (CLONES / name).is_dir() else None
            repos[name] = r
    # ordenar por fecha de ultimo commit (desc)
    def clave(item):
        s = item[1].get("ultimo_commit", "")
        return s.split("|")[1] if "|" in s else "0000-00-00"
    orden = sorted(repos.items(), key=clave, reverse=True)
    salida = {"generado": datetime.now().isoformat(timespec="seconds"), "total": len(repos), "repos": dict(orden)}
    (OUT_DIR / "catalogo.json").write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    md = ["# Catalogo de repositorios de Gael1435",
          "",
          f"Generado: {salida['generado']} · {len(repos)} repositorios (clones en `C:\\AI\\repos\\Gael1435`; copias locales de trabajo en `C:\\dev\\alpha-killer` y `...\\Desktop\\gestor_tareas_local`).",
          "",
          "| Repo | Rama | Ultimo commit | Tam. | Archivos | Lenguajes | Tests | Ruta local |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in orden:
        lc = r.get("ultimo_commit", "").split("|")
        fecha = lc[1] if len(lc) > 1 else ""
        asunto = (lc[2][:60] + "…") if len(lc) > 2 and len(lc[2]) > 60 else (lc[2] if len(lc) > 2 else "")
        langs = ", ".join(f"{k} {v}" for k, v in list(r.get("lenguajes", {}).items())[:4])
        md.append(f"| `{name}` | {r.get('branch','')} | {fecha} {asunto} | {r.get('tamano_mb',0)} MB | {r.get('archivos',0)} | {langs} | {r.get('n_tests',0)} | `{r.get('ruta')}` |")
    md.append("")
    for name, r in orden:
        md.append(f"## {name}")
        md.append(f"- **Ruta local:** `{r.get('ruta')}`" + (f" · clon GitHub: `{r.get('clon_github')}`" if r.get("clon_github") else ""))
        md.append(f"- **Remoto:** {r.get('remote') or '(sin remoto)'} · **Rama:** {r.get('branch')}")
        md.append(f"- **Ultimo commit:** {r.get('ultimo_commit')} · {'con cambios sin commitear' if r.get('sucio') else 'limpio'}")
        md.append(f"- **Tamano (sin deps):** {r.get('tamano_mb')} MB · {r.get('archivos')} archivos · Lenguajes: {r.get('lenguajes')}")
        md.append(f"- **Manifiestos:** {', '.join(r.get('manifiestos', [])) or 'ninguno detectado'} · Tests detectados: {r.get('n_tests', 0)}" + (f" ({', '.join(r.get('tests', [])[:6])})" if r.get('tests') else ""))
        if r.get("detalles"):
            md.append(f"- **Detalles:** `{json.dumps(r['detalles'], ensure_ascii=False)[:700]}`")
        if r.get("readme_inicio"):
            md.append("- **README (inicio):**")
            md.append("")
            md.append("```")
            md.append(r["readme_inicio"])
            md.append("```")
        md.append("")
    (OUT_DIR / "CATALOGO.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Repos analizados: {len(repos)} -> {OUT_DIR / 'CATALOGO.md'}")
    for name, r in orden:
        print(f"  {name:<36} {r.get('tamano_mb'):>7} MB  {r.get('archivos'):>5} arch  tests={r.get('n_tests'):<3} {list(r.get('lenguajes', {}).items())[:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
