#!/usr/bin/env python3
"""Mapa de simbolos (clases, interfaces, funciones, metodos) de los repositorios.

Guarda los simbolos en la tabla `simbolos` de memoria/codigo.sqlite para que la IA local
pueda ubicar rapidamente que existe en cada repo y donde.

Uso:
    python simbolos.py indexar
    python simbolos.py mapa <repo> [--limite 80]
    python simbolos.py buscar <texto> [--repo X] [--limite 25]
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codigo as cod  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXTS = {".php", ".ts", ".tsx", ".js", ".jsx", ".py", ".dart", ".java", ".cs", ".cpp", ".cc", ".c", ".h", ".hpp", ".kt", ".swift"}
CONTROL = {"if", "for", "foreach", "while", "switch", "catch", "return", "new", "function", "else", "do", "try",
           "with", "match", "case", "sizeof", "typeof", "await", "yield", "throw", "import", "export", "super", "this"}
MAX_BYTES = 220_000

RX = {
    "php": [
        ("class", re.compile(r"^\s*(?:(?:abstract|final|readonly)\s+)*(class|interface|trait|enum)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:(?:public|protected|private|static|final|abstract)\s+)*function\s+&?\s*([A-Za-z_]\w*)\s*\(")),
    ],
    "ts": [
        ("type", re.compile(r"^\s*(?:export\s+)?(?:declare\s+)?(?:abstract\s+)?(class|interface|enum|type)\s+([A-Za-z_$][\w$]*)")),
        ("method", re.compile(r"^\s*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+)\s*=\s*function(?:\s+[A-Za-z_$][\w$]*)?\s*\(")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?function\b")),
        ("method", re.compile(r"^\s{2,}(?:(?:public|private|protected|static|async|readonly|override)\s+)*(?:(?:get|set)\s+)?([A-Za-z_$][\w$]*)\s*\([^;{}]*\)\s*(?::\s*[^={;]+)?\{")),
    ],
    "py": [
        ("function", re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")),
        ("class", re.compile(r"^\s*class\s+([A-Za-z_]\w*)")),
    ],
    "dart": [
        ("type", re.compile(r"^\s*(?:(?:abstract|base|final|sealed|interface|mixin)\s+)*(class|enum|mixin|extension)\s+([A-Za-z_]\w*)")),
        ("method", re.compile(r"^\s{2}(?:static\s+)?(?:Future<[^>]+>|void|bool|int|double|String|Widget|[\w<>?]+)\s+([a-z_]\w*)\s*\([^;]*\)\s*(?:async\s*)?\{")),
        ("function", re.compile(r"^(?:Future<[^>]+>|void|bool|int|double|String|Widget|[\w<>?]+)\s+([a-z_]\w*)\s*\([^;]*\)\s*(?:async\s*)?\{")),
    ],
    "jvm": [
        ("type", re.compile(r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|sealed|partial)\s+)*(class|interface|enum|record|struct)\s+([A-Za-z_]\w*)")),
        ("method", re.compile(r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|synchronized|override|virtual|async|extern|sealed)\s+)+[\w<>\[\],.?]+\s+([A-Za-z_]\w*)\s*\(")),
    ],
}


def _lang(ext: str) -> str | None:
    if ext == ".php":
        return "php"
    if ext in (".ts", ".tsx", ".js", ".jsx"):
        return "ts"
    if ext == ".py":
        return "py"
    if ext == ".dart":
        return "dart"
    if ext in (".java", ".cs", ".kt", ".swift"):
        return "jvm"
    return None


def extraer(texto: str, lang: str, ruta: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    vistos: set[tuple[str, int]] = set()
    for i, linea in enumerate(texto.splitlines(), 1):
        if len(linea) > 400:
            continue
        for por_defecto, rx in RX[lang]:
            m = rx.search(linea)
            if not m:
                continue
            if m.lastindex == 2:
                tipo, nombre = m.group(1).lower(), m.group(2)
            else:
                tipo, nombre = por_defecto, m.group(1)
            if tipo == "method" and nombre in CONTROL:
                m = None
                break
            if nombre in CONTROL or nombre.startswith("__"):
                break
            if nombre in ("constructor", "render", "build") and ruta.endswith("main.dart") and tipo == "method":
                pass
            if (nombre, i) not in vistos:
                vistos.add((nombre, i))
                out.append((i, tipo, nombre[:80]))
            break
        # fin lineas
    return out


def indexar() -> dict:
    con = cod._connect()
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS simbolos (
            repo TEXT NOT NULL, ruta TEXT NOT NULL, linea INTEGER NOT NULL,
            tipo TEXT NOT NULL, nombre TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_simbolos_repo ON simbolos(repo);
        CREATE INDEX IF NOT EXISTS idx_simbolos_nombre ON simbolos(nombre);
        """
    )
    con.execute("DELETE FROM simbolos")
    t0 = time.time()
    total = 0
    por_repo: dict[str, int] = {}
    for repo, base in cod.fuentes().items():
        for root, dirs, files in cod.os.walk(base):
            dirs[:] = [d for d in dirs if d not in cod.SKIP_DIRS and not d.startswith(".")]
            for fn in files:
                p = Path(root) / fn
                if p.suffix.lower() not in EXTS:
                    continue
                low = fn.lower()
                if low.endswith(".min.js") or low.endswith(".d.ts") or low.endswith(".bundle.js"):
                    continue
                try:
                    if p.stat().st_size > MAX_BYTES:
                        continue
                    txt = p.read_bytes().decode("utf-8", errors="replace")
                except OSError:
                    continue
                if "\x00" in txt[:2000]:
                    continue
                lang = _lang(p.suffix.lower())
                if not lang:
                    continue
                rel = p.relative_to(base).as_posix()
                syms = extraer(txt, lang, rel)
                if syms:
                    con.executemany(
                        "INSERT INTO simbolos (repo, ruta, linea, tipo, nombre) VALUES (?, ?, ?, ?, ?)",
                        [(repo, rel, ln, tp, nm) for ln, tp, nm in syms],
                    )
                    total += len(syms)
                    por_repo[repo] = por_repo.get(repo, 0) + len(syms)
        con.commit()
    con.close()
    print(f"Simbolos indexados: {total} en {len(por_repo)} repos ({time.time() - t0:.1f}s)")
    for r, n in sorted(por_repo.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {r:<36} {n}")
    return {"total": total, "repos": por_repo}


def mapa(repo: str, limite: int = 80) -> str:
    con = cod._connect()
    try:
        filas = con.execute(
            "SELECT ruta, linea, tipo, nombre FROM simbolos WHERE lower(repo)=lower(?) OR lower(repo) LIKE lower(?) ORDER BY ruta, linea",
            (repo, f"%{repo}%"),
        ).fetchall()
        if not filas:
            reps = [r[0] for r in con.execute("SELECT DISTINCT repo FROM simbolos ORDER BY repo")]
            return f"Sin simbolos para '{repo}'. Repos con simbolos: {', '.join(reps) or '(ninguno; ejecuta simbolos.py indexar)'}"
    finally:
        con.close()
    from collections import Counter
    tipos = Counter(f[2] for f in filas)
    archivos = sorted(set(f[0] for f in filas))
    lineas = [f"Mapa de simbolos de {repo}: {len(archivos)} archivos, {len(filas)} simbolos ({', '.join(f'{k} {v}' for k, v in tipos.most_common())})"]
    por_archivo: dict[str, list] = {}
    for ruta, ln, tp, nm in filas:
        por_archivo.setdefault(ruta, []).append((ln, tp, nm))
    mostrados = 0
    for ruta in archivos:
        if mostrados >= limite:
            lineas.append(f"... ({len(filas) - mostrados} simbolos mas; usa buscar_simbolos o aumenta el limite)")
            break
        syms = por_archivo[ruta]
        lineas.append(f"{ruta}")
        for idx_s, (ln, tp, nm) in enumerate(syms):
            if mostrados >= limite:
                lineas.append(f"  ... (+{len(syms) - idx_s} en este archivo)")
                break
            lineas.append(f"  L{ln} [{tp}] {nm}")
            mostrados += 1
    return "\n".join(lineas)


def buscar_simbolos(patron: str, repo: str = "", limite: int = 25) -> list[dict]:
    patron = (patron or "").strip()
    if not patron:
        return []
    con = cod._connect()
    try:
        q = "SELECT repo, ruta, linea, tipo, nombre FROM simbolos WHERE (lower(nombre) LIKE lower(?) OR lower(nombre) LIKE lower(?))"
        args: list = [f"%{patron}%", f"%{patron}%"]
        if repo:
            q += " AND (lower(repo)=lower(?) OR lower(repo) LIKE lower(?))"
            args += [repo, f"%{repo}%"]
        q += " ORDER BY CASE WHEN lower(nombre)=lower(?) THEN 0 WHEN lower(nombre) LIKE lower(?) THEN 1 ELSE 2 END, length(nombre), repo, ruta, linea LIMIT ?"
        args += [patron, f"{patron}%", max(1, min(int(limite or 25), 60))]
        filas = con.execute(q, args).fetchall()
    finally:
        con.close()
    return [{"repo": r, "ruta": ru, "linea": ln, "tipo": tp, "nombre": nm} for r, ru, ln, tp, nm in filas]


def formatear_busqueda(res: list[dict]) -> str:
    if not res:
        return "(sin simbolos coincidentes)"
    return "\n".join(f"{r['repo']}/{r['ruta']}:{r['linea']} [{r['tipo']}] {r['nombre']}" for r in res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("indexar")
    p1 = sub.add_parser("mapa")
    p1.add_argument("repo")
    p1.add_argument("--limite", type=int, default=80)
    p2 = sub.add_parser("buscar")
    p2.add_argument("texto")
    p2.add_argument("--repo", default="")
    p2.add_argument("--limite", type=int, default=25)
    args = ap.parse_args(argv)
    if args.cmd == "indexar":
        indexar()
    elif args.cmd == "mapa":
        print(mapa(args.repo, args.limite))
    elif args.cmd == "buscar":
        print(formatear_busqueda(buscar_simbolos(args.texto, args.repo, args.limite)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
