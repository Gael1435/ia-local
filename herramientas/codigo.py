#!/usr/bin/env python3
"""Indice de codigo de los repositorios del usuario (RAG especifico de codigo).

- Indexa los clones de GitHub (C:\\AI\\repos\\Gael1435\\*) y las copias locales de trabajo.
- Fragmenta por lineas (codigo ~70 lineas, docs ~100) con solapamiento.
- Embeddings con qwen3-embedding:0.6b (GPU en indexado masivo; CPU en consultas para no
  desalojar al modelo principal de la VRAM).
- Base: C:\\Users\\gaele\\IA-Local\\memoria\\codigo.sqlite

Uso:
    python codigo.py previsualizar
    python codigo.py indexar [--forzar] [--gpu] [--limite N]
    python codigo.py buscar "consulta" [-k 6] [--repo nombre]
    python codigo.py estado
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(r"C:\Users\gaele\IA-Local")
MEM_DIR = BASE / "memoria"
DB_PATH = MEM_DIR / "codigo.sqlite"
CLONES = Path(r"C:\AI\repos\Gael1435")
EXTERNOS = Path(r"C:\AI\repos\externos")
LOCALES = {
    "alpha-killer": Path(r"C:\dev\alpha-killer"),
    "gestor_tareas_local": Path(r"C:\Users\gaele\OneDrive\Desktop\gestor_tareas_local"),
}
OLLAMA = "http://127.0.0.1:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "dist", "build", ".dart_tool", "coverage", "__pycache__",
    ".venv", "venv", "env", "target", "obj", "bin", ".gradle", ".idea", ".next", ".nuxt",
    ".pytest_cache", ".mypy_cache", ".expo", "Pods", ".terraform", "storage",
    "Debug", "Release", "x64", "packages", ".vs",
}
CODE_EXT = {
    ".php", ".tsx", ".ts", ".js", ".jsx", ".py", ".dart", ".java", ".cs", ".cpp", ".cc", ".c",
    ".h", ".hpp", ".go", ".rb", ".rs", ".sql", ".sh", ".ps1", ".html", ".css", ".scss",
    ".vue", ".svelte", ".kt", ".swift",
}
DOC_EXT = {".md", ".markdown", ".rst", ".txt"}
CONF_EXT = {".yml", ".yaml", ".toml", ".ini", ".json"}
CONF_NAMES = {"composer.json", "package.json", "pubspec.yaml", "pyproject.toml", "requirements.txt", "docker-compose.yml", "docker-compose.prod.yml", "docker-compose.mysql.yml"}
SKIP_NAMES = {"package-lock.json", "composer.lock", "yarn.lock", "pnpm-lock.yaml", "pubspec.lock", "poetry.lock", "Cargo.lock", ".gitignore", ".gitattributes", ".metadata", "tsconfig.tsbuildinfo"}
MAX_CODE_BYTES = 180_000
MAX_DOC_BYTES = 350_000
MAX_CONF_BYTES = 60_000
CODE_LINES = 70
CODE_OVERLAP = 12
DOC_LINES = 100
DOC_OVERLAP = 12
MAX_CHUNK_CHARS = 3600


def _connect() -> sqlite3.Connection:
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS archivos (
            repo TEXT NOT NULL, ruta TEXT NOT NULL, mtime REAL, tamano INTEGER, chunks INTEGER,
            indexado TEXT, PRIMARY KEY (repo, ruta)
        );
        CREATE TABLE IF NOT EXISTS fragmentos (
            id INTEGER PRIMARY KEY AUTOINCREMENT, repo TEXT NOT NULL, ruta TEXT NOT NULL,
            inicio INTEGER, fin INTEGER, texto TEXT NOT NULL, vector BLOB NOT NULL, dim INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_frag_repo ON fragmentos(repo);
        CREATE INDEX IF NOT EXISTS idx_frag_repo_ruta ON fragmentos(repo, ruta);
        CREATE VIRTUAL TABLE IF NOT EXISTS fragmentos_fts USING fts5(
            texto, repo UNINDEXED, ruta UNINDEXED, inicio UNINDEXED, fin UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER IF NOT EXISTS frag_ai AFTER INSERT ON fragmentos BEGIN
            INSERT INTO fragmentos_fts(rowid, texto, repo, ruta, inicio, fin)
            VALUES (new.id, new.texto, new.repo, new.ruta, new.inicio, new.fin);
        END;
        CREATE TRIGGER IF NOT EXISTS frag_ad AFTER DELETE ON fragmentos BEGIN
            INSERT INTO fragmentos_fts(fragmentos_fts, rowid, texto, repo, ruta, inicio, fin)
            VALUES ('delete', old.id, old.texto, old.repo, old.ruta, old.inicio, old.fin);
        END;
        """
    )
    # sincronizar el indice lexical si quedo desfasado (p. ej. al crear la tabla FTS despues)
    n_frag = con.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0]
    n_fts = con.execute("SELECT COUNT(*) FROM fragmentos_fts").fetchone()[0]
    if n_frag != n_fts:
        con.execute("DELETE FROM fragmentos_fts")
        con.execute(
            "INSERT INTO fragmentos_fts(rowid, texto, repo, ruta, inicio, fin) "
            "SELECT id, texto, repo, ruta, inicio, fin FROM fragmentos"
        )
        con.commit()
    return con


def _check_ollama() -> None:
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        r.raise_for_status()
        modelos = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Ollama no responde en 127.0.0.1:11434") from exc
    if EMBED_MODEL not in modelos and f"{EMBED_MODEL}:latest" not in modelos:
        raise RuntimeError(f"Falta el modelo de embeddings {EMBED_MODEL}")


def embed_texts(texts: list[str], usar_gpu: bool = False, batch: int = 16) -> np.ndarray:
    """Vectores normalizados float32. GPU (rapido, indexado masivo) o CPU (consultas)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    outs: list[list[float]] = []
    opts = {"num_ctx": 2048, "num_gpu": 99 if usar_gpu else 0}
    if not usar_gpu:
        batch = min(batch, 16)
    for i in range(0, len(texts), batch):
        lote = texts[i:i + batch]
        r = requests.post(
            f"{OLLAMA}/api/embed",
            json={"model": EMBED_MODEL, "input": lote, "keep_alive": "10m", "options": opts},
            timeout=900,
        )
        if r.status_code != 200:
            raise RuntimeError(f"embed error {r.status_code}: {r.text[:300]}")
        d = r.json()
        emb = d.get("embeddings")
        if emb is None and "embedding" in d:
            emb = [d["embedding"]]
        if not emb or len(emb) != len(lote):
            raise RuntimeError("respuesta inesperada de /api/embed")
        outs.extend(emb)
    arr = np.asarray(outs, dtype=np.float32)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return arr / n


# --------------------------------------------------------------------------- #
# Fuentes y fragmentacion
# --------------------------------------------------------------------------- #
def fuentes() -> dict[str, Path]:
    out: dict[str, Path] = {}
    if CLONES.is_dir():
        for d in sorted(CLONES.iterdir()):
            if d.is_dir():
                out[d.name] = LOCALES.get(d.name, d)
    for name, p in LOCALES.items():
        if p.is_dir():
            out[name] = p
    # repositorios externos publicos con licencia permisiva (consulta RAG, no son del usuario)
    if EXTERNOS.is_dir():
        for d in sorted(EXTERNOS.iterdir()):
            if d.is_dir():
                out[f"externo-{d.name}"] = d
    return out


def _iter_archivos(repo_dir: Path):
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            p = Path(root) / fn
            low = fn.lower()
            if low in SKIP_NAMES or low.startswith("package-lock"):
                continue
            if any(x in low for x in (".min.js", ".min.css", ".map", ".bundle.js")):
                continue
            ext = p.suffix.lower()
            if fn.endswith(".blade.php"):
                kind = "code"
            elif ext in CODE_EXT:
                kind = "code"
            elif ext in DOC_EXT:
                kind = "doc"
            elif ext in CONF_EXT and (low in CONF_NAMES or low in ("config.json", "tsconfig.json", "next.config.js", "vite.config.ts", "vite.config.js")):
                kind = "conf"
            elif low in ("dockerfile", "makefile"):
                kind = "conf"
            else:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            lim = MAX_CODE_BYTES if kind == "code" else MAX_DOC_BYTES if kind == "doc" else MAX_CONF_BYTES
            if st.st_size == 0 or st.st_size > lim:
                continue
            yield p, kind, st


def chunk_archivo(repo: str, ruta: str, kind: str, texto: str) -> list[tuple[int, int, str]]:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    if not texto.strip():
        return []
    lines = texto.split("\n")
    size = CODE_LINES if kind == "code" else DOC_LINES
    over = CODE_OVERLAP if kind == "code" else DOC_OVERLAP
    if kind != "code":
        # docs mas largos por fragmento (hasta MAX_CHUNK_CHARS)
        size = DOC_LINES
    out: list[tuple[int, int, str]] = []
    n = len(lines)
    start = 0
    etiqueta = {"code": "code", "doc": "doc", "conf": "conf"}[kind]
    while start < n:
        end = min(n, start + size)
        # recortar si excede MAX_CHUNK_CHARS
        while end > start + 5 and len("\n".join(lines[start:end])) > MAX_CHUNK_CHARS:
            end -= 5
        bloque = "\n".join(lines[start:end]).strip("\n")
        if bloque.strip():
            cab = f"[{etiqueta}] repositorio: {repo} | archivo: {ruta} | lineas {start+1}-{end}"
            out.append((start + 1, end, cab + "\n" + bloque))
        if end >= n:
            break
        start = max(end - over, start + 1)
    return out


def _candidatos():
    for repo, path in fuentes().items():
        for p, kind, st in _iter_archivos(path):
            yield repo, path, p, kind, st


# --------------------------------------------------------------------------- #
# Indexado
# --------------------------------------------------------------------------- #
def indexar(forzar: bool = False, usar_gpu: bool = False, limite: int | None = None, silencioso: bool = False, batch: int = 16):
    _check_ollama()
    con = _connect()
    t0 = time.time()
    existentes = {(r, ru): (m, t) for r, ru, m, t in con.execute("SELECT repo, ruta, mtime, tamano FROM archivos")}
    vistos: set[tuple[str, str]] = set()
    stats = {"archivos_nuevos": 0, "archivos_actualizados": 0, "sin_cambios": 0, "eliminados": 0,
             "chunks": 0, "errores": []}
    tareas = []  # (repo, ruta, kind, chunks)
    for repo, base, p, kind, st in _candidatos():
        rel = p.relative_to(base).as_posix()
        vistos.add((repo, rel))
        prev = existentes.get((repo, rel))
        if prev and not forzar and abs(prev[0] - st.st_mtime) < 1e-6 and prev[1] == st.st_size:
            stats["sin_cambios"] += 1
            continue
        try:
            raw = p.read_bytes()
            try:
                txt = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                txt = raw.decode("utf-8", errors="replace")
            # descartar binarios/minificados
            if "\x00" in txt[:2000]:
                continue
            muestras = txt[:4000].split("\n")
            if muestras and sum(len(x) for x in muestras) / max(len(muestras), 1) > 400:
                continue
            ch = chunk_archivo(repo, rel, kind, txt)
        except Exception as exc:  # noqa: BLE001
            stats["errores"].append(f"{repo}/{rel}: {exc}")
            continue
        tareas.append((repo, rel, st, prev is not None, ch))
        if limite and len(tareas) >= limite:
            break
    total_chunks = sum(len(t[4]) for t in tareas)
    if not silencioso:
        print(f"Fuentes: {len(fuentes())} repos | archivos a (re)indexar: {len(tareas)} | chunks: {total_chunks}", flush=True)

    # procesar por archivo, embebiendo en lotes grandes para eficiencia
    pendientes: list[tuple[str, str, int, int, str]] = []
    for repo, rel, st, era_previo, ch in tareas:
        for (a, b, txt) in ch:
            pendientes.append((repo, rel, a, b, txt))
    textos = [x[4] for x in pendientes]
    vectors = embed_texts(textos, usar_gpu=usar_gpu, batch=batch) if textos else np.zeros((0, 0), dtype=np.float32)
    pos = 0
    for repo, rel, st, era_previo, ch in tareas:
        con.execute("DELETE FROM fragmentos WHERE repo=? AND ruta=?", (repo, rel))
        filas = []
        for (a, b, txt) in ch:
            v = vectors[pos]
            pos += 1
            filas.append((repo, rel, a, b, txt, v.tobytes(), int(v.shape[0])))
        if filas:
            con.executemany("INSERT INTO fragmentos (repo, ruta, inicio, fin, texto, vector, dim) VALUES (?, ?, ?, ?, ?, ?, ?)", filas)
        con.execute(
            "INSERT INTO archivos (repo, ruta, mtime, tamano, chunks, indexado) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(repo, ruta) DO UPDATE SET mtime=excluded.mtime, tamano=excluded.tamano, chunks=excluded.chunks, indexado=excluded.indexado",
            (repo, rel, st.st_mtime, st.st_size, len(filas), datetime.now().isoformat(timespec="seconds")),
        )
        stats["chunks"] += len(filas)
        if era_previo:
            stats["archivos_actualizados"] += 1
        else:
            stats["archivos_nuevos"] += 1
        con.commit()
        if not silencioso and (stats["archivos_nuevos"] + stats["archivos_actualizados"]) % 40 == 0:
            print(f"  ... {stats['archivos_nuevos'] + stats['archivos_actualizados']}/{len(tareas)} archivos, {stats['chunks']} chunks ({time.time()-t0:.0f}s)", flush=True)

    # eliminar archivos que ya no existen (solo si no se uso --limite)
    if not limite:
        for (repo, rel) in existentes:
            if (repo, rel) not in vistos and repo in fuentes():
                con.execute("DELETE FROM fragmentos WHERE repo=? AND ruta=?", (repo, rel))
                con.execute("DELETE FROM archivos WHERE repo=? AND ruta=?", (repo, rel))
                stats["eliminados"] += 1
        con.commit()
    con.close()
    stats["segundos"] = round(time.time() - t0, 1)
    if not silencioso:
        print(f"Listo en {stats['segundos']}s | nuevos {stats['archivos_nuevos']}, actualizados {stats['archivos_actualizados']}, "
              f"sin cambios {stats['sin_cambios']}, eliminados {stats['eliminados']} | chunks nuevos: {stats['chunks']}"
              + (f" | errores: {len(stats['errores'])}" if stats["errores"] else ""), flush=True)
    return stats


# --------------------------------------------------------------------------- #
# Busqueda y estado
# --------------------------------------------------------------------------- #
_STOP = {
    "que", "como", "donde", "cuando", "cual", "para", "por", "con", "sin", "los", "las", "del", "una", "uno",
    "unos", "unas", "este", "esta", "estos", "estas", "ese", "esa", "hay", "tiene", "tengo", "hace", "hacen",
    "sobre", "entre", "desde", "hasta", "todo", "toda", "todos", "todas", "pero", "porque", "tambien", "solo",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has", "into", "when",
    "how", "what", "where", "which", "who", "does", "can", "not", "encuentra", "encuentre", "codigo", "archivo",
    "linea", "lineas", "funcion", "clase", "metodo", "usar", "usa", "usando", "buscar", "busca",
}


def _terminos_fts(consulta: str) -> list[str]:
    tokens = re.findall(r"[0-9A-Za-z_áéíóúüñÁÉÍÓÚÜÑ]{3,}", consulta or "")
    out: list[str] = []
    for t in tokens:
        tl = t.lower()
        if tl in _STOP or tl in out:
            continue
        out.append(tl)
        if len(out) >= 10:
            break
    return out


def buscar(consulta: str, k: int = 6, repo: str | None = None, usar_gpu: bool = False) -> list[dict]:
    """Busqueda hibrida: similitud semantica (embeddings) + refuerzo lexical (FTS5/BM25)."""
    consulta = (consulta or "").strip()
    if not consulta:
        return []
    _check_ollama()
    k = max(1, min(int(k or 6), 20))
    con = _connect()
    fts_rank: dict[int, float] = {}
    try:
        if repo:
            filas = con.execute(
                "SELECT id, repo, ruta, inicio, fin, texto, vector, dim FROM fragmentos WHERE lower(repo) = lower(?)", (repo,)
            ).fetchall()
            if not filas:
                filas = con.execute(
                    "SELECT id, repo, ruta, inicio, fin, texto, vector, dim FROM fragmentos WHERE lower(repo) LIKE lower(?)", (f"%{repo}%",)
                ).fetchall()
        else:
            filas = con.execute(
                "SELECT id, repo, ruta, inicio, fin, texto, vector, dim FROM fragmentos"
            ).fetchall()
        terminos = _terminos_fts(consulta)
        if terminos and filas:
            fq = " OR ".join(f'"{t}"*' for t in terminos)
            try:
                if repo:
                    fts_rows = con.execute(
                        "SELECT rowid, bm25(fragmentos_fts) FROM fragmentos_fts WHERE fragmentos_fts MATCH ? "
                        "AND lower(repo) LIKE lower(?) ORDER BY bm25(fragmentos_fts) LIMIT 150",
                        (fq, f"%{repo}%"),
                    ).fetchall()
                else:
                    fts_rows = con.execute(
                        "SELECT rowid, bm25(fragmentos_fts) FROM fragmentos_fts WHERE fragmentos_fts MATCH ? "
                        "ORDER BY bm25(fragmentos_fts) LIMIT 150",
                        (fq,),
                    ).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            if fts_rows:
                mejor = min(r for _rid, r in fts_rows)  # bm25 mas negativo = mejor
                for rid, r in fts_rows:
                    fts_rank[int(rid)] = ((-r) / (-mejor)) if mejor < 0 else 1.0
    finally:
        con.close()
    if not filas:
        return []
    q = embed_texts([consulta], usar_gpu=usar_gpu, batch=1)[0]
    d = q.shape[0]
    mat = np.zeros((len(filas), d), dtype=np.float32)
    for i, f in enumerate(filas):
        v = np.frombuffer(f[6], dtype=np.float32, count=f[7])
        mat[i] = v[:d]
    final = (mat @ q).astype(np.float32)
    if fts_rank:
        id_pos = {int(f[0]): i for i, f in enumerate(filas)}
        for rid, lx in fts_rank.items():
            pos = id_pos.get(rid)
            if pos is not None:
                final[pos] += 0.30 * lx
    orden = np.argsort(-final)[:k]
    out = []
    for j in orden:
        _id, repo_n, ruta, ini, fin, texto, _v, _d = filas[int(j)]
        out.append({"repo": repo_n, "ruta": ruta, "inicio": int(ini), "fin": int(fin),
                    "score": float(final[int(j)]), "texto": texto})
    return out


def formatear_resultados(res: list[dict], max_chars: int = 1300) -> str:
    if not res:
        return "(sin resultados)"
    partes = []
    for i, r in enumerate(res, start=1):
        t = r["texto"]
        if len(t) > max_chars:
            t = t[:max_chars].rstrip() + "\n…"
        partes.append(f"[{i}] {r['repo']}/{r['ruta']} (lineas {r['inicio']}-{r['fin']}) · relevancia {r['score']:.2f}\n{t}")
    return "\n\n".join(partes)


def estado() -> dict:
    con = _connect()
    try:
        por_repo = con.execute("SELECT repo, COUNT(DISTINCT ruta), COUNT(*) FROM fragmentos GROUP BY repo ORDER BY COUNT(*) DESC").fetchall()
        archivos = con.execute("SELECT COUNT(*) FROM archivos").fetchone()[0]
        total = con.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0]
    finally:
        con.close()
    return {"db": str(DB_PATH), "db_mb": round(DB_PATH.stat().st_size / 1e6, 1) if DB_PATH.exists() else 0,
            "archivos": archivos, "fragmentos": total,
            "repos": [{"repo": r, "archivos": a, "fragmentos": c} for r, a, c in por_repo]}


def formatear_estado(e: dict) -> str:
    lineas = [f"Indice de codigo: {e['archivos']} archivos, {e['fragmentos']} fragmentos, {e['db_mb']} MB ({e['db']})"]
    for r in e["repos"]:
        lineas.append(f"- {r['repo']}: {r['archivos']} archivos, {r['fragmentos']} fragmentos")
    return "\n".join(lineas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("previsualizar")
    p1.add_argument("--limite", type=int, default=0)
    p2 = sub.add_parser("indexar")
    p2.add_argument("--forzar", action="store_true")
    p2.add_argument("--gpu", action="store_true")
    p2.add_argument("--limite", type=int, default=None)
    p2.add_argument("--batch", type=int, default=16)
    p3 = sub.add_parser("buscar")
    p3.add_argument("consulta")
    p3.add_argument("-k", type=int, default=6)
    p3.add_argument("--repo", default=None)
    p3.add_argument("--gpu", action="store_true")
    sub.add_parser("estado")
    args = ap.parse_args(argv)
    if args.cmd == "previsualizar":
        nfiles = 0
        nchunks = 0
        por_repo: dict[str, list[int]] = {}
        for repo, base, p, kind, st in _candidatos():
            try:
                txt = p.read_bytes().decode("utf-8", errors="replace")
            except Exception:
                continue
            if "\x00" in txt[:2000]:
                continue
            ch = chunk_archivo(repo, p.relative_to(base).as_posix(), kind, txt)
            nfiles += 1
            nchunks += len(ch)
            por_repo.setdefault(repo, [0, 0])
            por_repo[repo][0] += 1
            por_repo[repo][1] += len(ch)
        print(f"Archivos candidatos: {nfiles} | chunks estimados: {nchunks}")
        for r, (f, c) in sorted(por_repo.items(), key=lambda kv: -kv[1][1]):
            print(f"  {r:<36} {f:>4} archivos  {c:>5} chunks")
    elif args.cmd == "indexar":
        indexar(forzar=args.forzar, usar_gpu=args.gpu, limite=args.limite, batch=args.batch)
    elif args.cmd == "buscar":
        print(formatear_resultados(buscar(args.consulta, k=args.k, repo=args.repo, usar_gpu=args.gpu)))
    elif args.cmd == "estado":
        print(formatear_estado(estado()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
