#!/usr/bin/env python3
"""Dataset de pilotaje desde repositorios publicos permisivos (Flask BSD-3, Express MIT).

Genera ejemplos de codigo con contexto (archivo/linea + fragmento) para ensenar al
modelo personal a explicar/localizar funciones citando archivo y linea. Separa por
funcion en train / val / holdout para que el holdout no aparezca en entrenamiento.
"""
from __future__ import annotations

import os

import ast
import hashlib
import inspect
import json
import re
from pathlib import Path

DATOS = Path(__file__).resolve().parent / "datos"
_EXT = Path(os.environ.get("IA_LOCAL_REPOS_EXTERNOS", str(Path.home() / "IA-Local-repos-externos")))
FLASK = _EXT / "flask"
EXPRESS = _EXT / "express"
SEMILLA = "repo-ext-20261219"
STOP = {"para", "with", "this", "that", "from", "into", "when", "then", "than", "have", "will", "should", "which",
        "return", "returns", "function", "value", "values", "used", "using", "default", "given", "object", "http"}


def clave_split(repo: str, qual: str) -> float:
    h = hashlib.sha1(f"{SEMILLA}|{repo}|{qual}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


def limpiar_doc(doc: str) -> str:
    doc = inspect.cleandoc(doc or "")
    if not doc:
        return ""
    parrafos = [p.strip() for p in re.split(r"\n\s*\n", doc) if p.strip()]
    txt = parrafos[0] if parrafos else doc
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt.lower().startswith((".. ", ":param", ":return", "parameters", "args:")):
        return ""
    return txt


def recortar(txt: str, n: int) -> str:
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) <= n:
        return txt
    corte = txt.rfind(" ", 0, n - 1)
    if corte < n // 2:
        corte = n - 1
    return txt[:corte].rstrip(" ,;.") + "…"


def collect_flask():
    out = []
    for p in sorted((FLASK / "src" / "flask").rglob("*.py")):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            continue
        rel = p.relative_to(FLASK).as_posix()
        lineas = src.splitlines()

        def visitar(nodes, prefijo=""):
            for node in nodes:
                if isinstance(node, ast.ClassDef):
                    visitar(node.body, prefijo + node.name + ".")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name.startswith("__"):
                        continue
                    qual = prefijo + node.name
                    try:
                        args = ast.unparse(node.args)
                    except Exception:
                        args = ""
                    ret = ""
                    if getattr(node, "returns", None) is not None:
                        try:
                            ret = " -> " + ast.unparse(node.returns)
                        except Exception:
                            ret = ""
                    kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    firma = f"{kw} {node.name}({args}){ret}"
                    doc = limpiar_doc(ast.get_docstring(node) or "")
                    fin = min(getattr(node, "end_lineno", node.lineno), node.lineno + 24)
                    snippet = "\n".join(lineas[node.lineno - 1: fin])
                    out.append({"repo": "Flask", "lang": "python", "archivo": rel, "linea": node.lineno,
                                "qual": qual, "firma": firma, "doc": doc, "snippet": snippet})
        visitar(tree.body)
    return out


def collect_express():
    out = []
    rx_asig = re.compile(r"^\s*([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)?)\s*=\s*function(?:\s+([A-Za-z_$][\w$]*))?\s*\(([^)]*)\)")
    rx_decl = re.compile(r"^\s*function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)")
    rx_var = re.compile(r"^\s*(?:var|let|const)\s+([A-Za-z_$][\w$]*)\s*=\s*function(?:\s+[A-Za-z_$][\w$]*)?\s*\(([^)]*)\)")
    for p in sorted((EXPRESS / "lib").rglob("*.js")):
        src = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(EXPRESS).as_posix()
        lineas = src.splitlines()
        for i, linea in enumerate(lineas, start=1):
            m = rx_asig.match(linea)
            qual = args = ""
            nombre = ""
            if m:
                lhs, fn_name, args = m.group(1), m.group(2), m.group(3)
                if lhs.startswith("module.exports"):
                    continue
                qual = lhs
                nombre = fn_name or lhs.split(".")[-1]
            else:
                m = rx_decl.match(linea)
                if m:
                    qual = nombre = m.group(1)
                    args = m.group(2)
                else:
                    m = rx_var.match(linea)
                    if m:
                        qual = nombre = m.group(1)
                        args = m.group(2)
            if not qual or not nombre:
                continue
            firma = f"function {nombre}({args.strip()})"
            snippet = "\n".join(lineas[i - 1: min(len(lineas), i + 8)])
            out.append({"repo": "Express", "lang": "javascript", "archivo": rel, "linea": i,
                        "qual": qual, "firma": firma, "doc": "", "snippet": snippet})
    return out


def unicos(items):
    cuenta = {}
    for x in items:
        cuenta[x["qual"]] = cuenta.get(x["qual"], 0) + 1
    return [x for x in items if cuenta[x["qual"]] == 1]


def ejemplos_para(x: dict, docstring: bool) -> dict:
    lang = "python" if x["lang"] == "python" else "javascript"
    head = f"[Repositorio: {x['repo']} | Archivo: {x['archivo']} | Línea: {x['linea']}]"
    snippet = recortar(x["snippet"], 480)
    code = f"{head}\n```{lang}\n{snippet}\n```"
    if docstring:
        doc = recortar(x["doc"], 220)
        user = (code + "\n¿Qué hace esta función? Explícalo brevemente y cita el archivo y la línea.")
        assistant = (f"La función `{x['qual']}` está en `{x['archivo']}`, línea {x['linea']}. "
                     f"Según su documentación: {doc}\n\nFuente: {x['archivo']}, línea {x['linea']}.")
        tipo = "explicacion"
    else:
        user = (code + "\n¿En qué archivo y línea está definida esta función y cuál es su firma? Cita archivo y línea.")
        assistant = (f"La función `{x['qual']}` está definida en `{x['archivo']}`, línea {x['linea']}.\n\n"
                     f"Firma: `{recortar(x['firma'], 160)}`.\n\nFuente: {x['archivo']}, línea {x['linea']}.")
        tipo = "ubicacion"
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
            "categoria": "codigo_repo", "origen": f"repo_{x['repo'].lower()}", "tipo": tipo,
            "meta": {"repo": x["repo"], "archivo": x["archivo"], "linea": x["linea"], "firma": recortar(x["firma"], 160),
                     "keywords": [w.lower() for w in re.findall(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]{5,}", x["doc"])
                                  if w.lower() not in STOP][:12]}}


def main() -> int:
    flask = unicos(collect_flask())
    express = unicos(collect_express())
    print(f"Flask unicas: {len(flask)} (doc>=40: {sum(1 for x in flask if len(x['doc']) >= 40)})")
    print(f"Express unicas: {len(express)}")
    splits = {"train": [], "val": [], "holdout": []}
    for x in flask + express:
        r = clave_split(x["repo"], x["qual"])
        sp = "holdout" if r < 15 else ("val" if r < 25 else "train")
        splits[sp].append(x)
    # para train: ubicacion de todas + explicacion de las que tengan docstring
    train_rows = [ejemplos_para(x, False) for x in splits["train"]]
    train_rows += [ejemplos_para(x, True) for x in splits["train"] if len(x["doc"]) >= 40]
    # para val: ambos tipos disponibles
    val_rows = [ejemplos_para(x, False) for x in splits["val"]]
    val_rows += [ejemplos_para(x, True) for x in splits["val"] if len(x["doc"]) >= 40]
    holdout_rows = [ejemplos_para(x, False) for x in splits["holdout"]]
    holdout_rows += [ejemplos_para(x, True) for x in splits["holdout"] if len(x["doc"]) >= 40]
    print(f"Funciones split: train={len(splits['train'])}, val={len(splits['val'])}, holdout={len(splits['holdout'])}")
    print(f"Ejemplos repo: train={len(train_rows)}, val={len(val_rows)}, holdout={len(holdout_rows)}")
    # replay: 156 ejemplos de ronda 5 (120 replay + 36 tools)
    replay = []
    for line in (DATOS / "train_r5_light.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            replay.append(json.loads(line))
    train_all = replay + train_rows
    print(f"Train total con replay: {len(train_all)} ({len(replay)} replay + {len(train_rows)} repo)")
    for nombre, filas in (("train_repo_ext.jsonl", train_all), ("val_repo_ext.jsonl", val_rows),
                          ("holdout_repo_ext.jsonl", holdout_rows)):
        with (DATOS / nombre).open("w", encoding="utf-8") as f:
            for row in filas:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "repos": [
            {"nombre": "Flask", "url": "https://github.com/pallets/flask", "commit": "49943b5a94413a530761350f04e896f76e8d620e",
             "licencia": "BSD-3-Clause", "archivo_licencia": "LICENSE.txt"},
            {"nombre": "Express", "url": "https://github.com/expressjs/express", "commit": "43fca52d28a422c8be48fd489cbd4f2d6152bab6",
             "licencia": "MIT", "archivo_licencia": "LICENSE"},
        ],
        "conteos": {"train_repo": len(train_rows), "val_repo": len(val_rows), "holdout_repo": len(holdout_rows),
                    "replay": len(replay), "train_total": len(train_all)},
        "tipos_holdout": {t: sum(1 for r in holdout_rows if r["tipo"] == t) for t in ("ubicacion", "explicacion")},
    }
    (DATOS / "repos_fuentes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
