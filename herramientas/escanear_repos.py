#!/usr/bin/env python3
"""Escaneo estatico rapido de todos los repositorios del usuario (Gael1435).

- Sintaxis: PHP (php -l via XAMPP), Python (py_compile), JS (node --check), JSON (json.loads)
- Patrones de riesgo/calidad: secretos, eval, shell=True, verify=False, CORS abierto, except pass, TODO/FIXME, console.log
- Salida: C:\\Users\\gaele\\IA-Local\\revisiones\\scan_general.json y 00-scan-general-AAAAMMDD.md
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLONES = Path(r"C:\AI\repos\Gael1435")
LOCALES = {
    "alpha-killer": Path(r"C:\dev\alpha-killer"),
    "gestor_tareas_local": Path(r"C:\Users\gaele\OneDrive\Desktop\gestor_tareas_local"),
}
OUT_DIR = Path(r"C:\Users\gaele\IA-Local\revisiones")
PHP = r"C:\xampp\php\php.exe"
SKIP_DIRS = {".git", "node_modules", "vendor", "dist", "build", ".dart_tool", "coverage", "__pycache__", ".venv", "venv", "target", "obj", "bin", ".gradle", ".idea", "storage", "Debug", "Release", ".next", ".expo", "Pods"}

PATTERNS = [
    ("secreto_aws", r"AKIA[0-9A-Z]{16}", "alta"),
    ("secreto_google", r"AIza[0-9A-Za-z_\-]{30,}", "alta"),
    ("secreto_openai_sk", r"sk-[A-Za-z0-9_\-]{24,}", "alta"),
    ("token_github", r"gh[pousr]_[A-Za-z0-9]{30,}", "alta"),
    ("clave_privada", r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----", "alta"),
    ("password_hardcodeado", r"(?i)(password|passwd|contrasena|contraseña|api_key|apikey|secret_key|secret|token)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]", "revisar"),
    ("eval", r"(?<![A-Za-z0-9_])eval\s*\(", "alta"),
    ("exec_python", r"(?<![A-Za-z0-9_])exec\s*\(", "revisar"),
    ("shell_true", r"shell\s*=\s*True", "alta"),
    ("verify_false", r"verify\s*=\s*False", "media"),
    ("cors_abierto", r"allow_origins\s*=\s*\[\s*['\"]\*['\"]\s*\]", "media"),
    ("except_pass", r"except[^\n]*:\s*\n\s*pass\b", "baja"),
    ("debug_true", r"(?i)debug\s*=\s*True", "baja"),
    ("todo_fixme", r"(?i)\b(TODO|FIXME|HACK|XXX)\b", "baja"),
    ("console_log", r"console\.log\s*\(", "info"),
    ("innerHTML", r"\.innerHTML\s*=", "info"),
    ("var_js", r"(?<![A-Za-z0-9_$])var\s+[A-Za-z_$]", "info"),
]
REGEX = [(n, re.compile(p), s) for n, p, s in PATTERNS]
REGEX_EXCEPT_PASS = re.compile(r"except[^\n]*:\s*\n\s*pass\b", re.MULTILINE)

CODE_LANG = {".php": "php", ".js": "js", ".mjs": "js", ".cjs": "js", ".py": "py", ".json": "json"}


def run(cmd, cwd=None, timeout=40):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return -1, str(e)


def escanear_repo(nombre: str, base: Path) -> dict:
    res = {"repo": nombre, "ruta": str(base), "archivos_escaneados": 0, "lint": {"ok": 0, "fallos": []},
           "hallazgos": {}, "conteo_ext": {}, "tests": [], "loc": 0, "notas": []}
    hall: dict[str, list] = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            p = Path(root) / fn
            rel = p.relative_to(base).as_posix()
            ext = p.suffix.lower()
            low = fn.lower()
            try:
                st = p.stat()
            except OSError:
                continue
            res["conteo_ext"][ext or "(sin ext)"] = res["conteo_ext"].get(ext or "(sin ext)", 0) + 1
            if re.search(r"(^|/)(tests?|__tests__|spec)/|(^|/)(test_|.*_test\.|.*\.test\.|.*\.spec\.|conftest\.py|phpunit\.xml)", rel.lower()):
                res["tests"].append(rel)
            if st.st_size > 400_000 or any(x in low for x in (".min.", "lock", ".map")):
                continue
            # lint de sintaxis
            lang = CODE_LANG.get(ext) if low not in ("package-lock.json", "composer.lock", "package.json") or low == "package.json" else None
            if ext == ".json" and low not in ("package-lock.json", "composer.lock", "pubspec.lock", "tsconfig.tsbuildinfo"):
                try:
                    json.loads(p.read_text(encoding="utf-8-sig"))
                    res["lint"]["ok"] += 1
                except Exception as e:  # noqa: BLE001
                    res["lint"]["fallos"].append(f"JSON invalido {rel}: {str(e)[:80]}")
            elif ext == ".php":
                rc, out = run([PHP, "-l", str(p)], timeout=30)
                if rc == 0:
                    res["lint"]["ok"] += 1
                else:
                    res["lint"]["fallos"].append(f"PHP {rel}: {out.splitlines()[0][:120] if out else 'error'}")
            elif ext == ".py":
                rc, out = run([sys.executable, "-m", "py_compile", str(p)], timeout=30)
                if rc == 0:
                    res["lint"]["ok"] += 1
                else:
                    res["lint"]["fallos"].append(f"PY {rel}: {out.splitlines()[-1][:120] if out else 'error'}")
            elif ext in (".js", ".mjs", ".cjs"):
                rc, out = run(["node", "--check", str(p)], timeout=30)
                if rc == 0:
                    res["lint"]["ok"] += 1
                else:
                    res["lint"]["fallos"].append(f"JS {rel}: {out.splitlines()[0][:120] if out else 'error'}")
            # escaneo de texto
            if ext in (".php", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".py", ".json", ".yml", ".yaml", ".html", ".css", ".md", ".env", ".example", ".txt", ".sh", ".ps1", ".bat", ".blade.php") or low in ("dockerfile", ".env.example", "env.example") or low.endswith(".php"):
                try:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                lineas = txt.splitlines()
                res["archivos_escaneados"] += 1
                res["loc"] += len(lineas)
                for name, rx, sev in REGEX:
                    if name in ("todo_fixme", "console_log", "innerHTML", "var_js"):
                        hits = rx.findall(txt)
                        if hits:
                            hall.setdefault(name, {"severidad": sev, "total": 0, "muestras": []})
                            hall[name]["total"] += len(hits)
                            if len(hall[name]["muestras"]) < 4:
                                # localizar primera linea
                                for i, l in enumerate(lineas, 1):
                                    if rx.search(l):
                                        hall[name]["muestras"].append(f"{rel}:{i}: {l.strip()[:120]}")
                                        break
                        continue
                    if name == "except_pass":
                        hits = REGEX_EXCEPT_PASS.findall(txt)
                        if hits:
                            hall.setdefault(name, {"severidad": sev, "total": 0, "muestras": []})
                            hall[name]["total"] += len(hits)
                            if len(hall[name]["muestras"]) < 3:
                                for i, l in enumerate(lineas, 1):
                                    if "except" in l and i < len(lineas) and lineas[i].strip() == "pass":
                                        hall[name]["muestras"].append(f"{rel}:{i}")
                                        break
                        continue
                    for i, l in enumerate(lineas, 1):
                        if rx.search(l):
                            # ignorar ejemplos/placeholders obvios
                            ls = l.strip()
                            if any(x in ls.lower() for x in ("example", "ejemplo", "placeholder", "your_", "tu_api", "xxx", "cambia_", "<your", "dummy", "fake")):
                                continue
                            hall.setdefault(name, {"severidad": sev, "total": 0, "muestras": []})
                            hall[name]["total"] += 1
                            if len(hall[name]["muestras"]) < 4:
                                hall[name]["muestras"].append(f"{rel}:{i}: {ls[:130]}")
    res["hallazgos"] = hall
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fuentes: dict[str, Path] = {}
    if CLONES.is_dir():
        for d in sorted(CLONES.iterdir()):
            if d.is_dir():
                fuentes[d.name] = LOCALES.get(d.name, d)
    for n, p in LOCALES.items():
        if p.is_dir():
            fuentes[n] = p
    resultados = []
    t0 = time.time()
    for n, p in fuentes.items():
        r = escanear_repo(n, p)
        resultados.append(r)
        print(f"{n:<36} lint_ok={r['lint']['ok']:<4} fallos={len(r['lint']['fallos'])} | " +
              ", ".join(f"{k}({v['severidad'][0]})={v['total']}" for k, v in r["hallazgos"].items() if v["severidad"] != "info") +
              f" | info: " + ", ".join(f"{k}={v['total']}" for k, v in r["hallazgos"].items() if v["severidad"] == "info"), flush=True)
        for f in r["lint"]["fallos"][:5]:
            print("     !", f[:160], flush=True)
    fecha = datetime.now().strftime("%Y%m%d")
    data = {"generado": datetime.now().isoformat(timespec="seconds"), "segundos": round(time.time() - t0, 1), "repos": resultados}
    (OUT_DIR / "scan_general.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# Escaneo general de repositorios (Gael1435) — {fecha}", "",
          f"Generado en {data['segundos']}s. Cubre {len(resultados)} repositorios (sin `node_modules`, `vendor`, `dist`, etc.).", "",
          "> Nota: los patrones son indicios para revisar manualmente, no todos son vulnerabilidades reales.", "",
          "| Repo | LOC | Lint OK | Fallos lint | Secretos (alta) | Patrones a revisar | Info (estilo) |", "|---|---:|---:|---:|---:|---|---|"]
    for r in resultados:
        altas = sum(v["total"] for k, v in r["hallazgos"].items() if v["severidad"] in ("alta", "media", "revisar") and k != "except_pass")
        revisar = ", ".join(f"{k}={v['total']}" for k, v in r["hallazgos"].items() if v["severidad"] in ("alta", "media", "revisar"))
        info = ", ".join(f"{k}={v['total']}" for k, v in r["hallazgos"].items() if v["severidad"] in ("info", "baja"))
        md.append(f"| `{r['repo']}` | {r['loc']} | {r['lint']['ok']} | {len(r['lint']['fallos'])} | {altas} | {revisar or '—'} | {info or '—'} |")
    md += ["", "## Detalle por repositorio", ""]
    for r in resultados:
        md.append(f"### {r['repo']} (`{r['ruta']}`)")
        md.append(f"- LOC escaneadas: {r['loc']} · archivos: {r['archivos_escaneados']} · tests detectados: {len(r['tests'])}" + (f" ({', '.join(r['tests'][:5])})" if r["tests"] else ""))
        if r["lint"]["fallos"]:
            md.append(f"- ❌ **Fallos de sintaxis ({len(r['lint']['fallos'])})**:")
            for f in r["lint"]["fallos"][:12]:
                md.append(f"  - {f}")
        else:
            md.append(f"- ✅ Sintaxis: {r['lint']['ok']} archivos validados sin errores")
        for k, v in r["hallazgos"].items():
            md.append(f"- Patrón `{k}` (severidad {v['severidad']}, {v['total']}):")
            for m in v["muestras"]:
                md.append(f"  - {m}")
        md.append("")
    (OUT_DIR / f"00-scan-general-{fecha}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nGuardado: {OUT_DIR / f'00-scan-general-{fecha}.md'} ({data['segundos']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
