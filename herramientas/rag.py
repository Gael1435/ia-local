#!/usr/bin/env python3
"""Motor local de documentos y memoria (RAG) para IA Local.

Caracteristicas:
- Indexa los archivos de  IA-Local/documentos  (txt, md, pdf, docx, xlsx, html, imagenes, codigo...).
- Extrae texto de PDFs con capa de texto; si una pagina es un escaneo (sin texto) aplica OCR local
  (PyMuPDF + Tesseract con spa+eng). Tambien hace OCR de imagenes sueltas.
- Usa el modelo de embeddings local de Ollama (qwen3-embedding:0.6b).
- Busqueda HIBRIDA: similitud semantica (embeddings) + refuerzo lexical (FTS5/BM25 con SQLite).
- Citas verificables: archivo + pagina (PDF) o linea (texto plano); marca OCR cuando aplica.
- La memoria persistente vive en  IA-Local/memoria/MEMORIA.md  y también se indexa.

Uso:
    python rag.py indexar [--forzar]
    python rag.py buscar "consulta" [-k 5] [--ambito documentos|memoria|todo] [--umbral 0.40]
    python rag.py estado
"""
from __future__ import annotations

import argparse
import html as html_lib
import os
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE / "documentos"
MEM_DIR = BASE / "memoria"
DB_PATH = MEM_DIR / "rag.sqlite"
MEMORY_FILE = MEM_DIR / "MEMORIA.md"
RESUMEN_FILE = MEM_DIR / "RESUMEN.md"
TESSDATA_DIR = BASE / "bin" / "tessdata"
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"
MEMORY_SOURCE = "memoria/MEMORIA.md"

CHUNK_CHARS = 1400
OVERLAP_CHARS = 250
EMBED_BATCH = 16
MAX_FILE_MB = 40
LEX_PESO = 0.30
UMBRAL_RELEVANCIA = 0.47  # calibrado con qwen3-embedding:0.6b (relevantes >=0.51, ruido <=0.41) sin reranker
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_PESO = 0.25
UMBRAL_RERANK = 0.40  # recalibrado con preguntas reales + ruido (ruido max 0.379 en corpus inicial)
PENALIZA_CORTO = 0.08  # los fragmentos muy cortos (portadas/titulos) suelen ser poco informativos
MIN_CHARS_UTIL = 80
TWIN_EXTS = {".md", ".markdown", ".pdf", ".docx"}  # gemelos del mismo documento (p. ej. guia.md + guia.pdf)
RERANK_CACHE: dict = {"tok": None, "model": None, "fail": False}

OCR_DPI = 200
MIN_PDF_CHARS = 40  # si una pagina tiene menos texto no-espacio, se intenta OCR

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".sql", ".sh", ".ps1", ".cmd", ".bat",
    ".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env",
    ".xml", ".tex", ".srt", ".vtt",
}
HTML_EXTS = {".html", ".htm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_EXTS = TEXT_EXTS | HTML_EXTS | IMAGE_EXTS | {".pdf", ".docx", ".xlsx", ".pptx"}

MEMORY_HEADER = "# Memoria persistente de la IA Local\n\n"

_STOP = {
    "que", "como", "donde", "cuando", "cual", "para", "por", "con", "sin", "los", "las", "del", "una", "uno",
    "unos", "unas", "este", "esta", "estos", "estas", "ese", "esa", "hay", "tiene", "tengo", "hace", "hacen",
    "sobre", "entre", "desde", "hasta", "todo", "toda", "todos", "todas", "pero", "porque", "tambien", "solo",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has", "into", "when",
    "how", "what", "where", "which", "who", "does", "can", "not", "dice", "segun", "documento",
    "documentos", "archivo", "archivos", "texto", "algo", "algun", "alguna", "mis", "tus", "sus",
    "cuanto", "cuanta", "cuantos", "cuantas", "quien", "quienes", "puedo", "puede", "pueden", "quiero",
    "necesito", "dime", "decir", "saber", "favor", "haz", "dame", "hacer", "haces",
}


# --------------------------------------------------------------------------- #
# Utilidades / esquema
# --------------------------------------------------------------------------- #
def _connect() -> sqlite3.Connection:
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS archivos (
            ruta TEXT PRIMARY KEY,
            mtime REAL,
            tamano INTEGER,
            fragmentos INTEGER,
            indexado TEXT
        );
        CREATE TABLE IF NOT EXISTS fragmentos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ruta TEXT NOT NULL,
            idx INTEGER NOT NULL,
            pagina INTEGER,
            linea INTEGER,
            linea_fin INTEGER,
            texto TEXT NOT NULL,
            vector BLOB NOT NULL,
            dim INTEGER NOT NULL,
            ocr INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_fragmentos_ruta ON fragmentos(ruta);
        """
    )
    # migracion suave de bases creadas antes de esta version
    cols = {r[1] for r in con.execute("PRAGMA table_info(fragmentos)")}
    if "linea" not in cols:
        con.execute("ALTER TABLE fragmentos ADD COLUMN linea INTEGER")
    if "linea_fin" not in cols:
        con.execute("ALTER TABLE fragmentos ADD COLUMN linea_fin INTEGER")
    if "ocr" not in cols:
        con.execute("ALTER TABLE fragmentos ADD COLUMN ocr INTEGER NOT NULL DEFAULT 0")

    # indice lexical FTS5 (mismo patron que codigo.py)
    con.executescript(
        """
        -- indice lexical FTS5 (mismo patron que codigo.py); como es una tabla FTS normal
        -- (guarda su propio contenido), los triggers usan DELETE/INSERT por rowid.
        DROP TRIGGER IF EXISTS rag_frag_ai;
        DROP TRIGGER IF EXISTS rag_frag_ad;
        DROP TRIGGER IF EXISTS rag_frag_au;
        CREATE VIRTUAL TABLE IF NOT EXISTS fragmentos_fts USING fts5(
            texto, ruta UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER rag_frag_ai AFTER INSERT ON fragmentos BEGIN
            INSERT INTO fragmentos_fts(rowid, texto, ruta) VALUES (new.id, new.texto, new.ruta);
        END;
        CREATE TRIGGER rag_frag_ad AFTER DELETE ON fragmentos BEGIN
            DELETE FROM fragmentos_fts WHERE rowid = old.id;
        END;
        CREATE TRIGGER rag_frag_au AFTER UPDATE ON fragmentos BEGIN
            DELETE FROM fragmentos_fts WHERE rowid = old.id;
            INSERT INTO fragmentos_fts(rowid, texto, ruta) VALUES (new.id, new.texto, new.ruta);
        END;
        """
    )
    # sincronizar el indice lexical si quedo desfasado (p. ej. al crear FTS5 despues)
    n_frag = con.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0]
    n_fts = con.execute("SELECT COUNT(*) FROM fragmentos_fts").fetchone()[0]
    if n_frag != n_fts:
        con.execute("DELETE FROM fragmentos_fts")
        con.execute("INSERT INTO fragmentos_fts(rowid, texto, ruta) SELECT id, texto, ruta FROM fragmentos")
    con.commit()
    return con


def _check_ollama() -> None:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        modelos = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Ollama no responde en http://127.0.0.1:11434. "
            "Arranca Ollama (ollama serve) e inténtalo de nuevo."
        ) from exc
    if EMBED_MODEL not in modelos and f"{EMBED_MODEL}:latest" not in modelos:
        raise RuntimeError(
            f"Falta el modelo de embeddings '{EMBED_MODEL}'. "
            f"Ejecuta:  ollama pull {EMBED_MODEL}"
        )


def embed_texts(texts: list[str]) -> np.ndarray:
    """Devuelve una matriz (n, dim) de vectores normalizados (float32)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    vectores: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        lote = texts[i : i + EMBED_BATCH]
        # num_gpu=0 + num_ctx pequeño: los embeddings corren en CPU (~0,9 GB RAM)
        # y no desalojan al modelo principal de la VRAM de la GPU.
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={
                "model": EMBED_MODEL,
                "input": lote,
                "keep_alive": "15m",
                "options": {"num_ctx": 2048, "num_gpu": 0},
            },
            timeout=600,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Error de embeddings ({r.status_code}): {r.text[:300]}")
        data = r.json()
        emb = data.get("embeddings")
        if emb is None and "embedding" in data:
            emb = [data["embedding"]]
        if not emb or len(emb) != len(lote):
            raise RuntimeError("Respuesta inesperada del endpoint /api/embed")
        vectores.extend(emb)
    arr = np.asarray(vectores, dtype=np.float32)
    normas = np.linalg.norm(arr, axis=1, keepdims=True)
    normas[normas == 0] = 1.0
    return arr / normas


# --------------------------------------------------------------------------- #
# OCR (Tesseract + PyMuPDF + Pillow)
# --------------------------------------------------------------------------- #
def _tesseract_exe() -> str | None:
    candidatos = [
        os.environ.get("TESSERACT_CMD", ""),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
    ]
    for c in candidatos:
        if c and Path(c).exists():
            return str(c)
    return None


def _ocr_config() -> tuple[str, str | None]:
    """Devuelve (idiomas_tesseract, tessdata_dir|None)."""
    dirs: list[Path] = []
    if TESSDATA_DIR.exists():
        dirs.append(TESSDATA_DIR)
    exe = _tesseract_exe()
    if exe:
        d = Path(exe).parent / "tessdata"
        if d.exists():
            dirs.append(d)
    if TESSDATA_DIR.exists():
        locales = {p.stem for p in TESSDATA_DIR.glob("*.traineddata")}
    else:
        locales = set()
    if not locales and dirs:
        locales = {p.stem for p in dirs[-1].glob("*.traineddata")}
    langs = [x for x in ("spa", "eng") if x in locales]
    lang = "+".join(langs) if langs else "eng"
    td = str(TESSDATA_DIR) if TESSDATA_DIR.exists() and locales else None
    return lang, td


def _ocr_imagen(img) -> str:
    import pytesseract

    exe = _tesseract_exe()
    if not exe:
        raise RuntimeError(
            "OCR no disponible: instala Tesseract (winget install UB-Mannheim.TesseractOCR) y "
            f"coloca spa.traineddata/eng.traineddata en {TESSDATA_DIR}."
        )
    pytesseract.pytesseract.tesseract_cmd = exe
    lang, td = _ocr_config()
    kwargs: dict = {"lang": lang}
    if td:
        os.environ["TESSDATA_PREFIX"] = Path(td).as_posix()
        kwargs["config"] = f"--tessdata-dir {Path(td).as_posix()}"
    return pytesseract.image_to_string(img, **kwargs).strip()


def _ocr_pdf_pagina(path: Path, pagina_0: int) -> str:
    try:
        import pymupdf
    except ImportError:  # versiones antiguas usaban el nombre fitz
        import fitz as pymupdf  # type: ignore
    from PIL import Image

    doc = pymupdf.open(str(path))
    try:
        page = doc.load_page(pagina_0)
        pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()
    return _ocr_imagen(img)


# --------------------------------------------------------------------------- #
# Extraccion de texto (devuelve piezas: (pagina|None, texto, linea_base|None, es_ocr))
# --------------------------------------------------------------------------- #
def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>|</tr>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _extract_pdf(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    hay_ocr = _tesseract_exe() is not None
    partes: list[tuple[int | None, str, int | None, bool]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            txt = ""
        solo = re.sub(r"\s+", "", txt)
        es_ocr = False
        if len(solo) < MIN_PDF_CHARS and hay_ocr:
            try:
                t2 = _ocr_pdf_pagina(path, i - 1)
            except Exception:  # noqa: BLE001
                t2 = ""
            if len(re.sub(r"\s+", "", t2)) > len(solo):
                txt, es_ocr = t2, True
        if txt.strip():
            partes.append((i, txt, None, es_ocr))
    return partes


def _extract_image(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    from PIL import Image

    if not _tesseract_exe():
        raise RuntimeError(
            "Es una imagen y OCR no esta disponible (instala Tesseract y sus traineddata)."
        )
    with Image.open(path) as img:
        txt = _ocr_imagen(img)
    return [(None, txt, None, True)] if txt.strip() else []


def _ocr_imagenes_zip(path: Path, prefijo: str, limite: int = 16) -> str:
    """OCR de las imagenes incrustadas (DOCX/PPTX) cuando el texto extraido es escaso."""
    import io
    import zipfile
    from PIL import Image

    if not _tesseract_exe():
        return ""
    textos: list[str] = []
    try:
        with zipfile.ZipFile(path) as z:
            nombres = [n for n in z.namelist() if n.startswith(prefijo) or (not prefijo and not n.startswith("docProps/"))
                       if Path(n).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}]
            for n in sorted(nombres)[:limite]:
                try:
                    img = Image.open(io.BytesIO(z.read(n)))
                    if img.width < 200 or img.height < 100:
                        continue
                    if img.mode not in ("L", "RGB"):
                        img = img.convert("RGB")
                    if img.width < 800:
                        escala = min(2.0, 800 / max(img.width, 1))
                        img = img.resize((int(img.width * escala), int(img.height * escala)))
                    t = _ocr_imagen(img)
                    if t and t.strip():
                        textos.append(t.strip())
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        return ""
    return "\n\n".join(textos)


DOCX_OCR_UMBRAL = 500


def _extract_docx(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    import docx  # python-docx

    doc = docx.Document(str(path))
    lineas = [p.text for p in doc.paragraphs if p.text.strip()]
    for tabla in doc.tables:
        for fila in tabla.rows:
            celdas = [c.text.strip() for c in fila.cells]
            if any(celdas):
                lineas.append(" | ".join(celdas))
    texto = "\n".join(lineas)
    es_ocr = False
    if len(re.sub(r"\s+", " ", texto).strip()) < DOCX_OCR_UMBRAL and _tesseract_exe():
        ocr = _ocr_imagenes_zip(path, "")
        if ocr:
            texto = (texto + "\n\n" + ocr).strip()
            es_ocr = True
    return [(None, texto, None, es_ocr)] if texto.strip() else []


def _extract_pptx(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    """Extrae el texto de cada diapositiva PPTX sin depender de python-pptx."""
    import zipfile
    from xml.etree import ElementTree as ET

    partes: list[tuple[int | None, str, int | None, bool]] = []
    try:
        with zipfile.ZipFile(path) as z:
            nombres = [n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
            nombres.sort(key=lambda n: int(re.search(r"(\d+)", n).group(1)))
            for i, n in enumerate(nombres, start=1):
                try:
                    root = ET.fromstring(z.read(n))
                except Exception:  # noqa: BLE001
                    continue
                lineas: list[str] = []
                for p in root.iter():
                    if not p.tag.endswith("}p"):
                        continue
                    tramos = [t.text or "" for t in p.iter() if t.tag.endswith("}t")]
                    linea = "".join(tramos).strip()
                    if linea:
                        lineas.append(linea)
                texto = "\n".join(lineas).strip()
                if texto:
                    partes.append((i, texto, None, False))
    except Exception:  # noqa: BLE001
        return []
    return partes


def _extract_xlsx(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    partes: list[tuple[int | None, str, int | None, bool]] = []
    try:
        for hoja in wb.worksheets:
            filas_txt: list[str] = []
            for fila in hoja.iter_rows(values_only=True):
                vals = ["" if v is None else str(v) for v in fila]
                if any(v.strip() for v in vals):
                    filas_txt.append(" | ".join(vals).rstrip(" |"))
            if filas_txt:
                partes.append((None, f"### Hoja: {hoja.title}\n" + "\n".join(filas_txt), None, False))
    finally:
        wb.close()
    return partes


def _secciones_markdown(texto: str) -> list[tuple[int | None, str, int | None, bool]]:
    """Divide Markdown por encabezados (#, ##...) conservando el numero de linea absoluto."""
    lineas = texto.splitlines(keepends=True)
    if not lineas:
        return []
    heads = [i for i, l in enumerate(lineas) if re.match(r"^ {0,3}#{1,6}\s+\S", l)]
    if not heads:
        return [(None, texto, 1, False)]
    piezas: list[tuple[int | None, str, int | None, bool]] = []
    if heads[0] > 0:
        piezas.append((None, "".join(lineas[: heads[0]]), 1, False))
    for n, a in enumerate(heads):
        b = heads[n + 1] if n + 1 < len(heads) else len(lineas)
        piezas.append((None, "".join(lineas[a:b]), a + 1, False))
    return piezas


def extract_text(path: Path) -> list[tuple[int | None, str, int | None, bool]]:
    """Devuelve [(pagina|None, texto, linea_base|None, es_ocr), ...]."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".xlsx":
        return _extract_xlsx(path)
    if ext == ".pptx":
        return _extract_pptx(path)
    if ext in IMAGE_EXTS:
        return _extract_image(path)
    txt = _read_text_file(path)
    if ext in HTML_EXTS:
        return [(None, _strip_html(txt), None, False)]
    if ext in {".md", ".markdown"}:
        return _secciones_markdown(txt)
    return [(None, txt, 1, False)]


def chunk_text_spans(text: str) -> list[tuple[str, int, int]]:
    """Trocea el texto en fragmentos con solape. Devuelve [(trozo, inicio, fin), ...]."""
    text = re.sub(r"\r\n?", "\n", text)
    if not text.strip():
        return []
    spans: list[tuple[str, int, int]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + CHUNK_CHARS)
        if end < n:
            minimo = start + CHUNK_CHARS // 2
            corte = text.rfind("\n\n", minimo, end)
            if corte == -1:
                corte = text.rfind("\n", minimo, end)
            if corte == -1:
                corte = text.rfind(" ", minimo, end)
            if corte != -1:
                end = corte
        trozo = text[start:end].strip()
        if trozo:
            spans.append((trozo, start, end))
        if end >= n:
            break
        start = max(end - OVERLAP_CHARS, start + 1)
    return spans


def chunk_text(text: str) -> list[str]:
    return [t for t, _i, _f in chunk_text_spans(text)]


# --------------------------------------------------------------------------- #
# Indexacion
# --------------------------------------------------------------------------- #
def _guardar_fragmentos(
    con: sqlite3.Connection,
    ruta: str,
    piezas: list[tuple],
) -> int:
    """Trocea, embebe y reemplaza los fragmentos de una ruta. Devuelve nº de fragmentos."""
    con.execute("DELETE FROM fragmentos WHERE ruta = ?", (ruta,))
    textos: list[str] = []
    paginas: list[int | None] = []
    lineas: list[int | None] = []
    lineas_fin: list[int | None] = []
    ocrs: list[int] = []
    for pieza in piezas:
        if len(pieza) == 2:
            pagina, bloque = pieza
            linea_base, es_ocr = None, False
        else:
            pagina, bloque, linea_base, es_ocr = pieza
        bloque = re.sub(r"\r\n?", "\n", bloque or "")
        for trozo, ini, fin in chunk_text_spans(bloque):
            linea = linea_fin = None
            if linea_base is not None:
                linea = int(linea_base) + bloque.count("\n", 0, ini)
                linea_fin = int(linea_base) + bloque.count("\n", 0, max(ini, fin - 1))
            textos.append(trozo)
            paginas.append(pagina)
            lineas.append(linea)
            lineas_fin.append(linea_fin)
            ocrs.append(1 if es_ocr else 0)
    if not textos:
        return 0
    vectores = embed_texts(textos)
    filas = [
        (ruta, i, paginas[i], lineas[i], lineas_fin[i], textos[i], vectores[i].tobytes(), int(vectores.shape[1]), ocrs[i])
        for i in range(len(textos))
    ]
    con.executemany(
        "INSERT INTO fragmentos (ruta, idx, pagina, linea, linea_fin, texto, vector, dim, ocr) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        filas,
    )
    return len(textos)


def indexar_memoria(con: sqlite3.Connection | None = None) -> int:
    """Reindexa MEMORIA.md en la base de vectores."""
    propia = con is None
    con = con or _connect()
    try:
        MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not MEMORY_FILE.exists():
            MEMORY_FILE.write_text(MEMORY_HEADER, encoding="utf-8")
        texto = MEMORY_FILE.read_text(encoding="utf-8", errors="replace")
        cuerpo = texto.replace(MEMORY_HEADER, "").strip()
        piezas = [(None, cuerpo, None, False)] if cuerpo else []
        n = _guardar_fragmentos(con, MEMORY_SOURCE, piezas)
        con.execute(
            "INSERT INTO archivos (ruta, mtime, tamano, fragmentos, indexado) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(ruta) DO UPDATE SET mtime=excluded.mtime, tamano=excluded.tamano, "
            "fragmentos=excluded.fragmentos, indexado=excluded.indexado",
            (
                MEMORY_SOURCE,
                MEMORY_FILE.stat().st_mtime,
                MEMORY_FILE.stat().st_size,
                n,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        con.commit()
        try:
            generar_resumen()
        except Exception:  # noqa: BLE001
            pass
        return n
    finally:
        if propia:
            con.close()


def _iter_docs() -> list[Path]:
    if not DOCS_DIR.exists():
        return []
    salida: list[Path] = []
    for p in sorted(DOCS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part.startswith("~$") for part in p.relative_to(DOCS_DIR).parts):
            continue
        if p.suffix.lower() not in SUPPORTED_EXTS:
            continue
        salida.append(p)
    return salida


def indexar_documentos(forzar: bool = False, silencioso: bool = False) -> dict:
    """Indexa documentos nuevos o modificados. Devuelve estadísticas."""
    _check_ollama()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    con = _connect()
    stats = {
        "nuevos": 0,
        "actualizados": 0,
        "sin_cambios": 0,
        "eliminados": 0,
        "errores": [],
        "fragmentos_nuevos": 0,
        "ocr_fragmentos": 0,
        "memoria_fragmentos": 0,
        "total_archivos": 0,
        "total_fragmentos": 0,
    }
    try:
        existentes = {
            r: (m, t) for r, m, t in con.execute(
                "SELECT ruta, mtime, tamano FROM archivos WHERE ruta != ?", (MEMORY_SOURCE,)
            )
        }
        vistos: set[str] = set()
        for path in _iter_docs():
            rel = path.relative_to(DOCS_DIR).as_posix()
            st = path.stat()
            if st.st_size > MAX_FILE_MB * 1024 * 1024:
                stats["errores"].append(f"{rel}: supera {MAX_FILE_MB} MB, se omite")
                continue
            vistos.add(rel)
            prev = existentes.get(rel)
            if prev and not forzar and abs(prev[0] - st.st_mtime) < 1e-6 and prev[1] == st.st_size:
                stats["sin_cambios"] += 1
                continue
            try:
                piezas = extract_text(path)
                n = _guardar_fragmentos(con, rel, piezas)
                ahora = datetime.now().isoformat(timespec="seconds")
                con.execute(
                    "INSERT INTO archivos (ruta, mtime, tamano, fragmentos, indexado) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(ruta) DO UPDATE SET mtime=excluded.mtime, tamano=excluded.tamano, "
                    "fragmentos=excluded.fragmentos, indexado=excluded.indexado",
                    (rel, st.st_mtime, st.st_size, n, ahora),
                )
                con.commit()
                if prev:
                    stats["actualizados"] += 1
                else:
                    stats["nuevos"] += 1
                stats["fragmentos_nuevos"] += n
                ocr_archivo = con.execute(
                    "SELECT COUNT(*) FROM fragmentos WHERE ruta = ? AND ocr = 1", (rel,)
                ).fetchone()[0]
                stats["ocr_fragmentos"] += ocr_archivo
                if not silencioso:
                    extra = " (con OCR)" if ocr_archivo else ""
                    print(f"  [ok] {rel} -> {n} fragmento(s){extra}")
            except Exception as exc:  # noqa: BLE001
                stats["errores"].append(f"{rel}: {exc}")
                if not silencioso:
                    print(f"  [error] {rel}: {exc}")

        for ruta in existentes:
            if ruta not in vistos:
                con.execute("DELETE FROM fragmentos WHERE ruta = ?", (ruta,))
                con.execute("DELETE FROM archivos WHERE ruta = ?", (ruta,))
                stats["eliminados"] += 1
        con.commit()

        stats["memoria_fragmentos"] = indexar_memoria(con)
        stats["total_archivos"] = con.execute(
            "SELECT COUNT(*) FROM archivos WHERE ruta != ?", (MEMORY_SOURCE,)
        ).fetchone()[0]
        stats["total_fragmentos"] = con.execute(
            "SELECT COUNT(*) FROM fragmentos WHERE ruta != ?", (MEMORY_SOURCE,)
        ).fetchone()[0]
    finally:
        con.close()
    return stats


def formatear_stats(stats: dict) -> str:
    lineas = [
        f"Documentos indexados: {stats['total_archivos']} archivos, {stats['total_fragmentos']} fragmentos.",
        f"Esta pasada: {stats['nuevos']} nuevos, {stats['actualizados']} actualizados, "
        f"{stats['sin_cambios']} sin cambios, {stats['eliminados']} eliminados, "
        f"{stats['fragmentos_nuevos']} fragmentos nuevos.",
        f"Memoria: {stats['memoria_fragmentos']} fragmento(s).",
    ]
    if stats.get("ocr_fragmentos"):
        lineas.append(f"Fragmentos obtenidos por OCR en esta pasada: {stats['ocr_fragmentos']}.")
    if stats["errores"]:
        lineas.append("Avisos:")
        lineas.extend(f"- {e}" for e in stats["errores"])
    return "\n".join(lineas)


# --------------------------------------------------------------------------- #
# Búsqueda híbrida (semántica + FTS5/BM25)
# --------------------------------------------------------------------------- #
def _norm_token(t: str) -> str:
    t = unicodedata.normalize("NFKD", (t or "").lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _cobertura(terminos: list[str], texto: str) -> float:
    """Fraccion de terminos de la consulta presentes (como prefijo) en el fragmento."""
    if not terminos:
        return 0.0
    palabras = {_norm_token(w) for w in re.findall(r"[0-9A-Za-z_áéíóúüñÁÉÍÓÚÜÑ]+", texto or "")}
    tn = [_norm_token(t) for t in terminos]
    hits = sum(1 for t in tn if t and any(w.startswith(t) for w in palabras))
    return hits / len(tn)


def _cobertura_ruta(terminos: list[str], ruta: str) -> float:
    """Fraccion de terminos de la consulta que aparecen en el nombre/ruta del archivo.

    Si el nombre del archivo (sin extension) aparece completo en la consulta (p. ej. «LEEME.md» o
    «insurance.csv»), devuelve 1.0 para priorizar ese archivo frente a menciones genericas.
    """
    if not terminos:
        return 0.0
    tn = [_norm_token(t) for t in terminos]
    p = Path(ruta)
    tokens_stem = [w for w in re.findall(r"[a-z0-9_]{3,}", _norm_token(p.stem)) if w]
    if tokens_stem and all(any(t.startswith(tok) for t in tn) for tok in tokens_stem):
        return 1.0
    palabras = set(re.findall(r"[a-z0-9_]+", _norm_token(ruta.replace(".", " ").replace("/", " ").replace("\\", " "))))
    hits = sum(1 for t in tn if t and any(w.startswith(t) for w in palabras))
    return hits / len(tn)


def _clave_gemelo(ruta: str) -> tuple[str, str] | None:
    """Clave para agrupar gemelos del mismo documento (guia.md / guia.pdf / guia.docx)."""
    p = Path(ruta)
    if p.suffix.lower() not in TWIN_EXTS:
        return None
    return (str(p.parent).lower(), p.stem.lower())


def _penalizar_corto(score: float, texto: str) -> float:
    """Resta una penalizacion fija a fragmentos con poco texto util (portadas, titulos sueltos)."""
    if len(" ".join((texto or "").split())) < MIN_CHARS_UTIL:
        return score - PENALIZA_CORTO
    return score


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


def _rerank_probs(consulta: str, textos: list[str]) -> list[float] | None:
    """Puntuaciones (0..1) del cross-encoder local en CPU. None si no esta disponible."""
    if os.environ.get("RAG_SIN_RERANK") == "1":
        return None
    if not textos:
        return []
    if RERANK_CACHE.get("fail"):
        return None
    try:
        import torch
        if RERANK_CACHE.get("model") is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(RERANK_MODEL, local_files_only=True)
            mod = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, local_files_only=True)
            mod.eval()
            try:
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
            except Exception:  # noqa: BLE001
                pass
            RERANK_CACHE["tok"] = tok
            RERANK_CACHE["model"] = mod
        tok = RERANK_CACHE["tok"]
        mod = RERANK_CACHE["model"]
        with torch.no_grad():
            enc = tok([consulta] * len(textos), textos, padding=True, truncation=True, max_length=384, return_tensors="pt")
            logits = mod(**enc).logits.view(-1).float()
            return torch.sigmoid(logits).tolist()
    except Exception:  # noqa: BLE001
        RERANK_CACHE["fail"] = True
        return None


def buscar(
    consulta: str,
    k: int = 5,
    ambito: str = "documentos",
    umbral: float | None = None,
    usar_lexica: bool = True,
    usar_rerank: bool = True,
) -> list[dict]:
    """Búsqueda híbrida: embeddings + FTS5/BM25 reordenada con un cross-encoder local (CPU).

    ambito: 'documentos' | 'memoria' | 'todo'.
    umbral: puntuación mínima (por defecto 0.40 con reranker, 0.47 sin él; 0 desactiva el filtro).
    """
    consulta = (consulta or "").strip()
    if not consulta:
        return []
    _check_ollama()
    k = max(1, min(int(k or 5), 15))
    limite = UMBRAL_RELEVANCIA if umbral is None else float(umbral)
    con = _connect()
    try:
        if ambito == "memoria":
            where, params = "ruta = ?", (MEMORY_SOURCE,)
        elif ambito == "todo":
            where, params = "1=1", ()
        else:
            where, params = "ruta != ?", (MEMORY_SOURCE,)
        filas = con.execute(
            f"SELECT id, ruta, idx, pagina, linea, linea_fin, texto, vector, dim, ocr FROM fragmentos WHERE {where}",
            params,
        ).fetchall()
        if not filas:
            return []
        fts_rank: dict[int, float] = {}
        terminos = _terminos_fts(consulta) if usar_lexica else []
        if terminos:
            fq = " OR ".join(f'"{t}"*' for t in terminos)
            if ambito == "memoria":
                fsql, fparams = "ruta = ?", (MEMORY_SOURCE,)
            elif ambito == "todo":
                fsql, fparams = "", ()
            else:
                fsql, fparams = "ruta != ?", (MEMORY_SOURCE,)
            sql = "SELECT rowid, bm25(fragmentos_fts) FROM fragmentos_fts WHERE fragmentos_fts MATCH ?"
            if fsql:
                sql += " AND " + fsql
            sql += " ORDER BY bm25(fragmentos_fts) LIMIT 200"
            try:
                fts_rows = con.execute(sql, (fq, *fparams)).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            if fts_rows:
                permitidos = {int(f[0]) for f in filas}
                textos_por_id = {int(f[0]): f[6] for f in filas}
                validos = [(int(rid), float(r)) for rid, r in fts_rows if int(rid) in permitidos]
                if validos:
                    mejor = min(r for _rid, r in validos)  # bm25 mas negativo = mejor
                    for rid, r in validos:
                        ratio = ((-r) / (-mejor)) if mejor < 0 else 1.0
                        # solo cuenta como refuerzo si el fragmento cubre varios terminos relevantes
                        fts_rank[rid] = ratio * _cobertura(terminos, textos_por_id.get(rid, ""))
    finally:
        con.close()

    q = embed_texts([consulta])[0]
    d = q.shape[0]
    matriz = np.zeros((len(filas), d), dtype=np.float32)
    for i, f in enumerate(filas):
        v = np.frombuffer(f[7], dtype=np.float32, count=f[8])
        matriz[i, : min(f[8], d)] = v[: min(f[8], d)]
    sem = (matriz @ q).astype(np.float32)
    id_pos = {int(f[0]): i for i, f in enumerate(filas)}
    lex = np.zeros(len(filas), dtype=np.float32)
    for rid, lx in fts_rank.items():
        pos = id_pos.get(rid)
        if pos is not None:
            lex[pos] = lx
    # refuerzo si la consulta nombra el archivo (p. ej. «LEEME.md»)
    for i, f in enumerate(filas):
        cov_ruta = _cobertura_ruta(terminos, str(f[1]))
        if cov_ruta > lex[i]:
            lex[i] = cov_ruta
    hibrido = (sem + LEX_PESO * lex).astype(np.float32)
    pool = np.argsort(-hibrido)[: min(len(filas), max(k * 4, 12))]
    probs = None
    if usar_rerank and len(pool) > 0:
        probs = _rerank_probs(consulta, [str(filas[int(j)][6]) for j in pool])
    resultados: list[dict] = []
    if probs is not None and len(probs) == len(pool):
        combinado = (1.0 - RERANK_PESO) * hibrido[pool] + RERANK_PESO * np.asarray(probs, dtype=np.float32)
        limite_def = UMBRAL_RERANK if umbral is None else float(umbral)
        ajustado = np.array(
            [_penalizar_corto(float(combinado[i]), str(filas[int(pool[i])][6])) for i in range(len(pool))],
            dtype=np.float32,
        )
        preferido: dict[tuple[str, str], str] = {}
        for o in np.argsort(-ajustado):
            o = int(o)
            score = float(ajustado[o])
            if score < limite_def:
                continue
            j = int(pool[o])
            _id, ruta, idx, pagina, linea, linea_fin, texto, _v, _d, ocr = filas[j]
            clave = _clave_gemelo(ruta)
            if clave is not None:
                otra = preferido.get(clave)
                if otra is not None and otra != ruta:
                    continue  # no mezclar gemelos md/pdf/docx del mismo documento
                preferido[clave] = ruta
            resultados.append(
                {
                    "ruta": ruta,
                    "fragmento": int(idx),
                    "pagina": pagina,
                    "linea": linea,
                    "linea_fin": linea_fin,
                    "ocr": bool(ocr),
                    "score": score,
                    "score_sem": float(sem[j]),
                    "score_lex": float(lex[j]),
                    "score_rerank": float(probs[o]),
                    "texto": texto,
                }
            )
            if len(resultados) >= k:
                break
        return resultados
    limite_def = UMBRAL_RELEVANCIA if umbral is None else float(umbral)
    preferido_sin: dict[tuple[str, str], str] = {}
    cand = [int(x) for x in np.argsort(-hibrido)[: max(k * 3, k)]]
    ajustado_sin = {j: _penalizar_corto(float(hibrido[j]), str(filas[j][6])) for j in cand}
    for j in sorted(cand, key=lambda z: -ajustado_sin[z]):
        score = float(ajustado_sin[j])
        if score < limite_def:
            continue
        _id, ruta, idx, pagina, linea, linea_fin, texto, _v, _d, ocr = filas[j]
        clave = _clave_gemelo(ruta)
        if clave is not None:
            otra = preferido_sin.get(clave)
            if otra is not None and otra != ruta:
                continue
            preferido_sin[clave] = ruta
        resultados.append(
            {
                "ruta": ruta,
                "fragmento": int(idx),
                "pagina": pagina,
                "linea": linea,
                "linea_fin": linea_fin,
                "ocr": bool(ocr),
                "score": score,
                "score_sem": float(sem[j]),
                "score_lex": float(lex[j]),
                "score_rerank": None,
                "texto": texto,
            }
        )
        if len(resultados) >= k:
            break
    return resultados


def formatear_resultados(resultados: list[dict], max_chars: int = 900) -> str:
    if not resultados:
        return "(sin resultados)"
    partes: list[str] = []
    for i, r in enumerate(resultados, start=1):
        origen = r["ruta"]
        refs: list[str] = []
        if r.get("pagina"):
            refs.append(f"pág. {r['pagina']}")
        elif r.get("linea"):
            lf = r.get("linea_fin")
            refs.append(f"líneas {r['linea']}–{lf}" if lf and lf > r["linea"] else f"línea {r['linea']}")
        if r.get("ocr"):
            refs.append("OCR")
        if refs:
            origen += f" ({', '.join(refs)})"
        texto = re.sub(r"\s+", " ", r["texto"]).strip()
        if len(texto) > max_chars:
            texto = texto[:max_chars].rstrip() + "…"
        partes.append(f"[{i}] {origen} · relevancia {r['score']:.2f}\n{texto}")
    return "\n\n".join(partes)


# --------------------------------------------------------------------------- #
# Memoria persistente
# --------------------------------------------------------------------------- #
def _leer_entradas_memoria(texto: str | None = None) -> list[dict]:
    if texto is None:
        if not MEMORY_FILE.exists():
            return []
        texto = MEMORY_FILE.read_text(encoding="utf-8", errors="replace")
    cuerpo = texto.replace(MEMORY_HEADER, "").strip()
    entradas: list[dict] = []
    actual: dict | None = None
    for linea in cuerpo.splitlines():
        m = re.match(r"^- \[([^\]]+)\]\s*(?:\(([^)]+)\))?\s*(.*)$", linea)
        if m:
            if actual:
                entradas.append(actual)
            actual = {"fecha": m.group(1).strip(), "etiqueta": (m.group(2) or "general").strip(), "texto": m.group(3).strip()}
        elif linea.strip() and actual is not None:
            actual["texto"] = (actual["texto"] + " " + linea.strip()).strip()
    if actual:
        entradas.append(actual)
    return entradas


def _recortar(texto: str, maximo: int = 240) -> str:
    texto = re.sub(r"\s+", " ", texto).strip()
    if len(texto) <= maximo:
        return texto
    corte = texto.rfind(" ", 0, maximo - 1)
    if corte < maximo // 2:
        corte = maximo - 1
    return texto[:corte].rstrip(" ,;.") + "…"


def generar_resumen(max_chars: int = 2000) -> str:
    """Genera memoria/RESUMEN.md: vista compacta para cargar en cada prompt.

    El detalle completo sigue en MEMORIA.md y se consulta con buscar_memoria / leer_memoria.
    """
    entradas = _leer_entradas_memoria()
    cabecera = (
        "# Memoria resumida (automática)\n\n"
        "> Vista compacta para el prompt. El detalle completo está en MEMORIA.md y se consulta con "
        "buscar_memoria o leer_memoria. Regenerada por rag.py.\n\n"
    )
    if not entradas:
        contenido = cabecera + "(Sin entradas de memoria todavía.)\n"
    else:
        grupos: dict[str, list[dict]] = {}
        for e in entradas:
            grupos.setdefault(e["etiqueta"].lower(), []).append(e)
        orden_tags = sorted(grupos, key=lambda t: (0 if t in ("preferencia", "preferencias") else 1, t))
        lineas: list[str] = []
        usadas = 0
        restantes = 0
        for tag in orden_tags:
            items = grupos[tag]
            if tag in ("preferencia", "preferencias", "personal"):
                elegidos = items[-4:]
            else:
                elegidos = items[-4:]
                restantes += max(0, len(items) - len(elegidos))
            for e in elegidos:
                linea = f"- ({tag}) {_recortar(e['texto'], 210)}"
                if usadas + len(linea) + 1 > max_chars - 80:
                    restantes += 1
                    continue
                lineas.append(linea)
                usadas += len(linea) + 1
        if restantes:
            lineas.append(f"- (+{restantes} entradas más; usa buscar_memoria o leer_memoria)")
        contenido = cabecera + "\n".join(lineas) + "\n"
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    (MEM_DIR / "RESUMEN.md").write_text(contenido, encoding="utf-8")
    return contenido


def leer_memoria() -> str:
    if not MEMORY_FILE.exists():
        return ""
    return MEMORY_FILE.read_text(encoding="utf-8", errors="replace").replace(MEMORY_HEADER, "").strip()


def guardar_memoria(texto: str, etiqueta: str = "") -> str:
    texto = (texto or "").strip()
    if not texto:
        return "No se guardó nada: el texto estaba vacío."
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text(MEMORY_HEADER, encoding="utf-8")
    sello = datetime.now().strftime("%Y-%m-%d %H:%M")
    etiqueta = (etiqueta or "").strip()
    prefijo = f"[{sello}]" + (f" ({etiqueta})" if etiqueta else "")
    lineas = texto.splitlines() or [texto]
    entrada = f"- {prefijo} {lineas[0].strip()}"
    for extra in lineas[1:]:
        if extra.strip():
            entrada += f"\n  {extra.strip()}"
    actual = MEMORY_FILE.read_text(encoding="utf-8", errors="replace").rstrip()
    if entrada.strip() in actual:
        return "Ese dato ya estaba guardado en la memoria; no se duplicó."
    MEMORY_FILE.write_text(actual + "\n" + entrada + "\n", encoding="utf-8")
    _check_ollama()
    indexar_memoria()
    return f"Guardado en memoria ({sello}): {texto}"


def estado() -> dict:
    con = _connect()
    try:
        archivos = [
            {"ruta": r, "fragmentos": n, "indexado": f}
            for r, n, f in con.execute(
                "SELECT ruta, fragmentos, indexado FROM archivos ORDER BY ruta"
            )
        ]
        total_frag = con.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0]
        total_ocr = con.execute("SELECT COUNT(*) FROM fragmentos WHERE ocr = 1").fetchone()[0]
        total_fts = con.execute("SELECT COUNT(*) FROM fragmentos_fts").fetchone()[0]
    finally:
        con.close()
    return {
        "ollama": OLLAMA_URL,
        "modelo_embeddings": EMBED_MODEL,
        "db": str(DB_PATH),
        "db_bytes": DB_PATH.stat().st_size if DB_PATH.exists() else 0,
        "archivos": archivos,
        "total_fragmentos": total_frag,
        "total_ocr": total_ocr,
        "total_fts": total_fts,
        "ocr_disponible": _tesseract_exe() is not None,
    }


def formatear_estado(e: dict) -> str:
    lineas = [
        f"Base: {e['db']} ({e['db_bytes'] / 1024:.0f} KB) · {e['total_fragmentos']} fragmentos · embeddings: {e['modelo_embeddings']}",
        f"Índice léxico (FTS5): {e.get('total_fts', 0)} fragmentos · OCR: {e.get('total_ocr', 0)} fragmentos · "
        f"Tesseract: {'disponible' if e.get('ocr_disponible') else 'NO disponible'}",
    ]
    if not e["archivos"]:
        lineas.append("Todavía no hay nada indexado. Copia documentos a la carpeta 'documentos' y ejecuta /indexar.")
    for a in e["archivos"]:
        lineas.append(f"- {a['ruta']}: {a['fragmentos']} fragmento(s), indexado {a['indexado']}")
    return "\n".join(lineas)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG local de IA Local (documentos + memoria)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("indexar", help="Indexa documentos nuevos o modificados")
    p_idx.add_argument("--forzar", action="store_true", help="Reindexa todo aunque no haya cambios")

    p_bus = sub.add_parser("buscar", help="Búsqueda híbrida (semántica + FTS5/BM25)")
    p_bus.add_argument("consulta")
    p_bus.add_argument("-k", type=int, default=5)
    p_bus.add_argument("--ambito", choices=["documentos", "memoria", "todo"], default="documentos")
    p_bus.add_argument("--umbral", type=float, default=None, help="Puntuación mínima (0 desactiva el filtro)")

    sub.add_parser("estado", help="Muestra el estado del índice")
    sub.add_parser("resumen", help="Regenera y muestra memoria/RESUMEN.md")

    args = parser.parse_args(argv)
    t0 = time.time()
    try:
        if args.cmd == "indexar":
            print(f"Indexando {DOCS_DIR} ...")
            stats = indexar_documentos(forzar=args.forzar)
            print(formatear_stats(stats))
            print(f"Listo en {time.time() - t0:.1f}s")
        elif args.cmd == "buscar":
            res = buscar(args.consulta, k=args.k, ambito=args.ambito, umbral=args.umbral)
            print(formatear_resultados(res))
        elif args.cmd == "estado":
            print(formatear_estado(estado()))
        elif args.cmd == "resumen":
            print(generar_resumen())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
