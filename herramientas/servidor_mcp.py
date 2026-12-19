#!/usr/bin/env python3
"""Servidor MCP de IA Local (documentos + memoria persistente) por stdio.

Herramientas que expone a OpenCode:
  - buscar_documentos(consulta, cantidad)
  - reindexar_documentos(forzar)
  - estado_documentos()
  - leer_memoria()
  - buscar_memoria(consulta, cantidad)
  - guardar_memoria(texto, etiqueta)

Requiere:  pip install mcp requests numpy pypdf python-docx openpyxl
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rag  # noqa: E402
import codigo  # noqa: E402
import simbolos  # noqa: E402
import pruebas_repo  # noqa: E402
import aprendizaje  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402

CATALOGO = Path(r"C:\Users\gaele\IA-Local\proyectos\CATALOGO.md")
_ULTIMAS_LLAMADAS: dict[tuple, tuple[int, float]] = {}


def _bucle_detectado(nombre: str, *args) -> bool:
    """Evita que el modelo repita la misma herramienta con los mismos argumentos en bucle."""
    clave = (nombre,) + tuple(str(a) for a in args)
    ahora = time.monotonic()
    for k, (_c, ts) in list(_ULTIMAS_LLAMADAS.items()):
        if ahora - ts > 25.0:
            del _ULTIMAS_LLAMADAS[k]
    prev = _ULTIMAS_LLAMADAS.get(clave)
    cuenta = (prev[0] + 1) if prev else 1
    _ULTIMAS_LLAMADAS[clave] = (cuenta, ahora)
    return cuenta > 1


_MSG_BUCLE = ("Ya llamaste a esta herramienta con los mismos argumentos hace unos segundos. "
              "No la repitas: responde con la información que ya tienes y termina.")

mcp = MCPServer(
    "ia-local",
    instructions=(
        "Herramientas locales de IA Local: búsqueda híbrida (significado + palabras exactas) en los documentos "
        "del usuario (carpeta 'documentos', con OCR para PDFs escaneados e imágenes) y memoria persistente (MEMORIA.md). "
        "Cita siempre archivo y página o línea. Todo funciona offline."
    ),
)


@mcp.tool()
def buscar_documentos(consulta: str, cantidad: int = 5) -> str:
    """Busca en los documentos locales del usuario (PDF, DOCX, XLSX, TXT, MD, imagenes, codigo...).

    Busqueda hibrida (significado + palabras exactas con FTS5/BM25) y OCR para PDFs escaneados e imagenes.
    Devuelve hasta 'cantidad' fragmentos con archivo, pagina o linea, marca OCR y relevancia.
    Cita siempre el nombre exacto del archivo tal como lo devuelve la herramienta (aunque la pregunta ya lo
    mencione) y su pagina ('archivo, pag. N') o lineas ('archivo, linea N'); no inventes enlaces ni URLs.
    Si no hay resultados, prueba a reformular con sinonimos (maximo una vez).
    """
    if _bucle_detectado("buscar_documentos", consulta, cantidad):
        return _MSG_BUCLE
    try:
        res = rag.buscar(consulta, k=cantidad, ambito="documentos")
    except Exception as exc:  # noqa: BLE001
        return f"Error al buscar en documentos: {exc}"
    if not res:
        est = rag.estado()
        hay_docs = any(a["ruta"] != rag.MEMORY_SOURCE and a["fragmentos"] > 0 for a in est["archivos"])
        if not hay_docs:
            return (
                "No hay documentos indexados todavía. Pide al usuario que copie archivos a "
                f"{rag.DOCS_DIR} y usa reindexar_documentos."
            )
        return (
            "Sin resultados relevantes. No repitas la búsqueda ni pruebes más sinónimos: "
            "responde al usuario que no aparece en sus documentos y termina "
            "(solo si faltan archivos, sugiere añadirlos y usar reindexar_documentos)."
        )
    return (
        "Fragmentos encontrados. Cita como Fuente: archivo, pág. N (o línea N); no inventes URLs:\n\n"
        + rag.formatear_resultados(res)
    )


@mcp.tool()
def reindexar_documentos(forzar: bool = False) -> str:
    """Indexa los documentos nuevos o modificados en la carpeta 'documentos' (y la memoria).

    Úsala cuando el usuario haya añadido o cambiado archivos, o si las búsquedas no encuentran
    documentos que deberían estar. Con forzar=True reindexa todo aunque no haya cambios.
    """
    try:
        stats = rag.indexar_documentos(forzar=forzar, silencioso=True)
    except Exception as exc:  # noqa: BLE001
        return f"Error al indexar: {exc}"
    return rag.formatear_stats(stats)


@mcp.tool()
def estado_documentos() -> str:
    """Muestra qué archivos hay indexados, cuántos fragmentos y cuándo se indexaron."""
    try:
        return rag.formatear_estado(rag.estado())
    except Exception as exc:  # noqa: BLE001
        return f"Error al consultar el estado: {exc}"


@mcp.tool()
def leer_memoria() -> str:
    """Devuelve todo el contenido de la memoria persistente del usuario (MEMORIA.md)."""
    if _bucle_detectado("leer_memoria"):
        return _MSG_BUCLE
    try:
        texto = rag.leer_memoria()
    except Exception as exc:  # noqa: BLE001
        return f"Error al leer la memoria: {exc}"
    return texto or "(La memoria persistente está vacía todavía.)"


@mcp.tool()
def buscar_memoria(consulta: str, cantidad: int = 5) -> str:
    """Busca en la memoria persistente del usuario (preferencias, datos, decisiones).

    Usa busqueda hibrida (significado + palabras exactas). Usala al empezar una tarea si necesitas
    recordar algo del usuario sin cargar toda la memoria.
    """
    if _bucle_detectado("buscar_memoria", consulta, cantidad):
        return _MSG_BUCLE
    try:
        res = rag.buscar(consulta, k=cantidad, ambito="memoria")
    except Exception as exc:  # noqa: BLE001
        return f"Error al buscar en la memoria: {exc}"
    if not res:
        return "No encontré nada suficientemente relevante en la memoria. Puedes usar leer_memoria para verla completa."
    return rag.formatear_resultados(res)


@mcp.tool()
def guardar_memoria(texto: str, etiqueta: str = "") -> str:
    """Guarda un dato importante en la memoria persistente del usuario (sobrevive a nuevas sesiones).

    Úsala cuando el usuario diga 'recuerda que...', 'ten en cuenta que...', o exprese preferencias,
    datos personales, decisiones o correcciones que convenga conservar. 'etiqueta' es opcional
    (ej.: 'preferencia', 'proyecto', 'personal').
    """
    try:
        return rag.guardar_memoria(texto, etiqueta)
    except Exception as exc:  # noqa: BLE001
        return f"Error al guardar en memoria: {exc}"


@mcp.tool()
def listar_proyectos() -> str:
    """Devuelve el catalogo de repositorios del usuario (nombre, ruta local, rama, ultimo commit, lenguajes,
    manifiestos, tests y README). Los clones de GitHub estan en C:\\AI\\repos\\Gael1435 y las copias locales
    de trabajo en C:\\dev\\alpha-killer y C:\\Users\\gaele\\OneDrive\\Desktop\\gestor_tareas_local.

    Usela al empezar cualquier tarea sobre el codigo del usuario para saber que repos hay y donde estan.
    """
    try:
        if not CATALOGO.exists():
            return "No existe el catalogo de proyectos todavia (ejecuta analizar_repos.py)."
        texto = CATALOGO.read_text(encoding="utf-8", errors="replace")
        lineas = texto.splitlines()
        # cabecera + indice de la tabla + secciones (sin READMEs completos) para que quepa en contexto
        salida, en_bloque = [], False
        for l in lineas:
            if l.startswith("```"):
                en_bloque = not en_bloque
                continue
            if en_bloque:
                continue
            salida.append(l)
        limpio = "\n".join(salida).strip()
        if len(limpio) > 14000:
            limpio = limpio[:14000] + "\n…(catalogo truncado; lee el archivo CATALOGO.md completo si necesitas mas)"
        return limpio
    except Exception as exc:  # noqa: BLE001
        return f"Error al leer el catalogo: {exc}"


@mcp.tool()
def buscar_codigo(consulta: str, repo: str = "", cantidad: int = 6) -> str:
    """Busca semanticamente en el CODIGO de los repositorios del usuario (local + clones de GitHub).

    Devuelve fragmentos con repositorio, archivo y lineas. Usala para localizar donde esta algo en el
    codigo (funciones, validaciones, rutas, estilos, patrones) cuando no sepas el nombre exacto.
    Los rangos de lineas son bloques aproximados (no siempre la linea de definicion). Para un identificador
    exacto (nombre de funcion/metodo/clase) o su linea, llama primero a buscar_simbolos, que devuelve
    archivo:linea exacta. 'repo' opcional filtra por nombre de repositorio (ej.: "alpha-killer",
    "externo-flask", "externo-express"). Los repos externos son de solo consulta (licencias permisivas).
    """
    if _bucle_detectado("buscar_codigo", consulta, repo, cantidad):
        return _MSG_BUCLE
    try:
        res = codigo.buscar(consulta, k=cantidad, repo=repo or None)
    except Exception as exc:  # noqa: BLE001
        return f"Error al buscar en el codigo: {exc}"
    if not res:
        return ("Sin resultados. Si el indice esta vacio usa reindexar_codigo; si buscas un identificador exacto "
                "prueba con grep/glob sobre C:\\AI\\repos\\Gael1435 o la carpeta local del repo.")
    return ("Fragmentos de codigo encontrados (cita repo/archivo y lineas):\n\n" + codigo.formatear_resultados(res))


@mcp.tool()
def estado_codigo() -> str:
    """Muestra cuantos archivos y fragmentos hay indexados por repositorio en el indice de codigo."""
    try:
        return codigo.formatear_estado(codigo.estado())
    except Exception as exc:  # noqa: BLE001
        return f"Error al consultar el estado del codigo: {exc}"


@mcp.tool()
def reindexar_codigo(forzar: bool = False) -> str:
    """Indexa archivos nuevos o modificados de los repositorios en el indice de codigo (en CPU).

    Usela si el usuario ha cambiado codigo o hay repos nuevos que no aparecen en buscar_codigo.
    Con forzar=True reindexa todo (lento). Para indexados masivos grandes es mejor ejecutar por terminal:
    python C:\\Users\\gaele\\IA-Local\\herramientas\\codigo.py indexar --gpu --batch 8
    """
    try:
        st = codigo.indexar(forzar=forzar, usar_gpu=False, silencioso=True)
        return (f"Indice de codigo actualizado en {st['segundos']}s: nuevos {st['archivos_nuevos']}, actualizados "
                f"{st['archivos_actualizados']}, sin cambios {st['sin_cambios']}, eliminados {st['eliminados']}, "
                f"chunks nuevos {st['chunks']}" + (f", errores {len(st['errores'])}" if st["errores"] else ""))
    except Exception as exc:  # noqa: BLE001
        return f"Error al reindexar codigo: {exc}"


@mcp.tool()
def mapa_repo(repo: str, limite: int = 80) -> str:
    """Mapa de simbolos de un repositorio (clases, interfaces, funciones y metodos por archivo, con lineas).

    Usela al empezar a explorar un repo para ver su estructura sin leer todos los archivos.
    Ej.: mapa_repo("alpha-killer", 60). Para buscar un simbolo concreto usa buscar_simbolos.
    """
    try:
        return simbolos.mapa(repo, limite)
    except Exception as exc:  # noqa: BLE001
        return f"Error al generar el mapa: {exc}"


@mcp.tool()
def buscar_simbolos(patron: str, repo: str = "", limite: int = 25) -> str:
    """Busca funciones, clases, metodos o interfaces cuyo nombre contenga 'patron' (en todos los repos o en uno).

    Devuelve la ubicacion exacta 'archivo:linea' de cada simbolo. Usala para preguntas del tipo
    'en que linea esta definida...' o para citar lineas exactas de funciones, metodos y clases.
    Ej.: buscar_simbolos("checkRateLimit", "tiendita-pos").
    """
    if _bucle_detectado("buscar_simbolos", patron, repo, limite):
        return _MSG_BUCLE
    try:
        return simbolos.formatear_busqueda(simbolos.buscar_simbolos(patron, repo, limite))
    except Exception as exc:  # noqa: BLE001
        return f"Error al buscar simbolos: {exc}"


@mcp.tool()
def probar_repo(repo: str, comando: str = "") -> str:
    """Ejecuta las pruebas automatizadas configuradas de un repositorio y devuelve un resumen.

    Repos configurados: alpha-killer (phpunit backend + tsc frontend), gestor_tareas_local (flutter test),
    tiendita-pos (npm test), vigia-bursatil (unittest). 'comando' opcional filtra por nombre
    (ej.: "phpunit", "tsc", "unittest"). Usela antes y despues de modificar codigo.
    """
    try:
        res = pruebas_repo.probar(repo, comando)
        return pruebas_repo.formatear(res)
    except Exception as exc:  # noqa: BLE001
        return f"Error al ejecutar pruebas: {exc}"


@mcp.tool()
def guardar_leccion(regla: str, categoria: str = "general") -> str:
    """Guarda una leccion breve (regla general y accionable) que se aplicara desde ya en cada conversacion.

    Usela cuando el usuario corrija un comportamiento o ensene una preferencia (o el comando /corrige).
    Escribe una o dos frases concretas, sin secretos. Queda en memoria/lecciones.md y se carga siempre.
    """
    try:
        return aprendizaje.guardar_leccion(regla, categoria)
    except Exception as exc:  # noqa: BLE001
        return f"Error al guardar la leccion: {exc}"


@mcp.tool()
def guardar_correccion(prompt: str, respuesta_ideal: str, categoria: str = "correccion") -> str:
    """Guarda un par pregunta -> respuesta ideal para el proximo reentrenamiento del modelo personal.

    Usela cuando el usuario diga como deberia haber sido una respuesta (ejemplo de correccion).
    No guardes secretos. Se apunta en C:\\AI\\qlora\\datos\\nuevos.jsonl (junto con el comando /corrige).
    """
    try:
        return aprendizaje.guardar_correccion(prompt, respuesta_ideal, categoria)
    except Exception as exc:  # noqa: BLE001
        return f"Error al guardar la correccion: {exc}"


@mcp.tool()
def listar_lecciones() -> str:
    """Devuelve todas las lecciones aprendidas guardadas (memoria/lecciones.md)."""
    try:
        return aprendizaje.listar()
    except Exception as exc:  # noqa: BLE001
        return f"Error al leer las lecciones: {exc}"


if __name__ == "__main__":
    mcp.run()
