# IA Local

Sistema de **IA local y offline para Windows** que combina Ollama con OpenCode y un servidor MCP propio. Incluye RAG documental con OCR y citas, memoria persistente, índice semántico de código, voz local y scripts de ajuste fino (QLoRA/ORPO) para modelos pequeños como Qwen3.5-4B.

Este repositorio contiene **solo código y documentación**: no incluye documentos personales, memoria, revisiones, bases vectoriales, adaptadores ni pesos de modelos.

## Componentes

- **`herramientas/rag.py`**: RAG híbrido sobre documentos locales (embeddings `qwen3-embedding:0.6b` + FTS5/BM25 + re-ranking cross-encoder local + OCR con Tesseract). Soporta PDF, DOCX (incluido OCR de imágenes internas cuando hay poco texto), XLSX, PPTX, Markdown, texto, HTML e imágenes; devuelve citas con archivo y página/línea.
- **`herramientas/servidor_mcp.py`**: servidor MCP para OpenCode con herramientas de documentos, memoria, código y proyectos, además de un guardrail anti-bucles de llamadas repetidas.
- **`herramientas/codigo.py` y `simbolos.py`**: índice semántico + FTS5 del código de tus repositorios y búsqueda exacta de símbolos (`archivo:línea`). Permite añadir repositorios externos de solo consulta (por ejemplo Flask/Express con licencia permisiva).
- **`herramientas/voz.py`, `tts_windows.ps1` y `voz_atajo.ps1`**: chat de voz offline (faster-whisper en CPU + agente + voz SAPI de Windows) con push-to-talk global `Ctrl+Alt+V`.
- **`opencode/plugins/ia-guardrails/`**: plugin de OpenCode con guardrails de shell para el agente local y filtro de enlaces no verificados para el agente personal.
- **`opencode/commands/`**: comandos `/recuerda`, `/indexar` y `/corrige`.
- **`qlora/`**: scripts de entrenamiento QLoRA, ORPO, fusión de adaptadores, evaluación y generación de datasets (los datos y adaptadores no se incluyen).
- **`herramientas/evaluar_*.py`**: suites de evaluación reproducibles: estilo/código, evaluación ciega, tool calling, RAG con agente, holdout de repositorios y calibración del RAG.

## Requisitos

- Windows 11 + PowerShell.
- Python 3.11 (probado en 3.11; otros 3.10+ pueden funcionar).
- Ollama con un modelo de chat (por ejemplo `qwen3.5-4b-personal:latest` o `mimo-v2.6:9b`) y el modelo de embeddings `qwen3-embedding:0.6b`.
- OpenCode 2.x con soporte MCP (la configuración de ejemplo está en `config/opencode.example.json`).
- OCR opcional: Tesseract 5.x con datos de idioma `spa` y `eng`.
- Voz opcional: dependencias de `requirements-voz.txt` y una voz SAPI en español instalada en Windows.
- Entrenamiento opcional: dependencias de `requirements-qlora.txt` y GPU NVIDIA con CUDA (los scripts están pensados para 8 GB de VRAM o más).

## Instalación rápida

```powershell
git clone https://github.com/Gael1435/ia-local.git
cd ia-local

# Dependencias básicas
python -m pip install -r requirements.txt
# Opcional: voz / entrenamiento
# python -m pip install -r requirements-voz.txt
# python -m pip install -r requirements-qlora.txt

# Modelos en Ollama
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5-4b-personal:latest   # o el modelo de chat que prefieras
```

Crea la estructura de datos (todo queda fuera de Git):

```powershell
$base = Join-Path $env:USERPROFILE 'IA-Local'
New-Item -ItemType Directory -Force -Path "$base\documentos", "$base\memoria", "$base\proyectos", "$base\revisiones", "$base\logs" | Out-Null
# Copia tus apuntes/PDFs a "$base\documentos"
```

### Configuración portable

Los scripts usan `herramientas/config_ia.py` y estas variables de entorno (todas opcionales):

| Variable | Uso | Valor por defecto |
|---|---|---|
| `IA_LOCAL_HOME` | Raíz de datos (`documentos/`, `memoria/`, `proyectos/`, `revisiones/`) | `%USERPROFILE%\IA-Local` |
| `IA_LOCAL_QLORA` | Carpeta de trabajo de QLoRA (datos, salida, modelos base) | `%USERPROFILE%\IA-Local\qlora` |
| `IA_LOCAL_REPOS` | Clones de tus repositorios para indexar | `%USERPROFILE%\IA-Local-repos` |
| `IA_LOCAL_REPOS_EXTERNOS` | Repositorios externos de solo consulta | `%USERPROFILE%\IA-Local-repos-externos` |
| `IA_LOCAL_LOGS` | Carpeta de logs | `%USERPROFILE%\IA-Local\logs` |
| `IA_LOCAL_PYTHON` | Intérprete de Python para los scripts `.ps1` (opcional) | `python` en `PATH` |

> Si clonas el repositorio en `%USERPROFILE%\IA-Local` y creas dentro `documentos/`, `memoria/`, `proyectos/` y `revisiones/`, todo funciona sin configurar variables.

### Configurar OpenCode

1. Copia `config/opencode.example.json` y adáptalo (rutas `TU_USUARIO` y modelo de chat):
   - Puedes colocarlo como `%USERPROFILE%\.config\opencode\opencode.json` o como `opencode.json` en tu carpeta `IA-Local`.
   - El servidor MCP `ia-local` debe apuntar a `herramientas\servidor_mcp.py`.
2. Copia `opencode\plugins\ia-guardrails` y `opencode\commands` a `%USERPROFILE%\.config\opencode\`.
3. Crea `perfil.md` y `memoria\MEMORIA.md` (si no existen, se crean plantillas al indexar) y añade tus preferencias.

### Indexar y usar

```powershell
# Documentos y memoria (Tesseract opcional para OCR)
python herramientas\rag.py indexar

# Código de tus repositorios y símbolos
python herramientas\codigo.py indexar --gpu
python herramientas\simbolos.py indexar

# Estado de los índices
python herramientas\rag.py estado
python herramientas\codigo.py estado

# Voz local
python herramientas\voz.py --texto "Hola, ¿qué tienes en mis documentos?"
python herramientas\voz.py --probar
```

Para conversar con el agente personal dentro de OpenCode, selecciona el agente `personal` configurado en `opencode.json`. El plugin `ia-guardrails` limita las herramientas disponibles y protege las llamadas sensibles.

## Entrenamiento y evaluación

- Los scripts de `qlora/` implementan un pipeline QLoRA/ORPO ligero para GPUs de 8 GB. Los datasets, adaptadores y modelos no se publican; tendrás que preparar los tuyos y ajustar las rutas con `IA_LOCAL_QLORA`.
- Las suites de `herramientas/evaluar_*.py` son evaluadores de referencia. Algunos usan ejemplos o nombres de repositorios concretos como datos de prueba: adáptalos a tus proyectos antes de usarlos como benchmark propio.
- Los scripts que usan repositorios externos (`IA_LOCAL_REPOS_EXTERNOS`) permiten indexar repositorios públicos de solo consulta para RAG. Respeta siempre sus licencias.

## Notas de privacidad y seguridad

- **Nunca subas** a un repositorio público tus documentos, memoria, perfiles, bases `.sqlite`, logs de conversaciones, tokens ni credenciales.
- El plugin `ia-guardrails` es una capa de defensa adicional, no una sandbox. Revisa los permisos antes de habilitar shell en un agente local.
- Verifica las licencias de los modelos, dependencias y repositorios externos que uses.

## Licencia

MIT. Consulta `LICENSE`.
