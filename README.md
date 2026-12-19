# IA Local

Asistente de IA **100 % local/offline** para Windows: combina Ollama con un agente de OpenCode, herramientas MCP propias (RAG documental con OCR y citas, memoria persistente, índice de código), voz local y scripts de ajuste QLoRA/ORPO para un modelo pequeño (Qwen3.5-4B).

> Repositorio de **código y documentación técnica**. No incluye documentos personales, memoria, revisiones, bases vectoriales, adaptadores ni pesos de modelos. Las rutas de ejemplo (`C:\Users\gaele\IA-Local`) deben adaptarse a tu equipo.

## Componentes

- **`herramientas/rag.py`**: RAG híbrido sobre documentos locales (embeddings `qwen3-embedding:0.6b` + FTS5/BM25 + re-ranking cross-encoder local + OCR con Tesseract). Soporta PDF, DOCX (con OCR de imágenes incrustadas si hay poco texto), XLSX, PPTX, Markdown, texto, HTML e imágenes; devuelve citas con archivo/página/línea.
- **`herramientas/servidor_mcp.py`**: servidor MCP con las herramientas de documentos, memoria, código y proyectos, además de un guardrail anti-bucles de llamadas repetidas.
- **`herramientas/codigo.py` y `simbolos.py`**: índice semántico + FTS5 del código de tus repositorios y búsqueda exacta de símbolos (`archivo:línea`). Permite indexar repositorios externos de solo consulta en `C:\AI\repos\externos`.
- **`herramientas/voz.py`, `tts_windows.ps1`, `voz_atajo.ps1`**: chat de voz offline (faster-whisper en CPU + agente + voz SAPI de Windows) con push-to-talk global.
- **`opencode/plugins/ia-guardrails/`**: plugin de OpenCode con guardrails de shell y filtro de enlaces no verificados para el agente personal.
- **`opencode/commands/`**: comandos `/recuerda`, `/indexar` y `/corrige`.
- **`qlora/`**: scripts de entrenamiento QLoRA, ORPO, fusión de adaptadores y generación de datasets de evaluación; no incluye datos ni adaptadores.
- **`herramientas/evaluar_*.py`**: suites de evaluación reproducibles (estilo/código, ciego, tool calling, RAG con agente, holdout de repositorios, calibración del RAG).

## Requisitos orientativos

- Windows 11, PowerShell, Python 3.11.
- Ollama con un modelo de chat (por defecto el proyecto usa `qwen3.5-4b-personal` o `mimo-v2.6:9b`) y `qwen3-embedding:0.6b`.
- OpenCode 2.x con soporte MCP.
- Para OCR: Tesseract 5.x y modelos de idioma `spa`/`eng` (`tessdata`).
- Para voz: `faster-whisper`, `sounddevice`, `numpy`, `requests` y una voz SAPI en español instalada en Windows.
- Para QLoRA: PyTorch con CUDA, `transformers`, `peft`, `bitsandbytes`/`triton` según tu GPU; los scripts están pensados para GPUs de 8 GB o más.

## Puesta en marcha (resumen)

1. Copia la carpeta `herramientas/` a una ruta local (por ejemplo `C:\Users\TU_USUARIO\IA-Local\herramientas`) y ajusta las rutas absolutas que aparecen en los scripts (`C:\Users\gaele\IA-Local`, `C:\AI\repos\...`, etc.).
2. Instala las dependencias de Python que necesites y arranca Ollama con tus modelos.
3. Copia `opencode/plugins/ia-guardrails` y `opencode/commands` a tu configuración de OpenCode (`%USERPROFILE%\.config\opencode\`), y usa `config/opencode.example.json` como base para configurar el servidor MCP `ia-local` y el agente `personal`.
4. Crea tus carpetas `documentos/`, `memoria/` y `perfil.md` (no vienen incluidas) y ejecuta la indexación (`python herramientas/rag.py indexar`).
5. Opcional: indexa tus repositorios de código con `python herramientas/codigo.py indexar --gpu` y los símbolos con `python herramientas/simbolos.py indexar`.

## Evaluación y entrenamiento

Las suites de `herramientas/evaluar_*.py` y los scripts de `qlora/` documentan el método usado para medir y mejorar el modelo (incluyendo el piloto con repositorios externos permisivos Flask/Express y el pipeline de correcciones/ORPO). Los datos de entrenamiento, adaptadores y resultados no se publican.

## Notas de privacidad y seguridad

- No subas a este repositorio tus documentos, memoria, perfiles, bases `.sqlite`, logs de conversaciones, tokens ni credenciales.
- El plugin `ia-guardrails` es una capa de defensa adicional, no una sandbox: revisa los permisos antes de permitir shell en tu agente local.
- Respeta las licencias de cualquier repositorio externo que clones o indexes.

## Licencia

Sin licencia definida todavía. Si quieres publicar el proyecto como open source, añade una licencia (por ejemplo MIT o Apache-2.0) acorde a tu decisión.
