#!/usr/bin/env python3
"""Chat de VOZ 100 % local/offline para IA Local.

Flujo: microfono -> faster-whisper (es, en cache) -> qwen3.5-4b-personal (Ollama)
       -> voz espanola de Windows (System.Speech, sin red) -> altavoces.

Uso:
    python voz.py                      # bucle hablado (Enter para grabar / parar)
    python voz.py --texto "hola"       # una pregunta escrita y respuesta hablada
    python voz.py --decir "texto"      # solo leer en voz alta
    python voz.py --probar             # autoprueba sin microfono (TTS -> STT -> modelo)
    python voz.py --pulsar             # push-to-talk: graba una intervencion y termina
    python voz.py --nueva-sesion       # en modo agente, empieza conversacion nueva
    python voz.py --dispositivo 2      # elegir dispositivo de entrada concreto
    python voz.py --sin-audio          # no reproducir la respuesta (solo texto)

En modo agente (por defecto) reutiliza la sesion de OpenCode guardada en
memoria\\voz_sesion.json para conservar contexto y ahorrar arranques (~1 s por turno).
El atajo global Ctrl+Alt+V esta en herramientas\\voz_atajo.ps1 + iniciar_voz_atajo.cmd.

Dependencias locales: faster-whisper, sounddevice, numpy, requests (+ modelo 'small'
en la caché de HuggingFace). TTS: PowerShell System.Speech con voz es-* instalada.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
TTS_PS1 = HERE / "tts_windows.ps1"
SESION_FILE = HERE.parent / "memoria" / "voz_sesion.json"
OLLAMA = "http://127.0.0.1:11434"
MODELO = "qwen3.5-4b-personal:latest"
SISTEMA_VOZ = (
    "Eres el asistente de voz local del usuario. Responde en español, muy breve (1 a 3 frases), "
    "claro y directo, sin markdown ni listas largas, para ser leído en voz alta. "
    "Si no sabes algo, dilo sin inventar."
)


def tts(texto: str, salida_wav: str = "", velocidad: int = 0) -> bool:
    """Lee texto en voz alta (o genera WAV con --Salida). Devuelve True si funcionó."""
    texto = (texto or "").strip()
    if not texto:
        return False
    tmp_txt = Path(tempfile.gettempdir()) / f"ia_voz_tts_{os.getpid()}.txt"
    tmp_txt.write_text(texto, encoding="utf-8")
    try:
        cmd = [
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TTS_PS1),
            "-TextoArchivo", str(tmp_txt), "-Velocidad", str(int(velocidad)),
        ]
        if salida_wav:
            cmd += ["-Salida", salida_wav]
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", errors="replace").strip()
            print(f"[tts] error: {err[:200]}", file=sys.stderr)
            return False
        return True
    finally:
        try:
            tmp_txt.unlink(missing_ok=True)
        except Exception:
            pass


def cargar_whisper(tamano: str = "small", hilos: int = 4):
    from faster_whisper import WhisperModel
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0 = time.time()
    modelo = WhisperModel(tamano, device="cpu", compute_type="int8", cpu_threads=hilos)
    print(f"[whisper] modelo '{tamano}' cargado en {time.time() - t0:.1f}s (CPU, offline)", flush=True)
    return modelo


def transcribir_audio(modelo, audio, idioma: str = "es") -> str:
    if isinstance(audio, (str, Path)):
        fuente = str(audio)
        dur = None
    else:
        fuente = np.asarray(audio, dtype=np.float32)
        if fuente.ndim > 1:
            fuente = fuente.mean(axis=1)
        dur = len(fuente) / 16000.0
    t0 = time.time()
    segmentos, info = modelo.transcribe(fuente, language=idioma, beam_size=5, vad_filter=True)
    texto = " ".join(s.text.strip() for s in segmentos if s.text and s.text.strip())
    extra = f" ({info.duration:.1f}s audio)" if dur is None else ""
    print(f"[whisper] transcrito en {time.time() - t0:.1f}s{extra}", flush=True)
    return texto.strip()


def elegir_dispositivo(arg: int | None) -> int | None:
    import sounddevice as sd
    try:
        devs = sd.query_devices()
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] no se pueden listar dispositivos: {exc}", file=sys.stderr)
        return None
    if arg is not None:
        return arg
    malos = re.compile(r"mezcla|mix|stereo|cable output|virtual|loopback|mapper|asignador|primario|primary", re.I)
    candidatos = [(i, d) for i, d in enumerate(devs) if d.get("max_input_channels", 0) > 0]
    for i, d in candidatos:
        if not malos.search(str(d.get("name", ""))):
            return i
    try:
        return int(sd.default.device[0])
    except Exception:  # noqa: BLE001
        return candidatos[0][0] if candidatos else None


def grabar_hasta_enter(dispositivo: int | None, max_seg: float = 10.0, frecuencia: int = 16000) -> np.ndarray:
    import sounddevice as sd

    frames: list[np.ndarray] = []
    stop = threading.Event()
    t0 = time.time()

    def callback(indata, _frames, _time_info, status):  # noqa: ANN001
        if status:
            pass
        if not stop.is_set() and time.time() - t0 < max_seg:
            frames.append(indata.copy())

    print(f"[audio] grabando (max {max_seg:.0f}s)... pulsa Enter para terminar.", flush=True)
    try:
        with sd.InputStream(samplerate=frecuencia, channels=1, dtype="float32", device=dispositivo,
                            callback=callback, blocksize=0):
            try:
                input()
            except EOFError:
                pass
            stop.set()
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] no se pudo grabar (dispositivo {dispositivo}): {exc}", file=sys.stderr)
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(frames, axis=0) if frames else np.zeros(0, dtype=np.float32)
    audio = audio.reshape(-1).astype(np.float32)
    dur = len(audio) / frecuencia
    print(f"[audio] {dur:.1f}s capturados", flush=True)
    if dur < 0.25:
        return np.zeros(0, dtype=np.float32)
    return audio


def grabar_una(dispositivo: int | None, max_seg: float = 10.0, frecuencia: int = 16000,
               silencio_s: float = 1.0, rms_min: float = 0.008, espera_voz_s: float = 6.0) -> np.ndarray:
    """Graba una sola intervencion (push-to-talk): corta tras silencio o al llegar a max_seg."""
    import sounddevice as sd

    frames: list[np.ndarray] = []
    inicio = time.time()
    hablado = False
    silencio = 0.0
    bloque = max(1, int(frecuencia * 0.1))
    print("[audio] grabando (habla ahora)...", flush=True)
    try:
        with sd.InputStream(samplerate=frecuencia, channels=1, dtype="float32", device=dispositivo) as stream:
            while time.time() - inicio < max_seg:
                datos, _overflow = stream.read(bloque)
                arr = np.asarray(datos, dtype=np.float32).reshape(-1)
                if len(arr) == 0:
                    continue
                frames.append(arr)
                rms = float(np.sqrt(np.mean(arr * arr)))
                if rms >= rms_min:
                    hablado = True
                    silencio = 0.0
                elif hablado:
                    silencio += len(arr) / frecuencia
                    if silencio >= silencio_s:
                        break
                elif time.time() - inicio >= espera_voz_s:
                    break
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] no se pudo grabar (dispositivo {dispositivo}): {exc}", file=sys.stderr)
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(frames, axis=0).astype(np.float32) if frames else np.zeros(0, dtype=np.float32)
    dur = len(audio) / frecuencia
    print(f"[audio] {dur:.1f}s capturados", flush=True)
    if not hablado or dur < 0.3:
        return np.zeros(0, dtype=np.float32)
    return audio


def wav_a_float(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if w.channels > 1:
        arr = arr.reshape(-1, w.channels).mean(axis=1)
    if sr != 16000:
        # remuestreo lineal simple (suficiente para pruebas)
        nuevo_n = int(len(arr) * 16000 / sr)
        if nuevo_n > 0:
            arr = np.interp(np.linspace(0, len(arr) - 1, nuevo_n), np.arange(len(arr)), arr).astype(np.float32)
    return arr


def preguntar_modelo(texto: str, modelo: str = MODELO, historial: list[dict] | None = None) -> str:
    mensajes = [{"role": "system", "content": SISTEMA_VOZ}]
    for m in (historial or [])[-6:]:
        mensajes.append(m)
    mensajes.append({"role": "user", "content": texto})
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": modelo, "messages": mensajes, "stream": False, "think": False,
            "keep_alive": "5m",
            "options": {"temperature": 0.4, "num_predict": 180},
        },
        timeout=180,
    )
    r.raise_for_status()
    return (r.json().get("message", {}).get("content") or "").strip()


def buscar_cli() -> str | None:
    env = os.environ.get("OPENCODE_CLI")
    if env and Path(env).exists():
        return env
    raiz = Path(os.environ.get("APPDATA", "")) / "ai.opencode.desktop" / "cli"
    if raiz.exists():
        for d in sorted(raiz.iterdir(), reverse=True):
            exe = d / "opencode-cli.exe"
            if exe.exists():
                return str(exe)
    return None


def limpiar_para_voz(texto: str) -> str:
    """Quita markdown y URLs para que el TTS lea natural."""
    t = texto
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", t)
    t = re.sub(r"https?://\S+|www\.\S+", "", t)
    t = re.sub(r"^\s{0,3}[#>*\-]+\s*", "", t, flags=re.M)
    t = re.sub(r"[*_~]+", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def cargar_sesion() -> str:
    try:
        d = json.loads(SESION_FILE.read_text(encoding="utf-8"))
        return str(d.get("sessionID") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def guardar_sesion(sid: str) -> None:
    if not sid:
        return
    try:
        SESION_FILE.parent.mkdir(parents=True, exist_ok=True)
        SESION_FILE.write_text(
            json.dumps({"sessionID": sid, "actualizado": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass


def borrar_sesion() -> None:
    try:
        SESION_FILE.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def _ejecutar_agente(cli: str, texto: str, timeout: int, session_id: str) -> tuple[str, str, int]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    cmd = [cli, "run", "--agent", "personal", "--format", "json", "--archived", "--auto",
           "--title", "voz-local"]
    if session_id:
        cmd += ["--session", session_id]
    cmd.append(texto)
    try:
        p = subprocess.run(cmd, cwd=str(HERE.parent), env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print("[agente] tiempo de espera agotado")
        return "", session_id, -1
    except Exception as exc:  # noqa: BLE001
        print(f"[agente] error al lanzar CLI: {exc}", flush=True)
        return "", session_id, -1
    out = p.stdout.decode("utf-8", errors="replace")
    textos, tools = [], []
    sid = session_id
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("sessionID"):
            sid = str(ev["sessionID"])
        if ev.get("type") == "text":
            txt = (ev.get("part", {}).get("text") or "").strip()
            if txt:
                textos.append(txt)
        elif ev.get("type") == "tool_use":
            nm = ev.get("part", {}).get("tool")
            if nm:
                tools.append(nm)
    if tools:
        print(f"[agente] herramientas: {', '.join(tools)}", flush=True)
    if textos:
        return textos[-1], sid, p.returncode
    if p.returncode != 0:
        print(f"[agente] codigo {p.returncode}; usando modo directo si es posible", flush=True)
    return "", sid, p.returncode


def preguntar_agente(texto: str, timeout: int = 240, session_id: str = "") -> tuple[str, str]:
    """Envia la pregunta al agente `personal` de OpenCode y devuelve (respuesta, sessionID).

    Reutiliza la sesion indicada para conservar contexto y ahorrar arranques; si esa sesion
    falla o queda vacia, reintenta una vez creando una sesion nueva.
    """
    cli = buscar_cli()
    if not cli:
        return "", ""
    if session_id:
        resp, sid, _rc = _ejecutar_agente(cli, texto, timeout, session_id)
        if resp:
            return resp, sid
        print("[agente] la sesión guardada no respondió; creando una sesión nueva", flush=True)
        borrar_sesion()
    resp, sid, _rc = _ejecutar_agente(cli, texto, timeout, "")
    return resp, sid


def una_respuesta(texto: str, modelo: str, whisper, args, historial: list[dict] | None = None) -> str:
    texto = (texto or "").strip()
    if not texto:
        return ""
    print(f"\n[Tú] {texto}")
    modo = getattr(args, "modo", "directo")
    t0 = time.time()
    resp = ""
    if modo == "agente":
        if getattr(args, "nueva_sesion", False):
            borrar_sesion()
            try:
                args.nueva_sesion = False
            except Exception:  # noqa: BLE001
                pass
        sid_prev = cargar_sesion()
        resp, sid = preguntar_agente(texto, session_id=sid_prev)
        if resp and sid:
            guardar_sesion(sid)
    if not resp:
        try:
            resp = preguntar_modelo(texto, modelo, historial)
        except Exception as exc:  # noqa: BLE001
            print(f"[modelo] error: {exc}")
            return ""
    print(f"[IA] {resp}  ({time.time()-t0:.1f}s)")
    if historial is not None and modo != "agente":
        historial.append({"role": "user", "content": texto})
        historial.append({"role": "assistant", "content": resp})
        del historial[:-6]
    if resp and not args.sin_audio:
        tts(limpiar_para_voz(resp) or resp, velocidad=args.velocidad)
    return resp


def probar(args) -> int:
    """Autoprueba completa sin microfono: TTS -> WAV -> Whisper -> modelo -> WAV."""
    print("== Autoprueba de voz local ==", flush=True)
    wav = Path(tempfile.gettempdir()) / "ia_voz_autoprueba.wav"
    frase = "¿Qué es la inteligencia artificial local? Responde en una frase."
    if not tts(frase, str(wav)):
        print("FALLO: no se pudo generar el audio TTS")
        return 1
    print(f"[tts] WAV generado ({wav.stat().st_size} bytes)")
    whisper = cargar_whisper(args.whisper)
    transcrito = transcribir_audio(whisper, wav)
    print(f"[autoprueba] frase original: {frase}")
    print(f"[autoprueba] transcrita:    {transcrito}")
    if not transcrito:
        print("FALLO: Whisper no transcribió nada")
        return 1
    sin_audio = type("Args", (), {"sin_audio": True, "modo": "directo"})()
    resp = una_respuesta(transcrito, args.modelo, whisper, sin_audio, historial=None)
    if not resp:
        print("FALLO: el modelo no respondió")
        return 1
    out = Path(tempfile.gettempdir()) / "ia_voz_respuesta.wav"
    if not args.sin_audio:
        if not tts(resp, str(out)):
            print("FALLO: TTS de la respuesta")
            return 1
        print(f"[autoprueba] respuesta TTS generada ({out.stat().st_size} bytes)")
    try:
        wav.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    except Exception:
        pass
    print("OK: cadena TTS -> Whisper -> modelo -> TTS funciona")
    return 0


def modo_pulsar(args) -> int:
    """Una sola pregunta por voz (para atajo push-to-talk): graba, transcribe, responde y habla."""
    try:
        whisper = cargar_whisper(args.whisper)
    except Exception as exc:  # noqa: BLE001
        print(f"[whisper] error al cargar: {exc}", file=sys.stderr)
        return 1
    disp = elegir_dispositivo(args.dispositivo)
    audio = grabar_una(disp, max_seg=args.max_seg)
    if len(audio) == 0:
        print("[audio] sin voz detectada; inténtalo de nuevo")
        return 1
    texto = transcribir_audio(whisper, audio)
    if not texto:
        print("[whisper] no entendí nada; prueba a hablar más cerca del micro")
        return 1
    resp = una_respuesta(texto, args.modelo, whisper, args, historial=None)
    return 0 if resp else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chat de voz local offline (Whisper + agente + SAPI)")
    ap.add_argument("--modelo", default=MODELO)
    ap.add_argument("--modo", choices=["agente", "directo"], default="agente",
                    help="agente = OpenCode personal con herramientas/RAG (por defecto); directo = solo Ollama")
    ap.add_argument("--nueva-sesion", action="store_true",
                    help="en modo agente, olvida la sesión guardada y empieza una conversación nueva")
    ap.add_argument("--pulsar", action="store_true",
                    help="push-to-talk: graba una sola intervención y termina (para atajo global)")
    ap.add_argument("--whisper", default="small")
    ap.add_argument("--dispositivo", type=int, default=None)
    ap.add_argument("--max-seg", type=float, default=10.0)
    ap.add_argument("--sin-audio", action="store_true")
    ap.add_argument("--velocidad", type=int, default=0, help="velocidad TTS (-3 a 3)")
    ap.add_argument("--texto", default="", help="pregunta escrita (una sola respuesta hablada)")
    ap.add_argument("--decir", default="", help="solo leer este texto en voz alta")
    ap.add_argument("--probar", action="store_true", help="autoprueba TTS->Whisper->modelo sin microfono")
    args = ap.parse_args(argv)

    if args.decir:
        return 0 if tts(args.decir, velocidad=args.velocidad) else 1
    if args.probar:
        return probar(args)
    if args.texto:
        whisper = None
        r = una_respuesta(args.texto, args.modelo, whisper, args, historial=None)
        return 0 if r else 1
    if args.pulsar:
        return modo_pulsar(args)

    print("IA Local - chat de voz 100 % offline (Whisper + Qwen3.5-4B + voz de Windows)")
    print(f"Modo: {args.modo} | Enter para grabar | 't' para escribir | 'salir' para terminar")
    try:
        whisper = cargar_whisper(args.whisper)
    except Exception as exc:  # noqa: BLE001
        print(f"[whisper] error al cargar: {exc}", file=sys.stderr)
        return 1
    disp = elegir_dispositivo(args.dispositivo)
    print(f"[audio] dispositivo de entrada: {disp}", flush=True)
    historial: list[dict] = []
    while True:
        try:
            op = input("\n[voz] Enter=grabar, 't'=texto, 'salir'=fin > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if op in ("salir", "q", "exit", "quit"):
            break
        if op == "t":
            try:
                texto = input("Escribe tu pregunta: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            una_respuesta(texto, args.modelo, whisper, args, historial)
            continue
        audio = grabar_hasta_enter(disp, max_seg=args.max_seg)
        if len(audio) == 0:
            print("[audio] sin audio util; inténtalo de nuevo")
            continue
        try:
            texto = transcribir_audio(whisper, audio)
        except Exception as exc:  # noqa: BLE001
            print(f"[whisper] error: {exc}")
            continue
        if not texto:
            print("[whisper] no entendí nada; prueba a hablar más cerca del micro")
            continue
        una_respuesta(texto, args.modelo, whisper, args, historial)
    print("Hasta luego.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
