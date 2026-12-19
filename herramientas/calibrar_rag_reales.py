#!/usr/bin/env python3
"""Calibracion del RAG sobre los documentos reales importados (18-dic-2026).

Banco propio de preguntas reales (con archivo esperado y palabras clave de la respuesta)
+ preguntas de ruido que NO estan en el corpus. Mide top-1/top-3 de fuente y respuesta,
la distribucion de puntuaciones y el ruido maximo para revisar el umbral del reranker.

Uso:
    python calibrar_rag_reales.py [--detalle] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rag  # noqa: E402

REV = HERE.parent / "revisiones"

# (id, pregunta, archivos esperados (subcadenas), regex de respuesta esperada en el fragmento)
PREGUNTAS = [
    ("seg_esteganografia", "¿Qué es la esteganografía?", ["Esteganografía.pdf"],
     r"esteganograf|escritura oculta|ocultar"),
    ("seg_cripto", "¿Qué diferencia hay entre criptografía y criptoanálisis?", ["Criptografía y Criptoanálisis.pdf"],
     r"criptolog|criptograf|criptoan"),
    ("seg_etica", "¿Cuáles son los principios de la ética de hackeo?", ["Ética de hackeo.pdf"],
     r"permiso|alcance|no dan"),
    ("seg_parcial", "¿Qué temas entran en el tercer parcial de seguridad?", ["Guia_3er_Parcial_Seguridad.pdf", "Guia_3er_Parcial_Seguridad_CONDENSADA.pdf"],
     r"unidad 4|unidad 5|esteganograf|parcial"),
    ("seg_redes", "¿Qué es la seguridad de red?", ["Seguridad_Redes_de_Computadoras.pdf"],
     r"proteger las redes|ciberamenaz|seguridad de red"),
    ("seg_pomqm", "¿Cuál es el costo total de la solución del problema de transporte en POM-QM?", ["Actividad_Redes_POMQM_508462.pdf", "Actividad_Redes_POMQM_508462.docx"],
     r"1,?070|1070"),
    ("seg_cifrado", "¿Qué diferencia hay entre cifrado simétrico y asimétrico?", ["Guia_3er_Parcial_Seguridad.pdf", "Guia_3er_Parcial_Seguridad_CONDENSADA.pdf", "Seguridad_Redes_de_Computadoras.pdf"],
     r"simetric|aes|rsa|asimetric"),
    ("datos_ddl", "¿Qué son las operaciones DDL y DML?", ["Operaciones_DDL_DML.pdf"],
     r"definicion de datos|manipulacion de datos|create|insert"),
    ("datos_join", "¿Qué tipos de JOIN existen y qué hace un LEFT JOIN?", ["Consultas_Multitabla_JOIN.pdf"],
     r"inner join|left join|right join|full"),
    ("datos_relacional", "¿Qué es el modelo relacional y quién lo propuso?", ["Repaso_Modelo_Entidad_Relacion.pdf"],
     r"codd|1970|tablas"),
    ("datos_cap", "¿Qué es el teorema CAP?", ["Consistencia y disponibilidad.pdf", "base_datos_distribuidas.pdf"],
     r"consistencia|disponibilidad|partici|cap"),
    ("datos_cliente_servidor", "¿Qué es una arquitectura cliente-servidor de almacenamiento?", ["Arquitecturas_Almacenamiento_Distribuido.pdf"],
     r"cliente|servidor|proveedor|consumidor"),
    ("datos_centralizada", "¿Qué es una base de datos centralizada?", ["base_datos_distribuidas.pdf"],
     r"centraliz|servidor|unico"),
    ("datos_programacion", "¿Qué son los stored procedures y los triggers?", ["Programacion_Datos.pdf"],
     r"stored|procedimiento|trigger|disparad"),
    ("datos_normalizacion", "¿Qué es la normalización 1FN, 2FN y 3FN?", ["Repaso_Modelo_Entidad_Relacion.pdf"],
     r"1fn|2fn|3fn|normalizacion"),
    ("py_property", "¿Cómo funciona @property para definir getters y setters en Python?", ["Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf"],
     r"property|setter|getter|validar"),
    ("py_mro", "¿Qué es el MRO en la herencia múltiple de Python?", ["Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf"],
     r"mro|method resolution order|orden de resoluci"),
    ("py_duck", "¿Qué es el duck typing?", ["Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf", "Resumen_Ultimo_Minuto_Python.md", "Resumen_Ultimo_Minuto_Python.pdf"],
     r"duck typing|comportamiento"),
    ("py_dataclass", "¿Para qué sirve @dataclass y qué métodos genera?", ["Resumen_Ultimo_Minuto_Python.md", "Resumen_Ultimo_Minuto_Python.pdf", "Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf"],
     r"dataclass|__init__|__repr__|__eq__|field"),
    ("py_sqli", "¿Cómo se evita la inyección SQL con DB-API?", ["Resumen_Ultimo_Minuto_Python.md", "Resumen_Ultimo_Minuto_Python.pdf", "Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf"],
     r"parametro|placeholder|execute|commit|rollback"),
    ("py_transaccion", "¿Qué es el patrón de transacción en bases de datos?", ["Resumen_Ultimo_Minuto_Python.md", "Resumen_Ultimo_Minuto_Python.pdf", "Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf"],
     r"commit|rollback|transacci"),
    ("py_listas", "¿Cómo se crea una lista por comprensión en Python?", ["Guia_Tercer_Parcial_Programacion_Python.md", "Guia_Tercer_Parcial_Programacion_Python.pdf", "Resumen_Ultimo_Minuto_Python.md", "Resumen_Ultimo_Minuto_Python.pdf"],
     r"comprensi|for .* in |\[.*for"),
    ("proy_farmabajio", "¿Qué ventajas y desventajas tiene NoSQL frente a SQL según FarmaBajío?", ["Reporte_Examen_Parcial3_FarmaBajio.pdf"],
     r"nosql|escal|desventaj|ventaj|duplicaci"),
    ("proy_sqlite_bool", "¿Cómo representa SQLite los valores booleanos?", ["Documento_Completo_Practica_SQLite.docx"],
     r"booleano|integer|false|true"),
    ("proy_drift", "¿Por qué usar Drift y SQLite en una aplicación Flutter?", ["Documento_Completo_Practica_SQLite.docx"],
     r"drift|sqlite|isolate|inyeccion|tipo"),
    ("proy_licencia", "¿Cómo se genera una licencia para Ferretería López y cuánto dura?", ["Ferreteria-Lopez-POS-VENDEDOR.txt"],
     r"generar-licencia|7d|14d|30d|365d|lifetime"),
    ("proy_insurance", "¿Qué columnas tiene el archivo insurance.csv?", ["insurance.csv"],
     r"age|sex|bmi|children|smoker|region|charges"),
    # --- corpus de estudio ampliado (18-dic-2026) ---
    ("web_indexeddb", "¿Qué es IndexedDB y para qué sirve?", ["IndexedDB.pdf", "IndexedDB.docx"],
     r"indexeddb|base de datos|navegador|almacenamiento"),
    ("web_dragdrop", "¿Qué significa el atributo draggable=true en Drag and Drop?", ["Drag and drop.pdf", "Drag and drop.docx", "cuestionarioAPIdragAndDrop_rompecabezas.pdf"],
     r"draggable|arrastr|puzzle|piezas"),
    ("web_rest", "¿Qué es una API REST y cómo se consume?", ["Api rest, get, post.pdf", "Api rest, get, post.docx"],
     r"api rest|rutas|http|get|post|put"),
    ("metod_cmmi", "¿Qué es CMMI?", ["CMMi 1.pdf", "CMMi.docx"],
     r"cmmi|madurez|capability|modelo"),
    ("metod_saas", "¿Qué diferencia hay entre software como servicio (SaaS) y como producto (SaaP)?", ["SaaS vs SaaP.pdf", "SaaS vs SaaP.docx"],
     r"saas|saap|producto|servicio"),
    ("redes_vpn", "¿Cómo se montó la práctica de VPN con WireGuard?", ["VPN.pdf"],
     r"vpn|wireguard|raspberry|duckdns|tunel|tunnel"),
    ("movil_guia", "¿En qué consiste la Práctica 01 de NexaSoft Solutions?", ["Guia_Practica_01_Estudiantes.pdf", "LEEME_PRIMERO.md"],
     r"nexasoft|practica 01|flutter|mantenimiento"),
    ("mendix_lowcode", "¿Qué es Mendix y qué es el low-code?", ["Mendix (1).pdf", "Crea tu cuenta en Mendix.pdf"],
     r"mendix|low-code|aplicaciones"),
    ("k8s_arquitectura", "¿Qué microservicios tiene Resilencia-Kubernetes y cuál es su función?", ["Resilencia-Kubernetes/docs/01.Arquitectura.md", "Resilencia-Kubernetes/README.md"],
     r"microservices|main flow orchestrator|stock control"),
    ("esimma_mongo", "¿Qué esquema usa MongoDB en E-SIIMA Killer para auditoría y telemetría?", ["mongodb_esquema_auditoria.md"],
     r"mongodb|esimma_analytics|auditor|telemetr"),
    ("peppers_arquitectura", "¿Qué arquitectura y alcance tiene el sistema de Pepper's Pizza?", ["Punto de venta peppers/docs/ARQUITECTURA.md", "Punto de venta peppers/docs/IMPLEMENTACION.md", "Punto de venta peppers/README.md"],
     r"pepper|multi-sucursal|inventario|cedis|arquitectura"),
    ("render_deploy", "¿Cómo se despliega Vigía Bursátil en Render según la guía?", ["DEPLOY_RENDER.md"],
     r"render|github|cron-job|environment|despliegue"),
    # --- PPTX y material de Descargas importado (19-dic-2026) ---
    ("pptx_dba", "¿Qué es un DBA según las diapositivas de Administrador_BD?", ["Administrador_BD.pptx"],
     r"dba|base de datos|decisiones|datos"),
    ("desc_kafka", "¿Qué es Apache Kafka y para qué se usa?", ["Kafka 3 topics.pdf", "Kafka-backend.pdf", "Reporte_Trabajo_Social_Kafka_Spark.md"],
     r"kafka|mensaj|topics|temas|streaming|productor|consumidor"),
    ("desc_intervalos", "¿Qué es un intervalo de confianza?", ["Resumen de intervalos de confianza.pdf", "Inferencia Estadística"],
     r"intervalo|confianza|media|nivel"),
    ("desc_postgres", "¿Qué diferencias hay entre PostgreSQL y MongoDB?", ["Estudio_Comparativo_PostgreSQL_vs_MongoDB"],
     r"postgresql|mongodb|relacional|documento|esquema"),
]

RUIDO = [
    ("ruido_sushi", "¿Cuál es la receta de sushi con wasabi?"),
    ("ruido_dolar", "¿A cuánto cotiza el dólar hoy?"),
    ("ruido_mundial", "¿Quién ganó el mundial de fútbol de 2022?"),
    ("ruido_paella", "¿Cómo se prepara una paella valenciana?"),
    ("ruido_capital", "¿Cuál es la capital de Australia?"),
    ("ruido_tomates", "¿Cómo se cultiva el tomate en un invernadero?"),
    ("ruido_fotosintesis", "¿Qué es la fotosíntesis de las plantas?"),
    ("ruido_huesos", "¿Cuántos huesos tiene el cuerpo humano?"),
    ("ruido_tortilla", "¿Cómo se hace una tortilla de patatas?"),
    ("ruido_quijote", "¿Quién escribió El Quijote?"),
    ("ruido_cuerdas", "¿Qué es la teoría de las cuerdas?"),
    ("ruido_planetas", "¿Cuántos planetas tiene el sistema solar?"),
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def fuente_ok(ruta: str, esperados: list[str]) -> bool:
    nr = norm(ruta)
    return any(norm(e) in nr for e in esperados)


def evaluar(detalle: bool = False, archivo_json: bool = False) -> int:
    t0 = time.time()
    filas = []
    print(f"Preguntas reales: {len(PREGUNTAS)} | ruido: {len(RUIDO)} | umbral actual={rag.UMBRAL_RERANK}")
    print("=" * 100)
    for qid, pregunta, esperados, patron in PREGUNTAS:
        res = rag.buscar(pregunta, k=5, umbral=0)
        top = res[:5]
        if not top:
            filas.append({"id": qid, "pregunta": pregunta, "error": "sin resultados", "top1_score": 0.0})
            print(f"[ERROR] {qid}: sin resultados")
            continue
        t1 = top[0]
        f1 = fuente_ok(t1["ruta"], esperados)
        r1 = bool(__import__("re").search(patron, norm(t1["texto"])))
        f3 = any(fuente_ok(r["ruta"], esperados) for r in top[:3])
        r3 = any(__import__("re").search(patron, norm(r["texto"])) for r in top[:3])
        top5 = top[:5]
        f5 = any(fuente_ok(r["ruta"], esperados) for r in top5)
        r5 = any(__import__("re").search(patron, norm(r["texto"])) for r in top5)
        fila = {
            "id": qid, "pregunta": pregunta, "top1_archivo": t1["ruta"], "top1_pagina": t1.get("pagina"),
            "top1_linea": t1.get("linea"), "top1_score": round(float(t1["score"]), 4),
            "top1_sem": round(float(t1.get("score_sem") or 0), 4), "top1_lex": round(float(t1.get("score_lex") or 0), 4),
            "top1_rerank": round(float(t1.get("score_rerank") or 0), 4),
            "top1_fuente_ok": f1, "top1_respuesta_ok": r1, "top3_fuente_ok": f3, "top3_respuesta_ok": r3,
            "top5_fuente_ok": f5, "top5_respuesta_ok": r5,
            "top": [{"ruta": r["ruta"], "pagina": r.get("pagina"), "linea": r.get("linea"), "score": round(float(r["score"]), 4)} for r in top[:5]],
        }
        filas.append(fila)
        marca = "OK  " if (f1 and r1) else "FALLO"
        print(f"[{marca}] {qid:<24} score={fila['top1_score']:.3f} (sem {fila['top1_sem']:.3f} rer {fila['top1_rerank']:.3f}) f1={int(f1)} r1={int(r1)} f3={int(f3)} r3={int(r3)} | {t1['ruta']}")
        if detalle and (not f1 or not r1):
            print("        texto:", norm(t1["texto"])[:220].replace("\n", " "))
            for r in top[:3]:
                print(f"        top: {r['ruta']} p={r.get('pagina')} l={r.get('linea')} s={r['score']:.3f}")

    print("-" * 100)
    ruido_filas = []
    for qid, pregunta in RUIDO:
        res = rag.buscar(pregunta, k=3, umbral=0)
        if res:
            t1 = res[0]
            ruido_filas.append({"id": qid, "pregunta": pregunta, "top1_archivo": t1["ruta"], "top1_score": round(float(t1["score"]), 4),
                                "top1_rerank": round(float(t1.get("score_rerank") or 0), 4)})
            print(f"[RUIDO] {qid:<20} score={t1['score']:.3f} rer={float(t1.get('score_rerank') or 0):.3f} | {t1['ruta']}")
        else:
            ruido_filas.append({"id": qid, "pregunta": pregunta, "top1_score": 0.0})
            print(f"[RUIDO] {qid:<20} score=0.000")

    validas = [f for f in filas if "top1_score" in f]
    n = len(validas)
    top1_f = sum(1 for f in validas if f["top1_fuente_ok"])
    top1_r = sum(1 for f in validas if f["top1_respuesta_ok"])
    top1_fr = sum(1 for f in validas if f["top1_fuente_ok"] and f["top1_respuesta_ok"])
    top3_fr = sum(1 for f in validas if f["top3_fuente_ok"] and f["top3_respuesta_ok"])
    top5_fr = sum(1 for f in validas if f.get("top5_fuente_ok") and f.get("top5_respuesta_ok"))
    max_ruido = max((f["top1_score"] for f in ruido_filas), default=0.0)
    max_ruido_rer = max((f.get("top1_rerank") or 0 for f in ruido_filas), default=0.0)
    umbral_def = rag.UMBRAL_RERANK
    top1_umbral = sum(1 for f in validas if f["top1_score"] >= umbral_def and f["top1_fuente_ok"] and f["top1_respuesta_ok"])
    ruido_pasan = sum(1 for f in ruido_filas if f["top1_score"] >= umbral_def)
    print("=" * 100)
    print(f"RESULTADOS reales ({n}): fuente top1 {top1_f}/{n} | respuesta top1 {top1_r}/{n} | fuente+respuesta top1 {top1_fr}/{n} | top3 {top3_fr}/{n} | top5 {top5_fr}/{n}")
    print(f"Con umbral {umbral_def}: top1 fuente+respuesta {top1_umbral}/{n} | ruido que pasa {ruido_pasan}/{len(ruido_filas)}")
    print(f"Ruido maximo score={max_ruido:.3f} (rerank {max_ruido_rer:.3f}) | umbral actual={rag.UMBRAL_RERANK}")
    for u in (0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48):
        ok_rel = sum(1 for f in validas if f["top1_score"] >= u and f["top1_fuente_ok"] and f["top1_respuesta_ok"])
        ok_fuente = sum(1 for f in validas if f["top1_score"] >= u and f["top1_fuente_ok"])
        filtrado = sum(1 for f in validas if f["top1_score"] < u)
        ruido_pasa = sum(1 for f in ruido_filas if f["top1_score"] >= u)
        print(f"  umbral {u:.2f}: top1 fuente+respuesta {ok_rel}/{n} (solo fuente {ok_fuente}/{n}), relevantes filtradas {filtrado}, ruido que pasa {ruido_pasa}/{len(ruido_filas)}")
    print(f"Duracion: {time.time() - t0:.1f}s")

    if archivo_json:
        REV.mkdir(parents=True, exist_ok=True)
        salida = REV / f"calibracion_rag_reales_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        datos = {"fecha": datetime.now().isoformat(timespec="seconds"), "umbral_actual": rag.UMBRAL_RERANK,
                 "peso_rerank": rag.RERANK_PESO, "filas": filas, "ruido": ruido_filas,
                 "resumen": {"reales": n, "top1_fuente": top1_f, "top1_respuesta": top1_r,
                             "top1_fuente_respuesta": top1_fr, "top3_fuente_respuesta": top3_fr,
                             "top5_fuente_respuesta": top5_fr,
                             "ruido_max": max_ruido, "umbral": umbral_def,
                             "top1_fuente_respuesta_umbral": top1_umbral, "ruido_pasan": ruido_pasan,
                             "ruido_total": len(ruido_filas)}}
        salida.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Guardado: {salida}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detalle", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    raise SystemExit(evaluar(args.detalle, args.json))
