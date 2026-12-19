#!/usr/bin/env python3
"""QLoRA de Qwen3.5-4B con el dataset 'Estilo Personal v1' (RTX 2080 8 GB).

Uso:
    python entrenar_qlora.py --solo-datos        # valida tokenizacion y longitudes
    python entrenar_qlora.py --prueba            # smoke test (12 ejemplos, 4 pasos)
    python entrenar_qlora.py                     # entrenamiento completo (2 epochs)
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("USE_HUB_KERNELS", "YES")  # kernels fla via triton-windows
os.environ.setdefault("HF_HUB_OFFLINE", "1")    # usar copia local de kernels (evita 429 de HF)
import statistics
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(os.environ.get("IA_LOCAL_QLORA", str(Path(__file__).resolve().parent)))
MODEL_DIR = BASE / "models" / "Qwen3.5-4B"
DATA_DIR = BASE / "datos"
OUT_DIR = BASE / "salida"
ADAPTER_DIR = OUT_DIR / "adapter"

MAX_LEN = 512
TARGET_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z",
    "out_proj",
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def preparar_tokenizador():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def render_prompt(tok, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def render_full(tok, user: str, assistant: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )


def tokenizar_ejemplo(tok, user: str, assistant: str) -> dict | None:
    prompt_txt = render_prompt(tok, user)
    full_txt = render_full(tok, user, assistant)
    if not full_txt.startswith(prompt_txt):
        # fallback: algunos templates anaden detalles; reconstruimos
        full_txt = prompt_txt + assistant + "<|im_end|>\n"
    p_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
    n = len(p_ids)
    if f_ids[:n] != p_ids:
        # buscar el prefijo comun mas largo
        n = 0
        for a, b in zip(f_ids, p_ids):
            if a != b:
                break
            n += 1
    labels = [-100] * n + f_ids[n:]
    if len(f_ids) > MAX_LEN:
        return None  # se omite el ejemplo largo en vez de cortar la respuesta
    if all(x == -100 for x in labels) or len(f_ids) < 8:
        return None
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


def tokenizar_tool_ejemplo(tok, tools, messages):
    """Ejemplo con herramientas (formato Qwen3.5): enmascara todo salvo el ultimo turno assistant."""
    full_txt = tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    prefix_txt = tok.apply_chat_template(
        messages[:-1], tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not full_txt.startswith(prefix_txt):
        return None
    f_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
    p_ids = tok(prefix_txt, add_special_tokens=False)["input_ids"]
    n = len(p_ids)
    if f_ids[:n] != p_ids:
        n = 0
        for a, b in zip(f_ids, p_ids):
            if a != b:
                break
            n += 1
    labels = [-100] * n + f_ids[n:]
    if len(f_ids) > MAX_LEN or len(f_ids) < 8 or all(x == -100 for x in labels):
        return None
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


def _es_fila_tool(r: dict) -> bool:
    return "tools" in r and isinstance(r.get("messages"), list) and len(r["messages"]) >= 2


def construir_datasets(tok, prueba: bool = False, train_file: str = "train.jsonl", val_file: str = "val.jsonl"):
    from datasets import Dataset

    def filas(rows):
        out = []
        for r in rows:
            if _es_fila_tool(r):
                out.append({"tools": r["tools"], "messages": r["messages"], "categoria": r.get("categoria", "tool")})
            elif "messages" in r:
                msgs = r["messages"]
                out.append({"prompt": msgs[0]["content"], "respuesta": msgs[1]["content"], "categoria": r.get("categoria", "?")})
            else:
                out.append(r)
        return out

    train_rows = filas(load_jsonl(DATA_DIR / train_file))
    val_rows = filas(load_jsonl(DATA_DIR / val_file))
    if prueba:
        train_rows = train_rows[:24]
        val_rows = val_rows[:6]
    faltan = [r for r in train_rows + val_rows if not _es_fila_tool(r) and (not r.get("respuesta") or not r.get("prompt"))]
    if faltan:
        raise SystemExit(f"Hay {len(faltan)} ejemplos sin respuesta o sin prompt")

    def conv(rows):
        out, omitidos = [], 0
        for r in rows:
            if _es_fila_tool(r):
                if not isinstance(r.get("tools"), list) or not r["tools"]:
                    # sin definiciones de herramientas se renderiza como conversacion normal
                    msgs = r["messages"]
                    e = tokenizar_tool_ejemplo(tok, [], msgs) if len(msgs) > 2 or msgs[-1].get("tool_calls") else None
                    if e is None and len(msgs) >= 2 and msgs[-1].get("role") == "assistant" and isinstance(msgs[-1].get("content"), str):
                        e = tokenizar_ejemplo(tok, msgs[0]["content"], msgs[-1]["content"])
                else:
                    e = tokenizar_tool_ejemplo(tok, r["tools"], r["messages"])
            else:
                e = tokenizar_ejemplo(tok, r["prompt"], r["respuesta"])
            if e:
                out.append(e)
            else:
                omitidos += 1
        if omitidos:
            print(f"  ejemplos omitidos (> {MAX_LEN} tokens o invalidos): {omitidos}", flush=True)
        return out

    tr, va = conv(train_rows), conv(val_rows)
    if not tr or not va:
        raise SystemExit("No se pudo tokenizar ningun ejemplo")
    return Dataset.from_list(tr), Dataset.from_list(va), train_rows, val_rows


def describir_datos(tok, tr, va, train_rows, val_rows):
    lens = [len(x["input_ids"]) for x in tr]
    lens_va = [len(x["input_ids"]) for x in va]
    def stats(v):
        v = sorted(v)
        p95 = v[min(len(v) - 1, int(len(v) * 0.95))]
        return f"min={min(v)} media={statistics.mean(v):.0f} mediana={statistics.median(v):.0f} p95={p95} max={max(v)}"
    print(f"Train: {len(tr)} ejemplos | tokens: {stats(lens)}")
    print(f"Val:   {len(va)} ejemplos | tokens: {stats(lens_va)}")
    # muestra de comprobacion del enmascarado
    ej = tr[0]
    ids, lab = ej["input_ids"], ej["labels"]
    n_mask = sum(1 for x in lab if x == -100)
    trainable_ids = [i for i, x in zip(ids, lab) if x != -100]
    print(f"Ejemplo 0: {len(ids)} tokens, {n_mask} enmascarados (prompt), {len(ids) - n_mask} entrenables")
    print("  texto entrenable:", repr(tok.decode(trainable_ids)[:200]))
    print("  texto enmascarado (final):", repr(tok.decode([i for i, x in zip(ids, lab) if x == -100])[-160:]))
    from collections import Counter
    cats = Counter(r.get("categoria", "?") for r in train_rows)
    print("Categorias train:", dict(cats))


def cargar_modelo():
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        str(MODEL_DIR),
        quantization_config=bnb,
        dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    return model


class CollatorBuckets:
    """Rellena cada lote a una de 8 longitudes fijas (menos formas -> menos fragmentacion de VRAM)."""

    BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512)

    def __init__(self, pad_id: int):
        self.pad_id = int(pad_id)

    def __call__(self, features):
        import torch

        maxlen = max(len(f["input_ids"]) for f in features)
        bucket = next((b for b in self.BUCKETS if b >= maxlen), maxlen)
        ids, att, lab = [], [], []
        for f in features:
            pad = bucket - len(f["input_ids"])
            ids.append(list(f["input_ids"]) + [self.pad_id] * pad)
            att.append(list(f["attention_mask"]) + [0] * pad)
            lab.append(list(f["labels"]) + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(att, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
        }


def hacer_callback_vram():
    from transformers import TrainerCallback

    class LimpiarVRAM(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            import torch
            torch.cuda.empty_cache()

        def on_evaluate(self, args, state, control, **kwargs):
            import torch
            torch.cuda.empty_cache()

    return LimpiarVRAM()


def buscar_targets(model) -> list[str]:
    import torch

    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(x in name for x in ("visual", "vision", "lm_head", "embed")):
            continue
        if "language_model" in name and name.endswith(TARGET_SUFFIXES):
            targets.append(name)
    if not targets:
        # mostrar estructura para depurar
        muestras = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)][:60]
        print("No se encontraron targets con el patron esperado. Primeros Linear:")
        for n in muestras:
            print("  ", n)
        raise SystemExit("Revisa los nombres de modulos")
    return targets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-datos", action="store_true")
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--reanudar", default="", help="ruta a un checkpoint para continuar entrenando")
    ap.add_argument("--continuar", default="", help="ruta a un adaptador LoRA guardado para seguir entrenandolo (fine-tuning incremental)")
    ap.add_argument("--salida-nombre", default="adapter", help="nombre de carpeta dentro de salida/ para el nuevo adaptador")
    ap.add_argument("--train-archivo", default="train.jsonl", help="archivo de entrenamiento dentro de datos/")
    ap.add_argument("--val-archivo", default="val.jsonl", help="archivo de validacion dentro de datos/")
    ap.add_argument("--ordenar-longitud", action="store_true",
                    help="agrupa lotes por longitud (menos relleno y mucho mas rapido con ejemplos de herramientas largos)")
    args = ap.parse_args()

    import logging
    for nombre_log in ("kernels", "kernels._internals.hf_hub", "huggingface_hub"):
        logging.getLogger(nombre_log).setLevel(logging.ERROR)

    import torch
    from transformers import DataCollatorForSeq2Seq

    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")

    tok = preparar_tokenizador()
    tr, va, train_rows, val_rows = construir_datasets(
        tok, prueba=args.prueba, train_file=args.train_archivo, val_file=args.val_archivo
    )
    describir_datos(tok, tr, va, train_rows, val_rows)
    if args.solo_datos:
        return 0
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no disponible en este Python: instala el wheel de torch con CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(42)
    t0 = time.time()
    print("Cargando Qwen3.5-4B en 4-bit (NF4)...", flush=True)
    model = cargar_modelo()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False}
    )
    # prepare_model_for_kbit_training sube a fp32 los parametros no cuantizados;
    # el embedding (248K tokens, lm_head compartido) son +1.27 GB: lo devolvemos a fp16.
    emb = model.get_input_embeddings()
    if emb is not None and emb.weight.dtype != torch.float16:
        emb.to(torch.float16)
    oemb = model.get_output_embeddings()
    if oemb is not None and oemb.weight.dtype != torch.float16:
        oemb.to(torch.float16)
    if args.continuar:
        from peft import PeftModel
        print(f"Cargando adaptador existente para seguir entrenando: {args.continuar}", flush=True)
        model = PeftModel.from_pretrained(model, args.continuar, is_trainable=True)
        model.print_trainable_parameters()
        targets = []
    else:
        targets = buscar_targets(model)
        print(f"Modulos objetivo LoRA: {len(targets)} | ejemplos: {targets[:3]} ... {targets[-1]}", flush=True)
        lora = LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    print(f"Modelo cargado y adaptadores listos en {time.time() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    collator = CollatorBuckets(tok.pad_token_id if tok.pad_token_id is not None else 0)
    out_dir = OUT_DIR / ("adapter_prueba" if args.prueba else args.salida_nombre)
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum if not args.prueba else 2,
        num_train_epochs=1.0 if args.prueba else args.epochs,
        max_steps=args.max_steps if not args.prueba else 4,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=8,
        lr_scheduler_type="cosine",
        logging_steps=1,
        logging_first_step=True,
        disable_tqdm=True,
        eval_strategy="epoch" if not args.prueba else "no",
        save_strategy="epoch" if not args.prueba else "no",
        save_total_limit=2,
        optim="adamw_torch",
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        max_grad_norm=1.0,
        seed=42,
        data_seed=42,
    )
    TrainerCls = Trainer
    if args.ordenar_longitud:
        orden = sorted(range(len(tr)), key=lambda i: len(tr[i]["input_ids"]))
        tr = tr.select(orden)

        class _TrainerOrdenado(Trainer):
            def _get_train_sampler(self, train_dataset=None):
                return torch.utils.data.SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

        TrainerCls = _TrainerOrdenado
        print("Lotes ordenados por longitud (sin barajar; muestras agrupadas por buckets).", flush=True)

    trainer = TrainerCls(
        model=model,
        args=targs,
        train_dataset=tr,
        eval_dataset=va,
        data_collator=collator,
        callbacks=[hacer_callback_vram()],
    )
    t1 = time.time()
    print("Entrenando..." + (f" (reanudando desde {args.reanudar})" if args.reanudar else ""), flush=True)
    if args.reanudar:
        result = trainer.train(resume_from_checkpoint=args.reanudar)
    else:
        result = trainer.train()
    t_train = time.time() - t1
    print(f"Entrenamiento terminado en {t_train / 60:.2f} min | loss={result.training_loss:.4f} | metricas={result.metrics}", flush=True)
    eval_metrics = {}
    if not args.prueba:
        eval_metrics = trainer.evaluate()
        print("Evaluacion:", eval_metrics, flush=True)
        trainer.save_model(str(out_dir))
        tok.save_pretrained(str(out_dir))
        resumen = {
            "base": "Qwen/Qwen3.5-4B",
            "metodo": "QLoRA (NF4 + doble cuantizacion, activaciones fp32, embed fp16, kernels fla/Triton con gradient checkpointing)",
            "continuado_desde": args.continuar or None,
            "reanudado_desde": args.reanudar or None,
            "r": args.r, "alpha": args.alpha, "lr": args.lr, "epochs": args.epochs,
            "grad_accum": args.grad_accum, "max_len": MAX_LEN,
            "targets_n": len(targets), "targets": targets,
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "tiempo_entrenamiento_min": round(t_train / 60, 2),
            "train_loss": result.training_loss,
            "eval_metrics": {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in eval_metrics.items()},
            "metricas_train": {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in result.metrics.items()},
            "train_ejemplos": len(tr), "val_ejemplos": len(va),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "vram_reservada_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        }
        (OUT_DIR / "entrenamiento_log.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT_DIR / "entrenamiento_historial.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Adaptador guardado en {out_dir}", flush=True)
    else:
        print("Prueba completada (adaptador de prueba en", out_dir, ")", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
