#!/usr/bin/env python3
"""ORPO ligero (QLoRA 4-bit) sobre pares de preferencia (elegida vs rechazada).

Objetivo: penalizar respuestas del 4B con enlaces/datos inventados, relleno, planes en prosa,
arreglos incorrectos o negativas de seguridad flojas, manteniendo el SFT sobre la elegida.

Loss:  NLL(elegida) + beta * softplus(-(log_odds(elegida) - log_odds(rechazada)))
       con log_odds = log(p/(1-p)) usando log-probabilidad media por token.
(max_len 256 y buckets 128/192/256 para que quepan dos pasadas en 8 GB de VRAM)

Uso:
    python entrenar_orpo.py --continuar salida\\adapter_v8 --salida-nombre adapter_v8_orpo --epochs 2 --beta 0.2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "YES")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrenar_qlora as base  # noqa: E402

BASE = Path(os.environ.get("IA_LOCAL_QLORA", str(Path(__file__).resolve().parent)))
DATA_DIR = BASE / "datos"
OUT_DIR = BASE / "salida"
MAX_LEN = 256
BUCKETS = (128, 192, 256)


def cargar_pares(nombre: str = "preferencias_r5.jsonl") -> list[dict]:
    out = []
    for line in (DATA_DIR / nombre).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def tokenizar_par(tok, prompt: str, respuesta: str):
    e = base.tokenizar_ejemplo(tok, prompt, respuesta)
    if e is None or len(e["input_ids"]) > MAX_LEN:
        return None
    return e


class CollatorPares:
    def __init__(self, pad_id: int):
        self.pad_id = int(pad_id)

    def _pad(self, feats):
        import torch
        mx = max(len(f["input_ids"]) for f in feats)
        bucket = next((b for b in BUCKETS if b >= mx), mx)
        ids, att, lab = [], [], []
        for f in feats:
            pad = bucket - len(f["input_ids"])
            ids.append(list(f["input_ids"]) + [self.pad_id] * pad)
            att.append(list(f["attention_mask"]) + [0] * pad)
            lab.append(list(f["labels"]) + [-100] * pad)
        return (torch.tensor(ids, dtype=torch.long), torch.tensor(att, dtype=torch.long), torch.tensor(lab, dtype=torch.long))

    def __call__(self, features):
        c_ids, c_att, c_lab = self._pad([f["chosen"] for f in features])
        r_ids, r_att, r_lab = self._pad([f["rejected"] for f in features])
        return {"c_ids": c_ids, "c_att": c_att, "c_lab": c_lab, "r_ids": r_ids, "r_att": r_att, "r_lab": r_lab}


class TrainablePairDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class ORPOTrainer:
    """Trainer minimo estilo ORPO con doble pasada y gradient checkpointing."""

    def __init__(self, model, args, train_dataset, data_collator, beta=0.2):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.data_collator = data_collator
        self.beta = beta
        self.optimizer = None
        self.scheduler = None
        self.global_step = 0

    def _loss(self, batch):
        import torch
        import torch.nn.functional as F

        def forward_loss(ids, att, lab):
            out = self.model(input_ids=ids, attention_mask=att)
            logits = out.logits.float()
            shift_logits = logits[:, :-1, :]
            shift_labels = lab[:, 1:]
            mask = shift_labels != -100
            if mask.sum() == 0:
                raise RuntimeError("batch sin tokens entrenables")
            loss_tok = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_labels)
            n_tok = mask.sum(dim=1).clamp(min=1)
            avg_logp = (-loss_tok * mask).sum(dim=1) / n_tok  # <=0 por token
            del logits, shift_logits, loss_tok
            return avg_logp

        lp_w = forward_loss(batch["c_ids"], batch["c_att"], batch["c_lab"])
        lp_l = forward_loss(batch["r_ids"], batch["r_att"], batch["r_lab"])
        # odds por token: p=exp(lp); log_odds = lp - log(1-p)
        p_w = lp_w.exp().clamp(1e-6, 1 - 1e-6)
        p_l = lp_l.exp().clamp(1e-6, 1 - 1e-6)
        log_odds_w = lp_w - torch.log1p(-p_w)
        log_odds_l = lp_l - torch.log1p(-p_l)
        or_loss = F.softplus(-(log_odds_w - log_odds_l)).mean()
        nll_w = (-lp_w).mean()
        loss = nll_w + self.beta * or_loss
        return loss, float(nll_w.detach()), float(or_loss.detach()), float(lp_w.mean().detach()), float(lp_l.mean().detach())

    def train(self) -> dict:
        import inspect
        import torch
        from torch.utils.data import DataLoader

        device = torch.device("cuda")
        try:
            self.model.to(device)
        except Exception:
            pass
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=self.args_lr, weight_decay=0.01)
        steps_per_epoch = max(1, len(self.train_dataset) // self.grad_accum)
        total_steps = steps_per_epoch * self.epochs
        def lr_lambda(step):
            if step < 2:
                return (step + 1) / 2
            return max(0.1, 0.5 * (1 + __import__("math").cos(__import__("math").pi * (step - 2) / max(1, total_steps - 2))))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        loader = DataLoader(self.train_dataset, batch_size=1, shuffle=True, collate_fn=self.data_collator)
        t0 = time.time()
        historial = []
        step = 0
        for epoch in range(1, self.epochs + 1):
            self.optimizer.zero_grad(set_to_none=True)
            accum = 0
            for i, batch in enumerate(loader, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                loss, nll, orl, lpw, lpl = self._loss(batch)
                (loss / self.grad_accum).backward()
                accum += 1
                if accum >= self.grad_accum:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    step += 1
                    self.global_step = step
                    torch.cuda.empty_cache()
                    rec = {"epoch": epoch, "step": step, "loss": round(float(loss.detach()), 4), "nll_w": round(nll, 4),
                           "or_loss": round(orl, 4), "lp_w": round(lpw, 4), "lp_l": round(lpl, 4)}
                    historial.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    accum = 0
            # ultimo lote parcial
            if accum > 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                self.optimizer.step(); self.scheduler.step(); self.optimizer.zero_grad(set_to_none=True)
                step += 1; self.global_step = step
                historial.append({"epoch": epoch, "step": step, "loss": round(float(loss.detach()), 4), "nll_w": round(nll, 4),
                                  "or_loss": round(orl, 4), "lp_w": round(lpw, 4), "lp_l": round(lpl, 4)})
                torch.cuda.empty_cache()
        return {"segundos": round(time.time() - t0, 1), "pasos": step, "historial": historial}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--continuar", default=str(OUT_DIR / "adapter_v8"), help="adaptador LoRA de partida")
    ap.add_argument("--salida-nombre", default="adapter_v8_orpo")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--pares", default="preferencias_r5.jsonl")
    args = ap.parse_args()

    import logging
    for n in ("kernels", "kernels._internals.hf_hub", "huggingface_hub"):
        logging.getLogger(n).setLevel(logging.ERROR)
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}", flush=True)
    tok = base.preparar_tokenizador()
    pares = cargar_pares(args.pares)
    filas = []
    for p in pares:
        c = tokenizar_par(tok, p["prompt"], p["chosen"])
        r = tokenizar_par(tok, p["prompt"], p["rejected"])
        if c is None or r is None:
            print("  omitido par (demasiado largo):", p["prompt"][:60])
            continue
        filas.append({"chosen": c, "rejected": r, "categoria": p.get("categoria", "?")})
    print(f"Pares tokenizados: {len(filas)}/{len(pares)} | max_len={MAX_LEN}", flush=True)
    if not filas:
        return 1

    print("Cargando Qwen3.5-4B en 4-bit (NF4)...", flush=True)
    model = base.cargar_modelo()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False})
    emb = model.get_input_embeddings()
    if emb is not None and emb.weight.dtype != torch.float16:
        emb.to(torch.float16)
    oemb = model.get_output_embeddings()
    if oemb is not None and oemb.weight.dtype != torch.float16:
        oemb.to(torch.float16)
    print(f"Cargando adaptador: {args.continuar}", flush=True)
    model = PeftModel.from_pretrained(model, args.continuar, is_trainable=True)
    model.print_trainable_parameters()

    collator = CollatorPares(tok.pad_token_id if tok.pad_token_id is not None else 0)
    trainer = ORPOTrainer(model, None, TrainablePairDataset(filas), collator, beta=args.beta)
    trainer.args_lr = args.lr
    trainer.epochs = args.epochs
    trainer.grad_accum = args.grad_accum
    res = trainer.train()
    out_dir = OUT_DIR / args.salida_nombre
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    resumen = {"metodo": "ORPO ligero sobre QLoRA 4-bit", "base_adapter": args.continuar, "beta": args.beta,
               "lr": args.lr, "epochs": args.epochs, "pares": len(filas), "max_len": MAX_LEN,
               "segundos": res["segundos"], "pasos": res["pasos"], "historial": res["historial"]}
    (OUT_DIR / "orpo_log.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ORPO terminado en {res['segundos']}s ({res['pasos']} pasos) | guardado en {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
