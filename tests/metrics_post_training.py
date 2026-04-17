
import os
import re
import csv
import json
import math
import argparse
import itertools
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
from model import GPT, GPTConfig 


@dataclass
class MetricConfig:
    model_std_path:  str = "gpt2"   
    model_ours_path: str = r"runs\exp1_compare_20260411_111036\model_ours_weights.pt"
    output_dir:      str = "results/metrics/"
    device:          str = "cuda" if torch.cuda.is_available() else "cpu"
    seed:            int = 42
    seq_len:         int = 1024     

    lambada_samples: int = 500

    hellaswag_samples: int = 500

    blimp_samples: int = 500

    gen_prompt_len:  int = 128      
    gen_output_len:  int = 200      
    gen_n_samples:   int = 20        
    n_gram_rep:      int = 4         

    attn_n_samples:  int = 30
    
    grad_steps:      int = 20


def load_checkpoint(path: str, device: str):

    if path in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}:
        model = GPT.from_pretrained(path, dict(dropout=0.0))
        model.to(device)
        model.eval()
        return model

    ckpt = torch.load(path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = ckpt["config"]
        if not isinstance(cfg, GPTConfig):
            cfg = GPTConfig(**cfg)
        model = GPT(cfg)
        model.load_state_dict(ckpt["model_state_dict"])

    elif isinstance(ckpt, dict) and "transformer.wte.weight" in ckpt:
        vocab_size  = ckpt["transformer.wte.weight"].shape[0]
        n_embd      = ckpt["transformer.wte.weight"].shape[1]
        n_layer     = max(int(k.split(".")[2]) for k in ckpt if k.startswith("transformer.h.")) + 1
        n_head      = {768: 12, 1024: 16, 1280: 20, 1600: 25}.get(n_embd, 12)
        block_size  = ckpt["transformer.wpe.weight"].shape[0]  # ← déduit depuis wpe

        cfg = GPTConfig(
            block_size=block_size, 
            vocab_size=vocab_size,
            n_layer=n_layer, n_head=n_head, n_embd=n_embd,
            dropout=0.0, bias=False, use_softmax1=True
        )
        model = GPT(cfg)
        model.load_state_dict(ckpt)

    else:
        raise ValueError(f"Format inconnu. Clés : {list(ckpt.keys())[:5]}")

    model.to(device)
    model.eval()
    return model    


def patch_model_for_attention(model: GPT):
    patched = []
    for block in model.transformer.h:
        attn = block.attn
        original_forward = attn.forward

        def make_patched(attn_module):
            def patched_forward(x):
                B, T, C = x.size()
                q, k, v = attn_module.c_attn(x).split(attn_module.n_embd, dim=2)
                nh, hs = attn_module.n_head, C // attn_module.n_head
                k = k.view(B, T, nh, hs).transpose(1, 2)
                q = q.view(B, T, nh, hs).transpose(1, 2)
                v = v.view(B, T, nh, hs).transpose(1, 2)

                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
                causal_mask = torch.tril(torch.ones(T, T, device=att.device)).view(1, 1, T, T)
                att = att.masked_fill(causal_mask == 0, float('-inf'))

                if getattr(attn_module, 'use_softmax1', False):
                    att_max = att.detach().max(dim=-1, keepdim=True).values.clamp(min=0)
                    num = torch.exp(att - att_max)
                    den = torch.exp(-att_max) + num.sum(dim=-1, keepdim=True)
                    att_prob = num / den
                else:
                    att_prob = F.softmax(att, dim=-1)

                attn_module._last_attn_weights = att_prob.detach()

                y = attn_module.attn_dropout(att_prob) @ v
                y = y.transpose(1, 2).contiguous().view(B, T, C)
                y = attn_module.resid_dropout(attn_module.c_proj(y))
                return y 

            return patched_forward

        attn.forward = make_patched(attn)
        patched.append((attn, original_forward))

    return patched

def unpatch_model(patched):
    for attn_module, original_forward in patched:
        attn_module.forward = original_forward


def get_autocast(device: str):
    if device == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

def load_lambada(n_samples: int, tokenizer) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("EleutherAI/lambada_openai", split="test")
    ds = ds.select(range(min(n_samples, len(ds))))
    samples = []
    for item in ds:
        text = item["text"]
        words  = text.strip().split()
        target = words[-1].lower()
        context = " ".join(words[:-1])
        samples.append({"context": context, "target": target})
    return samples


@torch.no_grad()
def eval_lambada(model: GPT, cfg: MetricConfig, tokenizer) -> Dict:
    samples    = load_lambada(cfg.lambada_samples, tokenizer)
    ctx        = get_autocast(cfg.device)
    vocab_size = model.config.vocab_size
    block_size = model.config.block_size
    correct    = 0
    total      = 0

    for sample in tqdm(samples, desc="  LAMBADA", leave=False):
        context_ids = tokenizer.encode(sample["context"])
        target_ids  = tokenizer.encode(" " + sample["target"])

        if any(t >= vocab_size for t in target_ids + context_ids):
            continue

        last_target_id = target_ids[-1]
        if last_target_id >= vocab_size:
            continue

        full_ids  = context_ids + target_ids
        input_ids = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0).to(cfg.device)
        input_ids = input_ids[:, -block_size:]  # truncate au block_size

        if input_ids.shape[1] < 1:
            continue

        with ctx:
            logits, _ = model(input_ids)

        pred_id   = logits[0, -1, :].argmax().item()
        pred_word = tokenizer.decode([pred_id]).strip().lower()

        if pred_word == sample["target"]:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    return {"lambada_accuracy": round(accuracy, 4), "lambada_n": total}

def load_hellaswag(n_samples: int) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    ds = ds.select(range(min(n_samples, len(ds))))
    samples = []
    for item in ds:
        ctx      = item["ctx"]
        endings  = item["endings"]
        label    = int(item["label"])
        samples.append({"context": ctx, "endings": endings, "label": label})
    return samples

@torch.no_grad()
def eval_hellaswag(model: GPT, cfg: MetricConfig, tokenizer) -> Dict:
    samples    = load_hellaswag(cfg.hellaswag_samples)
    ctx_amp    = get_autocast(cfg.device)
    vocab_size = model.config.vocab_size
    block_size = model.config.block_size
    correct    = 0
    total      = 0

    for sample in tqdm(samples, desc="  HellaSwag", leave=False):
        scores = []
        for ending in sample["endings"]:
            full_text = sample["context"] + " " + ending
            ids = tokenizer.encode(full_text)

            # ← Filtre tokens hors vocab
            if any(t >= vocab_size for t in ids):
                scores.append(-1e9)
                continue

            ids = ids[-block_size:] 
            if len(ids) < 2:
                scores.append(-1e9)
                continue

            x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0).to(cfg.device)
            y = torch.tensor(ids[1:],  dtype=torch.long).unsqueeze(0).to(cfg.device)

            with ctx_amp:
                logits, _ = model(x)

            if y.max() >= vocab_size:
                scores.append(-1e9)
                continue

            log_probs = F.log_softmax(logits, dim=-1) 
            lp = log_probs.squeeze(0)                  
            y_ids = y[0]                               

            if y_ids.max().item() >= lp.shape[-1] or lp.shape[0] < y_ids.shape[0]:
                scores.append(-1e9)
                continue

            score = lp[range(lp.shape[0]), y_ids].mean().item()
            scores.append(score)


        pred = int(np.argmax(scores))
        if pred == sample["label"]:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    return {"hellaswag_accuracy": round(accuracy, 4), "hellaswag_n": total}


def load_blimp(n_samples: int) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/blimp", "anaphor_gender_agreement", split="train")
    ds = ds.select(range(min(n_samples, len(ds))))
    samples = []
    for item in ds:
        samples.append({
            "good": item["sentence_good"],
            "bad":  item["sentence_bad"],
        })
    return samples

@torch.no_grad()
def score_sequence(model: GPT, text: str, cfg: MetricConfig, tokenizer, ctx_amp) -> float:
    block_size = model.config.block_size
    ids = tokenizer.encode(text)
    ids = ids[-block_size:]
    if len(ids) < 2:
        return -1e9

    x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0).to(cfg.device)
    y = torch.tensor(ids[1:],  dtype=torch.long).unsqueeze(0).to(cfg.device)

    with ctx_amp:
        logits, _ = model(x)

    lp    = F.log_softmax(logits, dim=-1).squeeze(0)  # (T, vocab)
    y_ids = y.squeeze(0)                               # (T,)

    if y_ids.max().item() >= lp.shape[-1] or lp.shape[0] < y_ids.shape[0]:
        return -1e9

    return lp[range(lp.shape[0]), y_ids].mean().item()

@torch.no_grad()
def eval_blimp(model: GPT, cfg: MetricConfig, tokenizer) -> Dict:
    samples = load_blimp(cfg.blimp_samples)
    ctx_amp = get_autocast(cfg.device)
    correct = 0
    total   = 0

    for sample in tqdm(samples, desc="  BLiMP", leave=False):
        s_good = score_sequence(model, sample["good"], cfg, tokenizer, ctx_amp)
        s_bad  = score_sequence(model, sample["bad"],  cfg, tokenizer, ctx_amp)
        if s_good > s_bad:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    return {"blimp_accuracy": round(accuracy, 4), "blimp_n": total}


@torch.no_grad()
def generate_sequences(
    model: GPT,
    prompts: List[torch.Tensor],
    cfg: MetricConfig,
) -> List[List[int]]:
    ctx_amp    = get_autocast(cfg.device)
    block_size = model.config.block_size  
    generated  = []

    for prompt in tqdm(prompts, desc="  Generating", leave=False):
        ids = prompt[:cfg.gen_prompt_len].unsqueeze(0).to(cfg.device)
        for _ in range(cfg.gen_output_len):
            ctx_in = ids[:, -block_size:] 
            with ctx_amp:
                logits, _ = model(ctx_in)
            next_tok = logits[0, -1, :].argmax(dim=-1, keepdim=True).unsqueeze(0)
            ids = torch.cat([ids, next_tok], dim=1)
        gen_tokens = ids[0, cfg.gen_prompt_len:].tolist()
        generated.append(gen_tokens)

    return generated

def repetition_rate(token_lists: List[List[int]], n: int = 4) -> float:
    rates = []
    for tokens in token_lists:
        ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n)]
        if ngrams:
            rates.append(1.0 - len(set(ngrams)) / len(ngrams))
    return float(np.mean(rates)) if rates else 0.0


def distinct_n(token_lists: List[List[int]], n: int) -> float:
    all_ngrams = []
    for tokens in token_lists:
        all_ngrams += [tuple(tokens[i:i+n]) for i in range(len(tokens) - n)]
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def self_bleu(token_lists: List[List[int]], n: int = 4) -> float:
    def ngram_counts(tokens, n):
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n))

    scores = []
    for i, hyp in enumerate(token_lists):
        refs = [s for j, s in enumerate(token_lists) if j != i]
        hyp_counts = ngram_counts(hyp, n)
        if not hyp_counts:
            continue
        ref_union = Counter()
        for ref in refs:
            ref_union |= ngram_counts(ref, n)
        clipped = sum(min(c, ref_union[g]) for g, c in hyp_counts.items())
        precision = clipped / max(sum(hyp_counts.values()), 1)
        scores.append(precision)

    return float(np.mean(scores)) if scores else 0.0


def eval_generation_metrics(
    model: GPT,
    sequences: List[torch.Tensor],
    cfg: MetricConfig,
) -> Dict:
    prompts  = sequences[:cfg.gen_n_samples]
    gen_seqs = generate_sequences(model, prompts, cfg)

    rep  = repetition_rate(gen_seqs, n=cfg.n_gram_rep)
    d1   = distinct_n(gen_seqs, n=1)
    d2   = distinct_n(gen_seqs, n=2)
    sbleu = self_bleu(gen_seqs, n=4)

    return {
        f"rep_rate_{cfg.n_gram_rep}gram": round(rep, 4),
        "distinct_1":  round(d1, 4),
        "distinct_2":  round(d2, 4),
        "self_bleu_4": round(sbleu, 4),
    }


def register_attn_hooks(model: GPT):
    storage, handles = [], []

    def make_hook():
        def hook(module, inp, out):
            # ← Lit les poids stockés par le patch
            if hasattr(module, '_last_attn_weights'):
                storage.append(module._last_attn_weights.cpu())
        return hook

    for _, module in model.named_modules():
        if module.__class__.__name__ == "CausalSelfAttention":
            handles.append(module.register_forward_hook(make_hook()))

    return handles, storage


@torch.no_grad()
def eval_attention_metrics(
    model: GPT,
    sequences: List[torch.Tensor],
    cfg: MetricConfig,
) -> Dict:
    ctx_amp    = get_autocast(cfg.device)
    block_size = model.config.block_size
    
    patched = patch_model_for_attention(model)  # ← patch
    handles, storage = register_attn_hooks(model)

    for seq in sequences[:cfg.attn_n_samples]:
        storage.clear()
        x = seq[:block_size].unsqueeze(0).to(cfg.device)
        with ctx_amp:
            model(x)

    for h in handles:
        h.remove()
    unpatch_model(patched) 

    if not storage:
        print("  [warn] No attention weights captured — skipping attention metrics.")
        return {
            "avg_sink_score":   None,
            "avg_attn_entropy": None,
        }

    sink_scores = []
    entropies   = []

    for layer_attn in storage:        # (B, H, T, T)
        sink = layer_attn[:, :, :, 0].mean().item()
        sink_scores.append(sink)

        A   = layer_attn.clamp(min=1e-9)
        ent = -(A * A.log()).sum(dim=-1).mean().item()
        entropies.append(ent)

    return {
        "avg_sink_score":   round(float(np.mean(sink_scores)), 6),
        "avg_attn_entropy": round(float(np.mean(entropies)), 6),
    }

def effective_rank(matrix: torch.Tensor) -> float:
    with torch.no_grad():
        svd_vals = torch.linalg.svdvals(matrix.float())
    svd_vals = svd_vals[svd_vals > 1e-10]
    if len(svd_vals) == 0:
        return 0.0
    p    = svd_vals / svd_vals.sum()
    ent  = -(p * p.log()).sum().item()
    return math.exp(ent)


def eval_weight_rank(model: GPT) -> Dict:
    ranks = {"wq": [], "wk": [], "wv": [], "wo": []}

    for name, param in model.named_parameters():
        if param.dim() < 2:
            continue
        n = name.lower()
        mat = param.view(param.shape[0], -1)  # flatten to 2D

        if "c_attn" in n:
            d  = mat.shape[0] // 3
            ranks["wq"].append(effective_rank(mat[:d]))
            ranks["wk"].append(effective_rank(mat[d:2*d]))
            ranks["wv"].append(effective_rank(mat[2*d:]))
        elif "c_proj" in n and "attn" in n:
            ranks["wo"].append(effective_rank(mat))

    return {
        "eff_rank_wq": round(float(np.mean(ranks["wq"])), 3) if ranks["wq"] else None,
        "eff_rank_wk": round(float(np.mean(ranks["wk"])), 3) if ranks["wk"] else None,
        "eff_rank_wv": round(float(np.mean(ranks["wv"])), 3) if ranks["wv"] else None,
        "eff_rank_wo": round(float(np.mean(ranks["wo"])), 3) if ranks["wo"] else None,
    }


@torch.no_grad()
def eval_head_collapse(
    model: GPT,
    sequences: List[torch.Tensor],
    cfg,
    dormancy_threshold: float = 0.8,  # tête dormante si sink_score > 0.8
    n_samples: int = 30,
) -> Dict:
    handles, storage = register_attn_hooks(model)  # déjà dans ton code

    for seq in sequences[:n_samples]:
        storage.clear()
        x = seq[:cfg.seq_len].unsqueeze(0).to(cfg.device)
        model(x)

    for h in handles:
        h.remove()

    if not storage:
        return {}

    sink_per_layer_head = []   # shape finale : (n_layer, n_head)

    for layer_attn in storage:          # (B, H, T, T)
        sink = layer_attn[:, :, :, 0].mean(dim=(0, 2))  # (H,)
        sink_per_layer_head.append(sink.numpy())

    sink_matrix = np.array(sink_per_layer_head)  # (n_layer, n_head)

    variance_per_layer = sink_matrix.var(axis=1)   # (n_layer,)
    mean_variance = float(variance_per_layer.mean())

    dormant_mask = sink_matrix > dormancy_threshold
    dormant_ratio = float(dormant_mask.mean())     # global
    dormant_per_layer = dormant_mask.mean(axis=1)  # (n_layer,)
    
    def gini(arr):
        arr = np.sort(arr.flatten())
        n = len(arr)
        index = np.arange(1, n + 1)
        return float((2 * (index * arr).sum()) / (n * arr.sum()) - (n + 1) / n)

    gini_score = gini(sink_matrix)

    return {
        "head_collapse_variance":      round(mean_variance, 6),
        "head_collapse_dormant_ratio": round(dormant_ratio, 4),
        "head_collapse_gini":          round(gini_score, 4),
        "_sink_matrix":                sink_matrix,
        "_dormant_per_layer":          dormant_per_layer,
    }


def plot_head_collapse(stats_std, stats_ours, save_path):
    """
    Heatmap sink score par (couche, tête) pour les deux modèles.
    Rend le collapse visuellement évident.
    """
    m_std  = stats_std.get("_sink_matrix")
    m_ours = stats_ours.get("_sink_matrix")
    if m_std is None or m_ours is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, matrix, title in [
        (axes[0], m_std,  "Softmax  — Sink score par (couche, tête)"),
        (axes[1], m_ours, "Softmax-1 — Sink score par (couche, tête)"),
    ]:
        im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_xlabel("Tête d'attention")
        ax.set_ylabel("Couche")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, label="Attention mass → token 0")

    fig.suptitle("Head Collapse — Têtes dormantes (rouge = dormante)", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

from datasets import load_dataset
def load_wikitext_sequences(cfg: MetricConfig, tokenizer, model: GPT, n: int = 200) -> List[torch.Tensor]:
    block_size = model.config.block_size  # ← dépend du modèle
    ds  = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    txt = "\n\n".join(ds["text"])
    ids = tokenizer.encode(txt)
    seqs = []
    for i in range(0, len(ids) - block_size, block_size):
        seqs.append(torch.tensor(ids[i:i + block_size], dtype=torch.long))
        if len(seqs) >= n:
            break
    return seqs

def write_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv]  Saved → {path}")


def parse_args() -> MetricConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_std_path",  type=str, default="gpt2") 
    parser.add_argument("--model_ours_path", type=str, default=r"runs\exp1_compare_20260411_111036\model_ours_weights.pt")
    parser.add_argument("--output_dir",      type=str, default="results/metrics/")
    parser.add_argument("--device",          type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seq_len",         type=int, default=1024)
    args = parser.parse_args()
    cfg = MetricConfig()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    return cfg


def run_all_metrics(
    model: GPT,
    model_name: str,
    sequences: List[torch.Tensor],
    cfg: MetricConfig,
    tokenizer,
) -> Dict:
    print(f"\n {model_name}")

    result = {"model": model_name}

    print("  [1/6] LAMBADA …")
    result.update(eval_lambada(model, cfg, tokenizer))
    print("  [2/6] HellaSwag …")
    result.update(eval_hellaswag(model, cfg, tokenizer))
    print("  [3/6] BLiMP …")
    result.update(eval_blimp(model, cfg, tokenizer))
    print("  [4/6] Generation metrics (repetition, distinct, self-BLEU) …")
    result.update(eval_generation_metrics(model, sequences, cfg))
    print("  [5/6] Attention entropy + sink score …")
    result.update(eval_attention_metrics(model, sequences, cfg))
    result.update(eval_weight_rank(model))

    return result


def main():
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print("\n[setup] Loading models")
    model_std  = load_checkpoint(cfg.model_std_path,  cfg.device)
    model_ours = load_checkpoint(cfg.model_ours_path, cfg.device)

    print("[setup] Loading WikiText-103 sequences ")
    sequences_std  = load_wikitext_sequences(cfg, tokenizer, model_std,  n=200)
    sequences_ours = load_wikitext_sequences(cfg, tokenizer, model_ours, n=200)

    rows = []
    for model, name, seqs in [
        (model_std,  "softmax",   sequences_std),
        (model_ours, "softmax-1", sequences_ours),
    ]:
        r = run_all_metrics(model, name, seqs, cfg, tokenizer)
        rows.append(r)

    write_csv(os.path.join(cfg.output_dir, "metrics_comparison.csv"), rows)

    print("\n Final Summary")
    all_keys = [k for k in rows[0] if k != "model"]
    print(f"  {'Metric':<28} {'softmax':>12} {'softmax-1':>12}")
    print("  " + "-" * 55)
    std_r  = rows[0]
    ours_r = rows[1]
    for k in all_keys:
        v_std  = std_r.get(k,  "—")
        v_ours = ours_r.get(k, "—")
        print(f"  {k:<28} {str(v_std):>12} {str(v_ours):>12}")

    print(f"\n  Results saved in: {cfg.output_dir}")


if __name__ == "__main__":
    main()