from __future__ import annotations

import csv
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from datasets import load_dataset
import matplotlib.patches as patches

from model import GPT, GPTConfig, OrthoAdam
from metrics import (
    first_token_max_attention_rate,
    hidden_state_kurtosis_by_position,
    max_abs_activation_by_position,
    split_first_token_vs_rest,
)
from visualizations.visu import AttentionVisualizer, compute_mean_attention, compute_mean_hidden


@dataclass
class ExpConfig:
    pretrained_name: str = "gpt2"
    trained_n_layer: Optional[int] = None
    trained_n_head:  Optional[int] = None
    trained_n_embd:  Optional[int] = None

    # Training 
    max_steps = 500       
    batch_size = 8          # per-GPU batch size
    grad_accumulation = 64  # effective = batch_size * grad_accumulation = 512
    seq_len = 256
    learning_rate = 1e-3
    warmup_steps = 500      
    lr_schedule = "cosine"  
    grad_clip = 1.0
    weight_decay = 0.1

    # OrthoAdam parameters
    adam_beta1 = 0.9
    adam_beta2 = 0.999
    adam_eps = 1e-8

    # Eval
    eval_interval = 20      # compute eval each n steps
    eval_steps = 20         # numbers of eval batch to mean
    metric_interval = 20    # compute metrics each n stps
    log_interval = 20

    # Quantisation 
    run_quantisation_eval = True
    quant_eval_batches = 20

    # Analysis 
    analysis_prompts = None

    # Runtime 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    compile = False                
    seed = 42

    # Output
    run_name = "exp1_compare"
    out_root = "runs"

    def __post_init__(self):
        if self.analysis_prompts is None:
            self.analysis_prompts = [
                "The quick brown fox jumps over the lazy dog.",
                "In a shocking finding, scientists discovered a herd of unicorns living in a remote valley.",
                "Attention mechanisms allow neural networks to focus on relevant parts of the input sequence.",
            ]


CFG = ExpConfig()

# Data loading 


def build_data_iterator(cfg: ExpConfig, split: str = "train"):
    """
    Reads local Shakespeare text
    """
    enc = tiktoken.get_encoding("gpt2")

    file_path = os.path.join("data", "shakespeare_char", "input.txt")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} not found. Launch prepare.py first !")
        
    with open(file_path, "r", encoding="utf-8") as f:
        text_data = f.read()

    n = len(text_data)
    if split == "train":
        text_data = text_data[:int(n * 0.9)]
    else:
        text_data = text_data[int(n * 0.9):]

    chunk = cfg.seq_len + 1 

    def _gen():
        ids = enc.encode_ordinary(text_data)
        ids.append(enc.eot_token)
        
        step = chunk * cfg.batch_size
        for i in range(0, len(ids) - step, step):
            batch_ids = ids[i : i + step]
            arr = torch.tensor(batch_ids, dtype=torch.long).view(cfg.batch_size, chunk)
            yield arr[:, :-1], arr[:, 1:]   # x, y

    return _gen()

def get_lr(step: int, cfg: ExpConfig):
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / max(cfg.warmup_steps, 1)
    if cfg.lr_schedule == "constant":
        return cfg.learning_rate
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    return cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress)))


def train_model(cfg: ExpConfig, run_dir: str) :
    """
    Train a GPT-2 model with softmax-1 + OrthoAdam from scratch.
    """
    torch.manual_seed(cfg.seed)
    device = cfg.device

    ref = GPT.from_pretrained(cfg.pretrained_name, dict(dropout=0.0))
    rc  = ref.config
    model_cfg = GPTConfig(
        block_size   = cfg.seq_len,
        vocab_size    = rc.vocab_size,
        n_layer       = cfg.trained_n_layer or rc.n_layer,
        n_head        = cfg.trained_n_head  or rc.n_head,
        n_embd        = cfg.trained_n_embd  or rc.n_embd,
        dropout       = 0.0,
        bias          = False,              
        use_softmax1  = True,
        use_orthoadam = True,
    )
    del ref

    model = GPT(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model: {n_params/1e6:.1f}M parameters")
    print(f"[train] Config: {model_cfg}")

    if cfg.compile and device == "cuda":
        print("[train] Compiling model with torch.compile …")
        model = torch.compile(model)

    # Optimiser
    decay_params     = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params  = [p for n, p in model.named_parameters() if p.dim() < 2]
    param_groups = [
        {"params": decay_params,    "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = OrthoAdam(
        param_groups,
        lr     = cfg.learning_rate,
        betas  = (cfg.adam_beta1, cfg.adam_beta2),
        eps    = cfg.adam_eps,
    )

    train_iter = build_data_iterator(cfg, split="train")
    val_iter   = build_data_iterator(cfg, split="validation")

    ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device == "cuda" else nullcontext()
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()

    # Training loop 
    log_history: List[Dict] = []
    model.train()
    step          = 0
    running_loss  = 0.0
    t0            = time.time()

    print(f"\n[train] Starting: {cfg.max_steps} steps, "
          f"effective batch = {cfg.batch_size * cfg.grad_accumulation}")

    while step < cfg.max_steps:
        # LR update
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(cfg.grad_accumulation):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = build_data_iterator(cfg, split="train")
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accumulation

            loss.backward()
            accum_loss += loss.item()

        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        running_loss += accum_loss
        step += 1

        # Logging 
        if step % cfg.log_interval == 0 or step == 1:
            elapsed = time.time() - t0
            avg_loss = running_loss / cfg.log_interval if step > 1 else running_loss
            running_loss = 0.0
            tokens_per_sec = (
                cfg.log_interval * cfg.batch_size * cfg.grad_accumulation * cfg.seq_len
                / max(elapsed, 1e-6)
            )
            t0 = time.time()
            entry = {"step": step, "train_loss": avg_loss, "lr": lr}
            log_history.append(entry)
            print(f"  step {step:>6}/{cfg.max_steps}  loss={avg_loss:.4f}  "
                  f"lr={lr:.2e}  tok/s={tokens_per_sec:,.0f}")

        # Validation PPL 
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(cfg.eval_steps):
                    try:
                        xv, yv = next(val_iter)
                    except StopIteration:
                        val_iter = build_data_iterator(cfg, split="validation")
                        xv, yv  = next(val_iter)
                    xv, yv = xv.to(device), yv.to(device)
                    with ctx:
                        _, vloss = model(xv, yv)
                    val_losses.append(vloss.item())
            val_loss = float(np.mean(val_losses))
            val_ppl  = float(np.exp(val_loss))
            print(f"  [eval] step={step}  val_loss={val_loss:.4f}  val_PPL={val_ppl:.2f}")
            # attach to last log entry
            if log_history:
                log_history[-1]["val_loss"] = val_loss
                log_history[-1]["val_ppl"]  = val_ppl
            model.train()

    end_event.record()
    if device == "cuda":
        torch.cuda.synchronize()
        total_exec_time = start_event.elapsed_time(end_event) / 1000.0
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        total_exec_time = 0.0
        peak_memory_mb = 0.0

    return model, log_history, total_exec_time, peak_memory_mb

def _autocast_ctx(cfg: ExpConfig):
    if cfg.device == "cuda":
        dt = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dt)
    return nullcontext()


def build_analysis_tokens(cfg: ExpConfig):
    enc = tiktoken.get_encoding("gpt2")
    ids: List[int] = []
    for t in cfg.analysis_prompts:
        ids.extend(enc.encode(t))
        ids.append(enc.eot_token)
    if len(ids) < cfg.seq_len:
        ids = (ids * ((cfg.seq_len // max(len(ids), 1)) + 1))[:cfg.seq_len]
    else:
        ids = ids[:cfg.seq_len]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def collect_internals(
    model: GPT, x: torch.Tensor, cfg: ExpConfig
):
    viz = AttentionVisualizer()
    viz.register(model)
    viz.clear()
    model.eval()
    model.to(cfg.device)
    with torch.no_grad():
        with _autocast_ctx(cfg):
            _ = model(x.to(cfg.device))
    attn = viz.attention_weights
    hids = viz.hidden_states
    viz.remove()
    return attn, hids


def compute_all_metrics(
    attn_layers: List[torch.Tensor],
    hid_layers:  List[torch.Tensor],
):
    rate = first_token_max_attention_rate(attn_layers, first_token_index=0, causal=True)

    k_by_pos = hidden_state_kurtosis_by_position(hid_layers)
    k_first, k_rest = split_first_token_vs_rest(k_by_pos, first_token_index=0)

    m_by_pos = max_abs_activation_by_position(hid_layers)
    m_first, m_rest = split_first_token_vs_rest(m_by_pos, first_token_index=0)

    return {
        "pct_first_token_attn":         round(rate * 100, 2),
        "kurtosis_first_token":          round(k_first, 2),
        "kurtosis_other_tokens":         round(k_rest, 2),
        "max_abs_activation_first":      round(m_first, 2),
        "max_abs_activation_other":      round(m_rest, 2),
    }


def compute_layerwise_metrics(
    attn_layers: List[torch.Tensor],
    hid_layers:  List[torch.Tensor],
) :
    n = len(hid_layers)
    depths = [i / max(n - 1, 1) for i in range(n)]

    # First-token attention rate per layer
    attn_rates = []
    for layer_attn in attn_layers:
        # layer_attn: (B, H, T, T) or (1, H, T, T)
        a = layer_attn[0]  # (H, T, T)
        first_key_is_max = (a.argmax(dim=-1) == 0).float()
        attn_rates.append(first_key_is_max.mean().item())

    # Kurtosis and max abs of first token per layer
    kurt_first, maxabs_first = [], []
    for h in hid_layers:
        h0 = h[0, 0, :]          
        mu = h0.mean()
        diff = h0 - mu
        var  = diff.pow(2).mean()
        k    = (diff.pow(4).mean() / (var.pow(2) + 1e-8)).item()
        kurt_first.append(k)
        maxabs_first.append(h0.abs().max().item())

    return {
        "depth":              depths,
        "attn_rate_per_layer": attn_rates,
        "kurt_first_per_layer": kurt_first,
        "maxabs_first_per_layer": maxabs_first,
    }

def absmax_quantise(tensor: torch.Tensor, bits: int = 8):
    """Per-tensor absmax quantisation (coarse, as in the paper)."""
    q_max = 2 ** (bits - 1) - 1
    scale = tensor.abs().max() / q_max
    q = (tensor / (scale + 1e-12)).round().clamp(-q_max, q_max)
    return q * scale

def zeropoint_quantise_weights(model: GPT, bits: int = 4):
    import copy
    qmodel = copy.deepcopy(model)
    q_max = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for name, param in qmodel.named_parameters():
            if "weight" in name and param.dim() >= 2:
                # per-channel on output dim
                mn = param.data.min(dim=-1, keepdim=True).values
                mx = param.data.max(dim=-1, keepdim=True).values
                scale = (mx - mn) / (2 * q_max + 1e-12)
                zp    = (mn / (scale + 1e-12)).round()
                q     = (param.data / (scale + 1e-12) - zp).round().clamp(-q_max, q_max)
                param.data = (q + zp) * scale
    return qmodel


def eval_ppl(model: GPT, cfg: ExpConfig, n_batches: int = 20):
    model.eval()
    model.to(cfg.device)
    val_iter = build_data_iterator(cfg, split="validation")
    losses = []
    with torch.no_grad():
        with _autocast_ctx(cfg):
            for _ in range(n_batches):
                try:
                    x, y = next(val_iter)
                except StopIteration:
                    break
                x, y = x.to(cfg.device), y.to(cfg.device)
                _, loss = model(x, y)
                losses.append(loss.item())
    return float(np.exp(np.mean(losses))) if losses else float("inf")


def run_quantisation_eval(
    model_std: GPT,
    model_ours: GPT,
    cfg: ExpConfig,
) : 
    rows = []
    nb   = cfg.quant_eval_batches

    print("\n[quant] Evaluating FP16 PPL …")
    ppl_std_fp  = eval_ppl(model_std,  cfg, nb)
    ppl_ours_fp = eval_ppl(model_ours, cfg, nb)

    print("[quant] Building 4-bit quantised models …")
    model_std_q4  = zeropoint_quantise_weights(model_std,  bits=4)
    model_ours_q4 = zeropoint_quantise_weights(model_ours, bits=4)

    print("[quant] Evaluating 4-bit PPL …")
    ppl_std_q4  = eval_ppl(model_std_q4,  cfg, nb)
    ppl_ours_q4 = eval_ppl(model_ours_q4, cfg, nb)

    rows.append({
        "model":        f"{cfg.pretrained_name} (standard)",
        "ppl_fp16":     round(ppl_std_fp,  2),
        "ppl_4bit":     round(ppl_std_q4,  2),
        "delta_4bit":   round(ppl_std_q4  - ppl_std_fp,  2),
    })
    rows.append({
        "model":        f"{cfg.pretrained_name} (softmax-1 + OrthoAdam)",
        "ppl_fp16":     round(ppl_ours_fp, 2),
        "ppl_4bit":     round(ppl_ours_q4, 2),
        "delta_4bit":   round(ppl_ours_q4 - ppl_ours_fp, 2),
    })
    return rows

def benchmark_optimizer(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    train_iter,
    cfg: ExpConfig,
    num_steps: int = 50
) :
    device = cfg.device
    model.train()
    model.to(device)
    val_iter = build_data_iterator(cfg, split="validation")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    ctx = _autocast_ctx(cfg)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)
    if device == "cuda":
        torch.cuda.synchronize()
    start_event.record()

    log_history  : List[Dict] = []
    running_loss  = 0.0
    t0            = time.time()

    for step in range(1, num_steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = build_data_iterator(cfg, split="train")
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Logging
        if step % cfg.log_interval == 0 or step == 1:
            avg_loss = running_loss / cfg.log_interval if step > 1 else running_loss
            running_loss = 0.0
            entry = {"step": step, "train_loss": avg_loss}
            log_history.append(entry)
            print(f"  [adam] step {step:>6}/{num_steps}  loss={avg_loss:.4f}")

        # Validation PPL
        if step % cfg.eval_interval == 0 or step == num_steps:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(cfg.eval_steps):
                    try:
                        xv, yv = next(val_iter)
                    except StopIteration:
                        val_iter = build_data_iterator(cfg, split="validation")
                        xv, yv  = next(val_iter)
                    xv, yv = xv.to(device), yv.to(device)
                    with ctx:
                        _, vloss = model(xv, yv)
                    val_losses.append(vloss.item())
            val_loss = float(np.mean(val_losses))
            val_ppl  = float(np.exp(val_loss))
            print(f"  [adam eval] step={step}  val_loss={val_loss:.4f}  val_PPL={val_ppl:.2f}")
            if log_history:
                log_history[-1]["val_loss"] = val_loss
                log_history[-1]["val_ppl"]  = val_ppl
            model.train()

    end_event.record()
    if device == "cuda":
        torch.cuda.synchronize()
        exec_time   = start_event.elapsed_time(end_event) / 1000.0
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        exec_time   = 0.0
        peak_mem_mb = 0.0

    return log_history, exec_time, peak_mem_mb


PAPER_BLUE  = "#2166ac"
PAPER_RED   = "#d6604d"
PAPER_GREEN = "#4dac26"

def _save(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {os.path.basename(path)}")

def plot_figure1a(mean_att_std, mean_att_s1, save_path: str):
    def normalize(mat):
        mat = np.clip(mat, 0, None)
        vmax = mat.max()
        if vmax > 0:
            mat = mat / vmax
        return mat

    mat_std = normalize(mean_att_std)
    mat_s1  = normalize(mean_att_s1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    titles = ["Standard (pretrained)", "Softmax-1 + OrthoAdam"]

    for ax, mat, title in zip(axes, [mat_std, mat_s1], titles):
        seq_len = mat.shape[0]
        im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       interpolation="nearest", origin="upper")
        ax.set_xlabel("Key Position", fontsize=10)
        ax.set_ylabel("Query Position", fontsize=10)
        ax.set_title(title, fontsize=11)

        # slight space to visualize fisrt token attention
        ax.set_xlim(-2, seq_len - 0.5)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    _save(fig, save_path)

def plot_figure1b(mean_hid_std, mean_hid_s1, save_path: str):
    
    def prep(mat):
        return np.log10(np.abs(mat) + 1e-6)

    mat_std = prep(mean_hid_std)
    mat_s1  = prep(mean_hid_s1)

    vmin = min(mat_std.min(), mat_s1.min())
    vmax = max(mat_std.max(), mat_s1.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # horizontal
    titles = ["Standard (pretrained)", "Softmax-1 + OrthoAdam"]

    for ax, mat, title in zip(axes, [mat_std, mat_s1], titles):
        im = ax.imshow(mat, aspect="auto", cmap="Blues",
                       vmin=vmin, vmax=vmax,
                       interpolation="nearest", origin="upper")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Channel ID", fontsize=10)
        ax.set_ylabel("Token Position", fontsize=10)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("log₁₀ |activation|", fontsize=9)
        cbar.set_ticks([-1, 0, 1, 2, 3])
        cbar.set_ticklabels(["10⁻¹", "10⁰", "10¹", "10²", "10³"])

    plt.tight_layout()
    _save(fig, save_path)


def plot_training_curves(log_history: List[Dict], save_path: str):
    steps      = [e["step"]       for e in log_history]
    train_loss = [e["train_loss"] for e in log_history]

    val_steps = [e["step"]    for e in log_history if "val_loss" in e]
    val_loss  = [e["val_loss"] for e in log_history if "val_loss" in e]
    val_ppl   = [e["val_ppl"]  for e in log_history if "val_ppl"  in e]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Training loss
    axes[0].plot(steps, train_loss, color=PAPER_BLUE, lw=1.5, label="train loss")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss (softmax-1 + OrthoAdam)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Validation PPL
    if val_steps:
        axes[1].plot(val_steps, val_ppl, color=PAPER_RED, lw=1.5, marker="o",
                     markersize=4, label="val PPL")
        axes[1].set_xlabel("Training Step")
        axes[1].set_ylabel("Perplexity")
        axes[1].set_title("Validation Perplexity (softmax-1 + OrthoAdam)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No validation data", ha="center", va="center",
                     transform=axes[1].transAxes)

    fig.tight_layout()
    _save(fig, save_path)


def plot_layerwise(lw_std: Dict, lw_ours: Dict, save_path_prefix: str):
    pairs = [
        ("attn_rate_per_layer",   "Proportion with Max Attention on Token 1",
         "Layerwise First-Token Attention Dominance", False),
        ("kurt_first_per_layer",  "Activation Kurtosis (first token)",
         "Layerwise Activation Kurtosis",             True),
        ("maxabs_first_per_layer","Max |Activation| (first token)",
         "Layerwise Max Absolute Activation",         True),
    ]
    suffixes = ["_attention", "_kurtosis", "_maxabs"]

    for (key, ylabel, title, log_scale), suffix in zip(pairs, suffixes):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(lw_std["depth"],  lw_std[key],  color=PAPER_BLUE, lw=2,
                marker="x", markersize=5, label="Standard (pretrained)")
        ax.plot(lw_ours["depth"], lw_ours[key], color=PAPER_RED,  lw=2,
                linestyle="--", marker="o", markersize=4,
                label="Softmax-1 + OrthoAdam ")
        ax.set_xlabel("Normalised Depth")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        if log_scale:
            ax.set_yscale("log")
        fig.tight_layout()
        _save(fig, save_path_prefix + suffix + ".png")


def plot_metrics_bar(metrics_std: Dict, metrics_ours: Dict, save_path: str):
    keys = [
        "pct_first_token_attn",
        "kurtosis_first_token",
        "kurtosis_other_tokens",
        "max_abs_activation_first",
        "max_abs_activation_other",
    ]
    labels = [
        "% First Attn",
        "Kurtosis\n(first tok)",
        "Kurtosis\n(other tok)",
        "Max |Act|\n(first tok)",
        "Max |Act|\n(other tok)",
    ]
    std_vals  = [metrics_std[k]  for k in keys]
    ours_vals = [metrics_ours[k] for k in keys]

    x   = np.arange(len(keys))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w/2, std_vals,  w, label="Standard",             color=PAPER_BLUE, alpha=0.85)
    ax.bar(x + w/2, ours_vals, w, label="Softmax-1 + OrthoAdam", color=PAPER_RED,  alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("Value (log scale)")
    ax.set_title("Key Metrics: Standard vs Softmax-1 + OrthoAdam")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)


def plot_optimizer_comparison(log_history_adam, log_history_ortho, save_path: str):

    steps_adam  = [e['step'] for e in log_history_adam]
    losses_adam = [e['train_loss'] for e in log_history_adam]

    steps_ortho  = [e['step'] for e in log_history_ortho]
    losses_ortho = [e['train_loss'] for e in log_history_ortho]

    val_steps_adam  = [e['step'] for e in log_history_adam  if 'val_ppl' in e]
    val_ppl_adam    = [e['val_ppl']  for e in log_history_adam  if 'val_ppl' in e]

    val_steps_ortho = [e['step'] for e in log_history_ortho if 'val_ppl' in e]
    val_ppl_ortho   = [e['val_ppl']  for e in log_history_ortho if 'val_ppl' in e]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(steps_adam,  losses_adam,  label="Adam",      linewidth=1.5, alpha=0.85)
    axes[0].plot(steps_ortho, losses_ortho, label="OrthoAdam", linewidth=1.5, alpha=0.85)
    axes[0].set_xlabel("Step", fontsize=11)
    axes[0].set_ylabel("Train Loss", fontsize=11)
    axes[0].set_title("Training Loss", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(val_steps_adam,  val_ppl_adam,  label="Adam",      linewidth=1.5, alpha=0.85, marker='o', markersize=4)
    axes[1].plot(val_steps_ortho, val_ppl_ortho, label="OrthoAdam", linewidth=1.5, alpha=0.85, marker='o', markersize=4)
    axes[1].set_xlabel("Step", fontsize=11)
    axes[1].set_ylabel("Validation Perplexity", fontsize=11)
    axes[1].set_title("Validation PPL", fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Adam vs OrthoAdam — Training Comparison", fontsize=13, y=1.02)
    plt.tight_layout()
    _save(fig, save_path)

def write_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)
        
    print(f"  [csv] Saved {os.path.basename(path)}")

def main():
    cfg = CFG
    torch.manual_seed(cfg.seed)

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.out_root, f"{cfg.run_name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Run dir : {run_dir}")
    print(f"  Device  : {cfg.device}  |  dtype : {cfg.dtype}")
    print(f"{'='*60}\n")

    print("[1/5] Loading pretrained model …")
    model_std = GPT.from_pretrained(cfg.pretrained_name, dict(dropout=0.0))
    model_std.crop_block_size(cfg.seq_len)
    model_std.config.use_softmax1 = False
    model_std.eval()

    print("\n[2/5] Training model with softmax-1 + OrthoAdam …")
    model_ours, log_history, time_ortho, mem_ortho = train_model(cfg, run_dir)
    model_ours.eval()

    weights_path = os.path.join(run_dir, "model_ours_weights.pt")
    torch.save({
        'model_state_dict': model_ours.state_dict(),
        'config': model_ours.config,
        'losses': [entry['train_loss'] for entry in log_history],          # ← train_loss
        'val_losses': [entry['val_loss'] for entry in log_history if 'val_loss' in entry],  # ← toutes les val
        'log_history': log_history,  # ← tout brut en bonus
    }, weights_path)

    print("\n[3/5] Collecting internal activations …")
    x_analysis = build_analysis_tokens(cfg)

    att_std,  hid_std  = collect_internals(model_std,  x_analysis, cfg)
    att_ours, hid_ours = collect_internals(model_ours, x_analysis, cfg)

    print("\n[4/5] Computing metrics …")
    metrics_std  = compute_all_metrics(att_std,  hid_std)
    metrics_ours = compute_all_metrics(att_ours, hid_ours)
    lw_std       = compute_layerwise_metrics(att_std,  hid_std)
    lw_ours      = compute_layerwise_metrics(att_ours, hid_ours)

    print("\n── Metrics (Table 2 style) ──────────────────────────────────────")
    print(f"{'Metric':<38} {'Standard':>12} {'S1+OA':>12}")
    print("-" * 64)
    for k in metrics_std:
        print(f"  {k:<36} {metrics_std[k]:>12.2f} {metrics_ours[k]:>12.2f}")

    table2_rows = [
        {"variant": "standard (pretrained)",          **metrics_std},
        {"variant": "softmax-1 + OrthoAdam (trained)", **metrics_ours},
    ]
    write_csv(os.path.join(run_dir, "metrics_table2.csv"), table2_rows)

    write_csv(os.path.join(run_dir, "training_log.csv"), log_history)

    if cfg.run_quantisation_eval:
        print("\n[4b] Running quantisation evaluation (Table 1) …")
        quant_rows = run_quantisation_eval(model_std, model_ours, cfg)
        write_csv(os.path.join(run_dir, "quantisation_table1.csv"), quant_rows)
        print("\n── Quantisation (Table 1 style) ──────────────────────────────")
        print(f"{'Model':<42} {'FP16':>8} {'4-bit':>10} {'Δ':>10}")
        print("-" * 72)
        for r in quant_rows:
            print(f"  {r['model']:<40} {r['ppl_fp16']:>8.1f} {r['ppl_4bit']:>10.1f} {r['delta_4bit']:>10.1f}")

    print("\n[5/5] Generating plots …")

    x_analysis = x_analysis.to(cfg.device)

    att_std,  hid_std  = collect_internals(model_std,  x_analysis, cfg)
    att_ours, hid_ours = collect_internals(model_ours, x_analysis, cfg)

    mean_att_std  = compute_mean_attention(att_std)
    mean_att_ours = compute_mean_attention(att_ours)
    mean_hid_std  = compute_mean_hidden(hid_std)
    mean_hid_ours = compute_mean_hidden(hid_ours)
    
    plot_figure1a(
        mean_att_std, mean_att_ours,
        os.path.join(run_dir, "figure_1a_attention.png"),
    )
    plot_figure1b(
        mean_hid_std, mean_hid_ours,
        os.path.join(run_dir, "figure_1b_hidden_states.png"),
    )
    plot_training_curves(
        log_history,
        os.path.join(run_dir, "figure_training_curves.png"),
    )
    plot_layerwise(
        lw_std, lw_ours,
        os.path.join(run_dir, "figure_layerwise"),
    )
    plot_metrics_bar(
        metrics_std, metrics_ours,
        os.path.join(run_dir, "figure_metrics_bar.png"),
    )

    with open(os.path.join(run_dir, "run_config.txt"), "w") as f:
        for k, v in asdict(cfg).items():
            f.write(f"{k} = {v}\n")

    print(f"\n{'='*60}")
    print(f"  All outputs written to: {run_dir}")
    print(f"{'='*60}\n")


    print("\n[6/6] Saving model weights …")
    
    weights_path = os.path.join(run_dir, "model_ours_weights.pt")
    torch.save(model_ours.state_dict(), weights_path)
    
    print(f"  [save] Weights saved to {weights_path}")

    print("\n[7/7] Running Optimizer Benchmark (Ablation Study) …")
        
    bench_cfg = GPTConfig(
        block_size=cfg.seq_len, vocab_size=model_std.config.vocab_size,
        n_layer=cfg.trained_n_layer or model_std.config.n_layer,
        n_head=cfg.trained_n_head or model_std.config.n_head,
        n_embd=cfg.trained_n_embd or model_std.config.n_embd,
        dropout=0.0, bias=False, use_softmax1=False, use_orthoadam=False
    )

    torch.manual_seed(cfg.seed)
    model_adam = GPT(bench_cfg).to(cfg.device)
    optim_adam = torch.optim.Adam(model_adam.parameters(), lr=cfg.learning_rate)
    train_iter_adam = build_data_iterator(cfg, split="train")
    print(f"  -> Profiling Adam ({cfg.max_steps} steps to match main run)...")
    log_history_adam, time_adam, mem_adam = benchmark_optimizer(
    model_adam, optim_adam, train_iter_adam, cfg, num_steps=cfg.max_steps
    )

    adam_ckpt_path = os.path.join(run_dir, "model_adam.pt")
    torch.save({
        'model_state_dict': model_adam.state_dict(),
        'config': bench_cfg,
        'log_history': log_history_adam,
        'losses':     [e['train_loss'] for e in log_history_adam],
        'val_losses': [e['val_loss']   for e in log_history_adam if 'val_loss' in e],
    }, adam_ckpt_path)

    optimizer_rows = [
        {
            "optimizer":    "Adam",
            "num_steps":    cfg.max_steps,
            "total_time_s": round(time_adam, 4),
            "peak_vram_mb": round(mem_adam, 4),
            "final_loss":   round(log_history_adam[-1]["train_loss"], 6) if log_history_adam else None,
        },
        {
            "optimizer":    "OrthoAdam",
            "num_steps":    cfg.max_steps,
            "total_time_s": round(time_ortho, 4),
            "peak_vram_mb": round(mem_ortho, 4),
            "final_loss":   round(log_history[-1]["train_loss"], 6) if log_history else None,
        },
    ]
    write_csv(os.path.join(run_dir, "optimizer_benchmark.csv"), optimizer_rows)

    print(f"\n  Profiling Results ({cfg.max_steps} steps)")
    print(f"  {'Optimizer':<15} | {'Total Time (s)':<15} | {'Peak VRAM (MB)':<15}")
    print(f"  {'-'*52}")
    print(f"  {'Adam':<15} | {time_adam:<15.2f} | {mem_adam:<15.2f}")
    print(f"  {'OrthoAdam':<15} | {time_ortho:<15.2f} | {mem_ortho:<15.2f}")

    plot_optimizer_comparison(
    log_history_adam,
    log_history,  
    os.path.join(run_dir, "figure_optimizer_comparison.png"),
)
    print("End of exp")

if __name__ == "__main__":
    main()