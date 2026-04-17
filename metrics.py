
from __future__ import annotations
from typing import Sequence, Tuple, Union
import math
import torch

TensorLike = Union[torch.Tensor]

def perplexity_from_mean_loss(mean_loss: Union[float, torch.Tensor]) -> float:
    """
    Compute perplexity (PPL) from an average cross-entropy loss.
    """
    if isinstance(mean_loss, torch.Tensor):
        mean_loss_val = float(mean_loss.detach().cpu().item())
    else:
        mean_loss_val = float(mean_loss)
    return float(math.exp(mean_loss_val))


def first_token_max_attention_rate(
    attention_probs_by_layer: Sequence[torch.Tensor],
    *,
    first_token_index: int = 0,
    causal: bool = True,
) -> float:
    """
    Percentage of (query, head) pairs whose most-attended key is the first token.
    """
    if len(attention_probs_by_layer) == 0:
        raise ValueError("attention_probs_by_layer must be non-empty")

    total = 0
    count = 0

    for att in attention_probs_by_layer:
        if att.dim() != 4:
            raise ValueError(f"Expected attention tensor of shape (B,H,T,T), got {tuple(att.shape)}")
        B, H, Tq, Tk = att.shape
        if Tq != Tk:
            raise ValueError(f"Expected square attention over sequence, got Tq={Tq}, Tk={Tk}")
        if not (0 <= first_token_index < Tk):
            raise ValueError(f"first_token_index={first_token_index} out of range for Tk={Tk}")

        att_use = att
        if causal:
            mask = torch.triu(torch.ones((Tq, Tk), device=att.device, dtype=torch.bool), diagonal=1)
            att_use = att.masked_fill(mask.view(1, 1, Tq, Tk), float("-inf"))

        argmax_key = att_use.argmax(dim=-1)  # (B, H, T)
        total += int((argmax_key == first_token_index).sum().item())
        count += B * H * Tq

    return float(total / count)


def hidden_state_kurtosis_by_position(
    hidden_states_by_layer: Sequence[torch.Tensor],
    *,
    eps: float = 1e-12,
    unbiased: bool = False,
) -> torch.Tensor:
    """
    Kurtosis of hidden-state activations across feature dimensions, per token position.
    """
    if len(hidden_states_by_layer) == 0:
        raise ValueError("hidden_states_by_layer must be non-empty")

    hs = []
    for x in hidden_states_by_layer:
        if x.dim() != 3:
            raise ValueError(f"Expected hidden state of shape (B,T,C), got {tuple(x.shape)}")
        hs.append(x)
    X = torch.stack(hs, dim=0)  # (L, B, T, C)

    mu = X.mean(dim=-1, keepdim=True)  # (L, B, T, 1)
    centered = X - mu
    m2 = (centered ** 2).mean(dim=-1)  # (L, B, T)
    m4 = (centered ** 4).mean(dim=-1)  # (L, B, T)
    kurt = m4 / (m2 ** 2 + eps)  # (L, B, T)

    if unbiased:
        C = X.shape[-1]
        if C > 3:
            n = float(C)
            g2 = kurt - 3.0
            factor = (n - 1.0) / ((n - 2.0) * (n - 3.0))
            correction = ((n + 1.0) * g2 + 6.0) * factor
            kurt = correction + 3.0

    return kurt.mean(dim=(0, 1))  # (T,)


def max_abs_activation_by_position(
    hidden_states_by_layer: Sequence[torch.Tensor],
) -> torch.Tensor:
    """
    Maximum absolute hidden-state activation across feature dimensions, per token position.
    """
    if len(hidden_states_by_layer) == 0:
        raise ValueError("hidden_states_by_layer must be non-empty")

    X = torch.stack(hidden_states_by_layer, dim=0)  # (L, B, T, C)
    max_abs = X.abs().amax(dim=-1)  # (L, B, T)
    return max_abs.mean(dim=(0, 1))  # (T,)


def split_first_token_vs_rest(values_by_position: torch.Tensor, *, first_token_index: int = 0) -> Tuple[float, float]:
    """
    Convenience helper: aggregate a per-position metric into (first token, other tokens).
    """
    if values_by_position.dim() != 1:
        raise ValueError(f"Expected 1D tensor (T,), got {tuple(values_by_position.shape)}")
    T = values_by_position.shape[0]
    if not (0 <= first_token_index < T):
        raise ValueError(f"first_token_index={first_token_index} out of range for T={T}")
    first = float(values_by_position[first_token_index].detach().cpu().item())
    if T == 1:
        rest = float("nan")
    else:
        mask = torch.ones((T,), device=values_by_position.device, dtype=torch.bool)
        mask[first_token_index] = False
        rest = float(values_by_position[mask].mean().detach().cpu().item())
    return first, rest


def quantization_ppl_delta(ppl_full: Union[float, torch.Tensor], ppl_quantized: Union[float, torch.Tensor]) -> float:
    """
    Quantization penalty: ΔPPL = PPL(quantized) - PPL(full precision).
    """
    if isinstance(ppl_full, torch.Tensor):
        ppl_full = float(ppl_full.detach().cpu().item())
    if isinstance(ppl_quantized, torch.Tensor):
        ppl_quantized = float(ppl_quantized.detach().cpu().item())
    return float(ppl_quantized - ppl_full)

