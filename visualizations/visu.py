import torch
import math
import torch.nn.functional as F

class AttentionVisualizer:
    def __init__(self):
        self.attention_weights = []
        self.hidden_states     = []
        self._hooks            = []
        self._patched          = []

    def register(self, model):
        for block in model.transformer.h:
            def make_block_hook(block_module):
                def hook_fn(module, input, output):
                    self.hidden_states.append(output[0].detach().cpu()
                                              if isinstance(output, tuple)
                                              else output.detach().cpu())
                return hook_fn
            h = block.register_forward_hook(make_block_hook(block))
            self._hooks.append(h)

        for block in model.transformer.h:
            def make_attn_capture(attn_module):
                original_forward = attn_module.forward
                self._patched.append((attn_module, original_forward))  

                def patched_forward(x):
                    B, T, C = x.size()
                    q, k, v = attn_module.c_attn(x).split(attn_module.n_embd, dim=2)
                    nh = attn_module.n_head
                    hs = C // nh
                    k = k.view(B, T, nh, hs).transpose(1, 2)
                    q = q.view(B, T, nh, hs).transpose(1, 2)
                    v = v.view(B, T, nh, hs).transpose(1, 2)

                    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))

                    if hasattr(attn_module, 'bias') and attn_module.bias is not None:
                        att = att.masked_fill(
                            attn_module.bias[:, :, :T, :T] == 0, float('-inf')
                        )

                    else:
                        causal_mask = torch.tril(torch.ones(T, T, device=att.device)).view(1, 1, T, T)
                        att = att.masked_fill(causal_mask == 0, float('-inf'))

                    if getattr(attn_module, 'use_softmax1', False):
                        att_max = att.detach().max(dim=-1, keepdim=True).values
                        att_max = torch.clamp(att_max, min=0)
                        att_shifted = att - att_max
                        numerator = torch.exp(att_shifted)
                        denominator = torch.exp(-att_max) + numerator.sum(dim=-1, keepdim=True)
                        att_prob = numerator / denominator
                    else:
                        att_prob = F.softmax(att, dim=-1)

                    self.attention_weights.append(att_prob.detach().cpu())

                    att_prob = attn_module.attn_dropout(att_prob)
                    y = att_prob @ v
                    y = y.transpose(1, 2).contiguous().view(B, T, C)
                    y = attn_module.resid_dropout(attn_module.c_proj(y))
                    return y

                attn_module.forward = patched_forward

            make_attn_capture(block.attn)

    def clear(self):
        self.attention_weights = []
        self.hidden_states     = []

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for attn_module, original_forward in self._patched: 
            attn_module.forward = original_forward
        self._patched = []


def compute_mean_attention(attention_weights):
    stacked = torch.stack(attention_weights, dim=0)   # (L, B, nh, T, T)
    mean_att = stacked.mean(dim=(0, 1, 2))            # (T, T)
    return mean_att.numpy()


def compute_mean_hidden(hidden_states):
    stacked = torch.stack(hidden_states, dim=0)       # (L, B, T, C)
    mean_h  = stacked.abs().mean(dim=(0, 1))        
    return mean_h.numpy()
