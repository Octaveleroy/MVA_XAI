
import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


class OrthoAdam(torch.optim.Optimizer):
    """
    OrthoAdam with 3 differents manner to handle it : 
    - block : block wise QR decomposition
    - hadamard : memory friendly 
    - full : full QR decomposition 
    """
    def __init__(self,
                 params,
                 lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8,
                 weight_decay: float = 0.0,
                 transform_mode: str = "block", 
                 block_size: int = 128):
        
        if transform_mode not in ["full", "block", "hadamard"]:
            raise ValueError(f"transform_mode must be 'full', 'block' or 'hadamard'. Not : {transform_mode}")
            
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, 
                        transform_mode=transform_mode, block_size=block_size)
        super().__init__(params, defaults)

    
    @staticmethod
    def _random_orthogonal_full(n: int, device, dtype):
        """
        QR decomposition to have rotation 
        """
        A = torch.randn(n, n, device=device, dtype=dtype)
        Q, R = torch.linalg.qr(A)
        sign = torch.sign(torch.diag(R))
        return Q * sign.unsqueeze(0)

    @staticmethod
    def _random_orthogonal_blocks(n: int, block_size: int, device, dtype):
        """
        Orthogonal blocks decomposition
        """
        num_blocks = n // block_size
        rem = n % block_size
        
        Q_main = None
        if num_blocks > 0:
            # Create num_blocks random matrix of block size and QR on it. 
            A = torch.randn(num_blocks, block_size, block_size, device=device, dtype=dtype)
            Q, R = torch.linalg.qr(A)
            sign = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
            Q_main = Q * sign.unsqueeze(-2)
            
        Q_rem = None
        if rem > 0:
            # Remaining get also a matrix
            A_rem = torch.randn(rem, rem, device=device, dtype=dtype)
            Q_r, R_r = torch.linalg.qr(A_rem)
            sign_r = torch.sign(torch.diag(R_r))
            Q_rem = Q_r * sign_r.unsqueeze(0)
            
        return Q_main, Q_rem

    @staticmethod
    def _rotate_blocks(Q_main, Q_rem, x_flat, block_size: int, transpose: bool = False):
        """Decomposition with rotating block"""
        n = x_flat.shape[0]
        num_blocks = n // block_size
        rem = n % block_size
        out_parts = []
        
        if num_blocks > 0:
            x_main = x_flat[:num_blocks * block_size].view(num_blocks, block_size, -1)
            Q = Q_main.mT if transpose else Q_main 
            out_main = torch.bmm(Q, x_main).view(num_blocks * block_size, -1)
            out_parts.append(out_main)
            
        if rem > 0:
            x_rem = x_flat[num_blocks * block_size:]
            Q = Q_rem.T if transpose else Q_rem
            out_rem = Q @ x_rem
            out_parts.append(out_rem)
            
        return torch.cat(out_parts, dim=0)
    

    @staticmethod
    def _fwht_2d(x: torch.Tensor) -> torch.Tensor:
        """
        Fast Walsh-Hadamard Transform on first dimension x. 
        """
        P, M = x.shape
        out = x.clone()
        h = 1
        while h < P:
            out = out.view(P // (2 * h), 2, h, M)
            even = out[:, 0, :, :].clone()
            odd = out[:, 1, :, :].clone()
            out[:, 0, :, :] = even + odd
            out[:, 1, :, :] = even - odd
            h *= 2
        
        return out.view(P, M) / math.sqrt(P)



    @torch.no_grad()
    def step(self, closure=None):
        """Step of optim"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            mode = group["transform_mode"]
            block_size = group["block_size"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                
                n = p.shape[0]
                m = p.numel() // n 

                if len(state) == 0:
                    state["step"] = 0
                    
                    if mode == "hadamard":
                        P = 2 ** math.ceil(math.log2(n))
                        state["P"] = P
                        state["exp_avg"] = torch.zeros(P, m, device=p.device, dtype=p.dtype)
                        state["exp_avg_sq"] = torch.zeros(P, m, device=p.device, dtype=p.dtype)
                    else:
                        state["exp_avg"] = torch.zeros(n, m, device=p.device, dtype=p.dtype)
                        state["exp_avg_sq"] = torch.zeros(n, m, device=p.device, dtype=p.dtype)
                        
                        if mode == "full":
                            if n > 8192:
                                print(f" Possible crash with size {n} !")
                            state["Q"] = self._random_orthogonal_full(n, p.device, p.dtype)
                        elif mode == "block":
                            state["Q_main"], state["Q_rem"] = self._random_orthogonal_blocks(n, block_size, p.device, p.dtype)

                state["step"] += 1
                t = state["step"]

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                grad_flat = grad.view(n, m)

                if mode == "full":
                    Q = state["Q"]
                    g_bar = Q @ grad_flat
                elif mode == "block":
                    g_bar = self._rotate_blocks(state["Q_main"], state["Q_rem"], grad_flat, block_size, transpose=False)
                elif mode == "hadamard":
                    P = state["P"]
                    if P > n:
                        pad = torch.zeros(P - n, m, device=p.device, dtype=p.dtype)
                        grad_padded = torch.cat([grad_flat, pad], dim=0)
                    else:
                        grad_padded = grad_flat
                    g_bar = self._fwht_2d(grad_padded)

                exp_avg.mul_(beta1).add_(g_bar, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_bar, g_bar, value=1.0 - beta2)

                m_hat = exp_avg / (1.0 - beta1 ** t)
                v_hat = exp_avg_sq / (1.0 - beta2 ** t)
                s_bar = m_hat / (v_hat.sqrt() + eps)

                if mode == "full":
                    Q = state["Q"]
                    s = Q.T @ s_bar
                elif mode == "block":
                    s = self._rotate_blocks(state["Q_main"], state["Q_rem"], s_bar, block_size, transpose=True)
                elif mode == "hadamard":
                    s_padded = self._fwht_2d(s_bar)
                    s = s_padded[:n, :] 

                s = s.view_as(p)

                if wd != 0.0:
                    s = s.add(p, alpha=wd)

                p.add_(s, alpha=-lr)

        return loss


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flag pour choisir softmax-1 ou softmax standard
        self.use_softmax1 = getattr(config, 'use_softmax1', False)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash or self.use_softmax1:
            self.flash = False
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))
            if self.use_softmax1:
                print("INFO: using softmax-1 attention (manual mode)")
            else:
                print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")

    def softmax1(self, att):
        """
        softmax-1(xi) = exp(xi) / (1 + sum(exp(xj)))
        """
        att_max = att.detach().max(dim=-1, keepdim=True).values
        att_max = torch.clamp(att_max, min=0)     
        att_shifted = att - att_max                
        numerator = torch.exp(att_shifted)
        denominator = torch.exp(-att_max) + numerator.sum(dim=-1, keepdim=True)
        return numerator / denominator

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))

            if self.use_softmax1:
                att = self.softmax1(att)   
            else:
                att = F.softmax(att, dim=-1) 

            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    use_softmax1: bool = False
    use_orthoadam: bool = False
    type_orthoadam:str = "block"


class GPT(nn.Module):

    def __init__(self, config : GPTConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.transformer.wte.weight = self.lm_head.weight

        # init all weights
        self.apply(self._init_weights)
        
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):


        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()  if p.requires_grad}


        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]


        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")

        if self.config.use_orthoadam: 
            optimizer = OrthoAdam(optim_groups,lr=learning_rate,betas=betas)
            print("using OrthoAdam")
        else: 
            # Create AdamW optimizer and use the fused version if it is available
            fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
            use_fused = fused_available and device_type == 'cuda'
            extra_args = dict(fused=True) if use_fused else dict()
            optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
            print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
