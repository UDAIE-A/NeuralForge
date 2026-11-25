import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from typing import List, Optional, Tuple, Union

from .config import ModelConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension: (x1, x2) -> (-x2, x1)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to (B, n_heads, T, d_head) tensor.

    cos/sin are (T, d_head) and broadcast over batch and heads.
    """
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin


# Dtypes selectable from the command line / web UI. "auto" means "no cast" - the model
# keeps whatever precision the checkpoint was trained in, which is what every
# pre-existing checkpoint wants.
DTYPES = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name) -> Optional[torch.dtype]:
    """Turn "fp16"/"bf16"/"fp32"/"auto" into a torch dtype, or None for no cast.

    An unknown value returns None rather than raising, so a typo in a config or a web
    request degrades to the checkpoint's own precision instead of killing a server.
    """
    if name is None:
        return None
    key = str(name).strip().lower()
    if key in ("auto", "", "none", "default"):
        return None
    return DTYPES.get(key)


def resolve_kv_mode(name) -> Union[str, torch.dtype, None]:
    """Resolve kv_dtype setting into 'int8', a torch.dtype, or None."""
    if name is None:
        return None
    key = str(name).strip().lower()
    if key in ("int8", "q8", "q8_0"):
        return "int8"
    return resolve_dtype(key)


class LayerKVCache:
    """Pre-allocated growing KV cache for one attention layer.

    Replaces per-token torch.cat reallocation (O(T^2) memory traffic) with chunked
    geometric growth (Strata --kv-grow style), optional symmetric int8 quantization
    (halving KV VRAM vs fp16), and optional pinned CPU RAM offloading (Strata
    --kv-streaming style). Supports O(1) rollback via truncate() for speculative
    decoding.
    """

    def __init__(self, kv_mode: Union[str, torch.dtype, None] = None,
                 offload: bool = False, initial_cap: int = 128):
        self.kv_mode = kv_mode
        self.offload = offload
        self.initial_cap = max(16, initial_cap)
        self.seq_len = 0
        self.cap = 0
        self.k_buf: Optional[torch.Tensor] = None
        self.v_buf: Optional[torch.Tensor] = None
        self.k_scale: Optional[torch.Tensor] = None
        self.v_scale: Optional[torch.Tensor] = None

    @staticmethod
    def _quantize_int8(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = (t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0).to(torch.float16)
        q = torch.clamp(torch.round(t / scale.to(t.dtype)), -127, 127).to(torch.int8)
        return q, scale

    def _alloc(self, B: int, H: int, cap: int, D: int, act_dtype: torch.dtype, device: torch.device):
        store_device = torch.device("cpu") if self.offload else device
        pin = self.offload and device.type == "cuda"
        if self.kv_mode == "int8":
            k_buf = torch.empty((B, H, cap, D), dtype=torch.int8, device=store_device, pin_memory=pin)
            v_buf = torch.empty((B, H, cap, D), dtype=torch.int8, device=store_device, pin_memory=pin)
            k_scale = torch.empty((B, H, cap, 1), dtype=torch.float16, device=store_device, pin_memory=pin)
            v_scale = torch.empty((B, H, cap, 1), dtype=torch.float16, device=store_device, pin_memory=pin)
            return k_buf, v_buf, k_scale, v_scale
        store_dtype = self.kv_mode if isinstance(self.kv_mode, torch.dtype) else act_dtype
        k_buf = torch.empty((B, H, cap, D), dtype=store_dtype, device=store_device, pin_memory=pin)
        v_buf = torch.empty((B, H, cap, D), dtype=store_dtype, device=store_device, pin_memory=pin)
        return k_buf, v_buf, None, None

    def _ensure_cap(self, needed: int, B: int, H: int, D: int,
                    act_dtype: torch.dtype, device: torch.device):
        if self.k_buf is not None and needed <= self.cap:
            return
        new_cap = max(self.initial_cap, needed)
        if self.cap > 0:
            new_cap = max(new_cap, self.cap * 2)
        k_new, v_new, ks_new, vs_new = self._alloc(B, H, new_cap, D, act_dtype, device)
        if self.seq_len > 0 and self.k_buf is not None:
            k_new[:, :, :self.seq_len, :].copy_(self.k_buf[:, :, :self.seq_len, :])
            v_new[:, :, :self.seq_len, :].copy_(self.v_buf[:, :, :self.seq_len, :])
            if ks_new is not None and self.k_scale is not None:
                ks_new[:, :, :self.seq_len, :].copy_(self.k_scale[:, :, :self.seq_len, :])
                vs_new[:, :, :self.seq_len, :].copy_(self.v_scale[:, :, :self.seq_len, :])
        self.k_buf, self.v_buf = k_new, v_new
        self.k_scale, self.v_scale = ks_new, vs_new
        self.cap = new_cap

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append (B, H, T_new, D) keys/values and return full (k, v) in k_new's dtype & device."""
        B, H, T_new, D = k_new.shape
        device = k_new.device
        act_dtype = k_new.dtype
        end = self.seq_len + T_new
        self._ensure_cap(end, B, H, D, act_dtype, device)

        s = self.seq_len
        if self.kv_mode == "int8":
            kq, ks = self._quantize_int8(k_new)
            vq, vs = self._quantize_int8(v_new)
            self.k_buf[:, :, s:end, :].copy_(kq, non_blocking=self.offload)
            self.v_buf[:, :, s:end, :].copy_(vq, non_blocking=self.offload)
            self.k_scale[:, :, s:end, :].copy_(ks, non_blocking=self.offload)
            self.v_scale[:, :, s:end, :].copy_(vs, non_blocking=self.offload)
        else:
            store_dtype = self.k_buf.dtype
            self.k_buf[:, :, s:end, :].copy_(k_new.to(store_dtype), non_blocking=self.offload)
            self.v_buf[:, :, s:end, :].copy_(v_new.to(store_dtype), non_blocking=self.offload)

        self.seq_len = end
        if self.kv_mode == "int8":
            kq_all = self.k_buf[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
            ks_all = self.k_scale[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
            vq_all = self.v_buf[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
            vs_all = self.v_scale[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
            return kq_all * ks_all, vq_all * vs_all
        k_all = self.k_buf[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
        v_all = self.v_buf[:, :, :end, :].to(device=device, dtype=act_dtype, non_blocking=self.offload)
        return k_all, v_all

    def truncate(self, new_len: int):
        """Roll back cached sequence length (O(1), used on speculative draft rejection)."""
        self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def size(self, dim: int) -> int:
        if dim == 2:
            return self.seq_len
        if self.k_buf is None:
            return 0
        return self.k_buf.size(dim)


class BitLinear(nn.Module):
    """nn.Linear whose weights are ternary {-1, 0, +1} in the forward pass.

    Ternary rather than binary because b1.58 showed the runtime cost of recomputing the per-group
    absmean outweighed the extra bit. Scaling is per output column, which is what the reference
    implementation uses and keeps the quantiser cheap.

    The straight-through estimator is the whole trick: round() has no useful gradient, so the
    backward pass uses the identity around it and the full-precision weights still receive the
    gradient they would have received from a dense layer. That is what lets a ternary network be
    TRAINED rather than merely quantised - and why an existing fp16 checkpoint cannot be converted
    after the fact.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        scale = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        wq = torch.clamp(torch.round(w / scale), -1.0, 1.0)
        # DEQUANTISE before the matmul. Ternary values carry no magnitude of their own,
        # so the per-column absmean has to be multiplied back in: b1.58 computes
        # w_deq = quantize(w) * scale. Omitting that multiplication is a silent 43x
        # weight blow-up (|w|mean 0.016 -> 0.69, activations 0.18 -> 7.5 at d_model=128),
        # which compounds across blocks until the residual stream overflows fp16
        # autocast and the loss goes NaN - measured: 7 steps on a 4-layer tiny model,
        # while fp32 stayed clean for 40.
        wd = wq * scale
        wd = w + (wd - w).detach()          # straight-through estimator
        return F.linear(x, wd, self.bias)


def _linear(cfg: "ModelConfig", d_in: int, d_out: int) -> nn.Module:
    """The only place a Linear is built, so the flag cannot be forgotten in one block."""
    if getattr(cfg, "quantize", False):
        return BitLinear(d_in, d_out, bias=False)
    return nn.Linear(d_in, d_out, bias=False)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with causal masking."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.d_model = config.d_model
        self.dropout_p = config.dropout
        # Storage precision for the KV cache. None = keep it in the activation dtype,
        # which is already what happens (a half() model emits half caches) - so this
        # only buys anything when it is SMALLER than the activations ("int8" halves fp16).
        self.kv_dtype = resolve_kv_mode(getattr(config, "kv_dtype", None))
        self.kv_offload = bool(getattr(config, "kv_offload", False))
        
        # Linear projections for Q, K, V
        self.q_proj = _linear(config, config.d_model, config.d_model)
        self.k_proj = _linear(config, config.d_model, config.d_model)
        self.v_proj = _linear(config, config.d_model, config.d_model)
        self.o_proj = _linear(config, config.d_model, config.d_model)
        
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Union[LayerKVCache, Tuple[torch.Tensor, torch.Tensor]]] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Union[LayerKVCache, Tuple[torch.Tensor, torch.Tensor]]]]:
        B, T, C = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Rotary position embedding on the new tokens' q/k before they enter
        # the cache. RoPE is relative, so caching already-rotated keys is correct.
        if rope is not None:
            cos, sin = rope
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)

        # Handle KV cache for efficient generation.
        new_cache = None
        if isinstance(kv_cache, LayerKVCache):
            k, v = kv_cache.update(k, v)
            new_cache = kv_cache
        elif use_cache and (self.kv_dtype == "int8" or self.kv_offload):
            # Upgrade automatically to LayerKVCache when int8 quantization or RAM offload is requested.
            layer_cache = LayerKVCache(self.kv_dtype, offload=self.kv_offload)
            if kv_cache is not None:
                k_prev, v_prev = kv_cache
                layer_cache.update(k_prev.to(k.dtype), v_prev.to(v.dtype))
            k, v = layer_cache.update(k, v)
            new_cache = layer_cache
        else:
            if kv_cache is not None:
                k_cache, v_cache = kv_cache
                k = torch.cat([k_cache.to(k.dtype), k], dim=2)
                v = torch.cat([v_cache.to(v.dtype), v], dim=2)
            if use_cache:
                if isinstance(self.kv_dtype, torch.dtype):
                    new_cache = (k.to(self.kv_dtype), v.to(self.kv_dtype))
                else:
                    new_cache = (k, v)

        T_q = q.shape[2]
        T_k = k.shape[2]
        dropout_p = self.dropout_p if self.training else 0

        # Prefer the is_causal fast path - it lets SDPA dispatch to the
        # FlashAttention kernel without materializing a mask. is_causal aligns
        # the triangle to the top-left, which is only correct when query and
        # key lengths match (training, or the first generation step). During
        # incremental decoding T_q==1 and the single query must see every
        # cached key, so no mask is needed there either.
        if T_q == T_k:
            att = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        elif T_q == 1:
            att = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=False
            )
        else:
            # Multi-token step with a non-empty cache: build an offset causal
            # mask so each new query attends to the cache plus earlier new tokens.
            offset = T_k - T_q
            causal_mask = torch.ones(T_q, T_k, device=x.device, dtype=torch.bool).tril(diagonal=offset)
            att = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
            )
        
        out = att.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.o_proj(out))
        
        return out, new_cache


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * self.weight


class FeedForward(nn.Module):
    """SwiGLU feed-forward network (gated SiLU), as used in LLaMA."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = _linear(config, config.d_model, config.d_ff)
        self.up_proj = _linear(config, config.d_model, config.d_ff)
        self.down_proj = _linear(config, config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        x = self.down_proj(x)
        x = self.dropout(x)
        return x


class MoEFeedForward(nn.Module):
    """Sparse Top-K Mixture-of-Experts SwiGLU FFN with Switch load-balancing loss.

    When _offload_experts is enabled during inference (Strata-style), cold experts stay in
    CPU RAM and only the experts routed by the current tokens are streamed onto the GPU.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_experts = int(getattr(config, "n_experts", 8))
        self.top_k = max(1, min(int(getattr(config, "n_experts_per_tok", 2)), self.n_experts))
        self.gate = nn.Linear(config.d_model, self.n_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config) for _ in range(self.n_experts)])
        self.last_aux_loss: Optional[torch.Tensor] = None
        self._offload_experts = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        router_logits = self.gate(x_flat)
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(x.dtype)

        if self.training:
            # Switch-Transformer load-balancing loss: N * sum(f_i * P_i)
            one_hot = F.one_hot(topk_idx[:, 0], num_classes=self.n_experts).float()
            frac = one_hot.mean(dim=0)
            mean_prob = probs.mean(dim=0)
            self.last_aux_loss = self.n_experts * torch.sum(frac * mean_prob)
        else:
            self.last_aux_loss = None

        out = torch.zeros_like(x_flat)
        dev = x.device
        for e_idx, expert in enumerate(self.experts):
            tok_mask = (topk_idx == e_idx)
            if not tok_mask.any():
                continue
            row_idx, slot_idx = torch.nonzero(tok_mask, as_tuple=True)
            moved = False
            if self._offload_experts and dev.type == "cuda":
                p0 = next(expert.parameters(), None)
                if p0 is not None and p0.device != dev:
                    expert.to(dev, non_blocking=True)
                    moved = True
            try:
                y_e = expert(x_flat[row_idx])
                w_e = topk_weights[row_idx, slot_idx].unsqueeze(-1)
                out.index_add_(0, row_idx, y_e * w_e)
            finally:
                if moved:
                    expert.to("cpu")

        return out.view(B, T, C)


class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm architecture."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.ln2 = RMSNorm(config.d_model)
        self.ffn = MoEFeedForward(config) if (getattr(config, "n_experts", 0) or 0) > 0 else FeedForward(config)
        self._offload_to_cpu = False

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Union[LayerKVCache, Tuple[torch.Tensor, torch.Tensor]]] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Union[LayerKVCache, Tuple[torch.Tensor, torch.Tensor]]]]:
        target_dev = x.device
        moved = False
        if self._offload_to_cpu and target_dev.type == "cuda":
            p0 = next(self.parameters(), None)
            if p0 is not None and p0.device != target_dev:
                self.to(target_dev, non_blocking=True)
                moved = True
        try:
            # Pre-norm architecture
            residual = x
            x = self.ln1(x)
            attn_out, new_cache = self.attn(x, kv_cache, rope, use_cache)
            x = residual + attn_out

            residual = x
            x = self.ln2(x)
            x = residual + self.ffn(x)
            return x, new_cache
        finally:
            if moved:
                self.to("cpu")


class NeuralForge(nn.Module):
    """NeuralForge: A GPT-style decoder-only transformer.
    
    Built from scratch with no dependencies on external models.
    Architecture: Token embedding + RoPE + Transformer blocks + LM head
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embedding. Positions come from rotary embeddings (RoPE) applied
        # inside attention, so there is no learned positional embedding table.
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        # Rotary frequencies for RoPE (d_head must be even).
        assert config.d_head % 2 == 0, "d_head must be even for rotary embeddings"
        inv_freq = 1.0 / (10000 ** (torch.arange(0, config.d_head, 2).float() / config.d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute the cos/sin tables once (positions 0..max_seq_len) instead
        # of rebuilding them on every forward call. Generation steps then just
        # slice the needed window.
        pos = torch.arange(config.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_rope_cos", emb.cos(), persistent=False)
        self.register_buffer("_rope_sin", emb.sin(), persistent=False)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Final layer norm
        self.ln_f = RMSNorm(config.d_model)
        
        # Language model head (weight tied with token embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight
        
        # Initialize weights
        self.apply(self._init_weights)

        # GPT-2 style scaled init for the residual projections: with N blocks
        # the residual stream accumulates 2*N contributions, so scale those
        # output projections by 1/sqrt(2*N) to keep activation variance stable
        # in deep models.
        residual_scale = (2 * config.n_layers) ** -0.5
        for name, param in self.named_parameters():
            if name.endswith('o_proj.weight') or name.endswith('down_proj.weight'):
                torch.nn.init.normal_(param, mean=0.0, std=0.02 * residual_scale)

        # Print parameter count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"NeuralForge initialized: {n_params/1e6:.2f}M parameters")
    
    def _init_weights(self, module):
        """Initialize weights with scaled normal distribution."""
        # BitLinear subclasses nn.Module, NOT nn.Linear, so an isinstance(module,
        # nn.Linear) test alone silently skips every ternary projection. They would then
        # keep PyTorch's default kaiming_uniform (std ~0.051 at these shapes) instead of
        # this model's normal(0, 0.02) - 2.6x the intended scale. Measured on a 2-layer
        # d_model=128 model: q_proj std 0.051 with quantize=True vs 0.020 with it off.
        # That made a quantize=True run differ by initialisation as well as by
        # quantisation, so any loss difference could not be attributed. (The residual
        # projections o_proj/down_proj were unaffected because their 1/sqrt(2N) scaling
        # is applied afterwards by name, which is why only half the model looked wrong.)
        if isinstance(module, (nn.Linear, BitLinear)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def _rope(self, seq_len: int, offset: int, device, dtype):
        """Build (cos, sin) of shape (seq_len, d_head) for positions
        [offset, offset+seq_len) by slicing the precomputed tables (extending
        dynamically if offset + seq_len exceeds max_seq_len)."""
        end = offset + seq_len
        if end <= self._rope_cos.size(0):
            cos = self._rope_cos[offset:end].to(device=device, dtype=dtype)
            sin = self._rope_sin[offset:end].to(device=device, dtype=dtype)
            return cos, sin
        pos = torch.arange(offset, end, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)

    @staticmethod
    def _kv_len(kv_caches: Optional[list]) -> int:
        if not kv_caches:
            return 0
        c0 = kv_caches[0]
        return c0.seq_len if isinstance(c0, LayerKVCache) else c0[0].size(2)

    def enable_tier_offload(self, gpu_blocks: Optional[int] = None,
                            vram_budget_mb: Optional[float] = None,
                            offload_experts: bool = False):
        """Strata-style tiered inference: keep hot blocks on CUDA and cold blocks in CPU RAM."""
        if not torch.cuda.is_available():
            return self
        dev = torch.device("cuda")
        self.tok_emb.to(dev)
        self.ln_f.to(dev)
        self.lm_head.to(dev)
        self.inv_freq = self.inv_freq.to(dev)
        self._rope_cos = self._rope_cos.to(dev)
        self._rope_sin = self._rope_sin.to(dev)

        if gpu_blocks is None:
            if vram_budget_mb is None:
                free_bytes, _ = torch.cuda.mem_get_info()
                budget_bytes = int(free_bytes * 0.70)
            else:
                budget_bytes = int(vram_budget_mb * 1024 * 1024)
            emb_bytes = sum(p.numel() * p.element_size() for p in self.tok_emb.parameters())
            rem = max(0, budget_bytes - emb_bytes)
            gpu_blocks = 0
            for block in self.blocks:
                blk_bytes = sum(p.numel() * p.element_size() for p in block.parameters())
                if blk_bytes <= rem:
                    gpu_blocks += 1
                    rem -= blk_bytes
                else:
                    break

        for i, block in enumerate(self.blocks):
            if i < gpu_blocks:
                block._offload_to_cpu = False
                block.to(dev)
                if isinstance(block.ffn, MoEFeedForward):
                    block.ffn._offload_experts = False
            elif offload_experts and isinstance(block.ffn, MoEFeedForward):
                # Keep attention + router in VRAM if requested, experts in CPU RAM
                block._offload_to_cpu = False
                block.ln1.to(dev)
                block.attn.to(dev)
                block.ln2.to(dev)
                block.ffn.gate.to(dev)
                block.ffn.experts.to("cpu")
                block.ffn._offload_experts = True
            else:
                block._offload_to_cpu = True
                block.to("cpu")
                if isinstance(block.ffn, MoEFeedForward):
                    block.ffn._offload_experts = False
        torch.cuda.empty_cache()
        return self

    def disable_offload(self, device: Optional[Union[str, torch.device]] = None):
        """Restore all transformer blocks and experts onto one device."""
        target = torch.device(device or self.config.device)
        for block in self.blocks:
            block._offload_to_cpu = False
            if isinstance(block.ffn, MoEFeedForward):
                block.ffn._offload_experts = False
        return self.to(target)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[list]]:
        """
        Forward pass.
        
        Args:
            idx: Token indices (B, T)
            targets: Target indices for loss computation (B, T)
            kv_caches: KV caches for each layer (for generation)
            use_cache: Whether to return updated caches
            
        Returns:
            logits: (B, T, vocab_size)
            loss: Scalar loss if targets provided
            new_caches: Updated KV caches if use_cache
        """
        B, T = idx.shape
        device = idx.device

        # During cached generation only the new tokens are passed in, so RoPE
        # positions must be offset by however much is already in the cache.
        past_len = self._kv_len(kv_caches)
        x = self.emb_dropout(self.tok_emb(idx))

        # Rotary cos/sin for the current tokens' absolute positions.
        rope = self._rope(T, past_len, device, x.dtype)

        use_ckpt = (
            self.training
            and getattr(self.config, "gradient_checkpointing", False)
            and not use_cache
        )

        # Transformer blocks
        new_caches = []
        aux_losses = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if use_ckpt:
                x = grad_checkpoint(
                    lambda inp, b=block: b(inp, None, rope, False)[0],
                    x,
                    use_reentrant=False,
                )
            else:
                x, new_cache = block(x, cache, rope, use_cache)
                if use_cache:
                    new_caches.append(new_cache)
            if self.training and isinstance(block.ffn, MoEFeedForward) and block.ffn.last_aux_loss is not None:
                aux_losses.append(block.ffn.last_aux_loss)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language model head
        logits = self.lm_head(x)
        
        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            if aux_losses:
                coef = float(getattr(self.config, "moe_aux_loss_coef", 0.01))
                loss = loss + coef * torch.stack(aux_losses).mean()
        
        return logits, loss, new_caches if use_cache else None
    
    def _new_kv_caches(self) -> List[LayerKVCache]:
        return [
            LayerKVCache(block.attn.kv_dtype, offload=block.attn.kv_offload)
            for block in self.blocks
        ]

    def _next_input(self, idx: torch.Tensor, kv_caches: Optional[list]):
        """Pick the tokens to feed this step, and the cache to feed them with.

        Returns (idx_cond, kv_caches). Three cases:

          * no cache yet / empty -> feed the (truncated) prompt with fresh LayerKVCaches
          * cache has room       -> feed just the last token
          * cache is full        -> slide the window
        """
        max_len = self.config.max_seq_len
        cur_len = self._kv_len(kv_caches)
        if kv_caches is None or cur_len == 0:
            return idx[:, -max_len:], (kv_caches if kv_caches is not None else self._new_kv_caches())
        if cur_len < max_len:
            return idx[:, -1:], kv_caches
        keep = max(1, (max_len * 3) // 4)
        return idx[:, -keep:], self._new_kv_caches()

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: float,
        seen_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply repetition penalty, temperature, top-k, top-p, and sample (B, 1)."""
        if repetition_penalty != 1.0 and seen_mask is not None and seen_mask.any():
            penalized = torch.where(
                logits > 0,
                logits / repetition_penalty,
                logits * repetition_penalty,
            )
            logits = torch.where(seen_mask, penalized, logits)

        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float('-inf'))

        if top_p is not None and 0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits[remove] = float('-inf')
            logits = sorted_logits.scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _prompt_lookup_draft(seq: List[int], max_draft: int = 4, ngram: int = 3) -> List[int]:
        """Find a matching n-gram suffix earlier in `seq` and return up to `max_draft` tokens."""
        n = len(seq)
        if n < ngram + 1 or max_draft <= 0:
            return []
        needle = seq[-ngram:]
        limit = n - ngram - 1
        for i in range(limit, -1, -1):
            if seq[i:i + ngram] == needle:
                start = i + ngram
                return seq[start:min(start + max_draft, n - 1)]
        return []

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_id: Optional[int] = None,
        speculative: bool = False,
    ) -> torch.Tensor:
        """Generate text autoregressively."""
        self.eval()
        B = idx.size(0)
        kv_caches = self._new_kv_caches()
        seen_mask: Optional[torch.Tensor] = None
        if repetition_penalty != 1.0:
            seen_mask = torch.zeros((B, self.config.vocab_size), dtype=torch.bool, device=idx.device)
            seen_mask.scatter_(1, idx, True)
        finished = torch.zeros(B, dtype=torch.bool, device=idx.device) if eos_id is not None else None

        tokens_left = max_new_tokens
        seq_list = idx[0].tolist() if (speculative and temperature <= 0 and B == 1) else None

        while tokens_left > 0:
            idx_cond, kv_caches = self._next_input(idx, kv_caches)
            cur_cache_len = self._kv_len(kv_caches)

            # Prompt-lookup speculative decoding (exact greedy equivalence, B=1)
            if (seq_list is not None and repetition_penalty == 1.0
                    and cur_cache_len > 0 and tokens_left > 1):
                room = self.config.max_seq_len - cur_cache_len - 1
                draft = self._prompt_lookup_draft(seq_list, max_draft=min(4, tokens_left - 1, max(0, room)))
                if draft:
                    draft_in = torch.cat([idx_cond, torch.tensor([draft], dtype=torch.long, device=idx.device)], dim=1)
                    logits, _, kv_caches = self.forward(draft_in, kv_caches=kv_caches, use_cache=True)
                    preds = logits[0].argmax(dim=-1).tolist()
                    accepted = []
                    for j, d_tok in enumerate(draft):
                        p_tok = preds[j]
                        accepted.append(p_tok)
                        if p_tok != d_tok:
                            break
                    else:
                        accepted.append(preds[len(draft)])
                    accepted = accepted[:tokens_left]
                    # Keep valid cache prefix: cur_cache_len + 1 (idx_cond) + (matched count)
                    # Note: if last accepted token was emitted by the final step, it hasn't been fed yet.
                    matched_kept = len(accepted) - 1
                    target_cache_len = cur_cache_len + 1 + matched_kept
                    for c in kv_caches:
                        c.truncate(target_cache_len)
                    stop = False
                    if eos_id is not None and eos_id in accepted:
                        cut = accepted.index(eos_id) + 1
                        accepted = accepted[:cut]
                        stop = True
                    new_t = torch.tensor([accepted], dtype=torch.long, device=idx.device)
                    idx = torch.cat([idx, new_t], dim=1)
                    seq_list.extend(accepted)
                    tokens_left -= len(accepted)
                    if stop:
                        break
                    continue

            logits, _, kv_caches = self.forward(idx_cond, kv_caches=kv_caches, use_cache=True)
            idx_next = self._sample_next_token(
                logits[:, -1, :], temperature, top_k, top_p, repetition_penalty, seen_mask
            )
            if finished is not None:
                idx_next = torch.where(finished.unsqueeze(1), torch.full_like(idx_next, eos_id), idx_next)
                finished = finished | (idx_next.squeeze(1) == eos_id)
            idx = torch.cat([idx, idx_next], dim=1)
            if seq_list is not None:
                seq_list.append(int(idx_next[0].item()))
            if seen_mask is not None:
                seen_mask.scatter_(1, idx_next, True)
            tokens_left -= 1
            if finished is not None and finished.all():
                break

        return idx

    @torch.inference_mode()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_id: Optional[int] = None,
        speculative: bool = False,
    ):
        """Like generate(), but yields each new token id one at a time.

        Batch size must be 1. Intended for streaming UIs. The eos token (if
        it ends the sequence) is NOT yielded.
        """
        self.eval()
        assert idx.size(0) == 1, "generate_stream supports batch size 1"
        kv_caches = self._new_kv_caches()
        seen_mask: Optional[torch.Tensor] = None
        if repetition_penalty != 1.0:
            seen_mask = torch.zeros((1, self.config.vocab_size), dtype=torch.bool, device=idx.device)
            seen_mask.scatter_(1, idx, True)

        tokens_left = max_new_tokens
        seq_list = idx[0].tolist() if (speculative and temperature <= 0) else None

        while tokens_left > 0:
            idx_cond, kv_caches = self._next_input(idx, kv_caches)
            cur_cache_len = self._kv_len(kv_caches)

            if (seq_list is not None and repetition_penalty == 1.0
                    and cur_cache_len > 0 and tokens_left > 1):
                room = self.config.max_seq_len - cur_cache_len - 1
                draft = self._prompt_lookup_draft(seq_list, max_draft=min(4, tokens_left - 1, max(0, room)))
                if draft:
                    draft_in = torch.cat([idx_cond, torch.tensor([draft], dtype=torch.long, device=idx.device)], dim=1)
                    logits, _, kv_caches = self.forward(draft_in, kv_caches=kv_caches, use_cache=True)
                    preds = logits[0].argmax(dim=-1).tolist()
                    accepted = []
                    for j, d_tok in enumerate(draft):
                        p_tok = preds[j]
                        accepted.append(p_tok)
                        if p_tok != d_tok:
                            break
                    else:
                        accepted.append(preds[len(draft)])
                    accepted = accepted[:tokens_left]
                    for c in kv_caches:
                        c.truncate(cur_cache_len + 1 + len(accepted) - 1)
                    new_t = torch.tensor([accepted], dtype=torch.long, device=idx.device)
                    idx = torch.cat([idx, new_t], dim=1)
                    seq_list.extend(accepted)
                    tokens_left -= len(accepted)
                    for tok in accepted:
                        if eos_id is not None and tok == eos_id:
                            return
                        yield tok
                    continue

            logits, _, kv_caches = self.forward(idx_cond, kv_caches=kv_caches, use_cache=True)
            idx_next = self._sample_next_token(
                logits[:, -1, :], temperature, top_k, top_p, repetition_penalty, seen_mask
            )
            idx = torch.cat([idx, idx_next], dim=1)
            nxt = int(idx_next.item())
            if eos_id is not None and nxt == eos_id:
                break
            if seq_list is not None:
                seq_list.append(nxt)
            if seen_mask is not None:
                seen_mask.scatter_(1, idx_next, True)
            tokens_left -= 1
            yield nxt

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_optimizer(self, config: ModelConfig):
        """Create optimizer with weight decay (fused AdamW on CUDA when available)."""
        decay_params = []
        no_decay_params = []
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or 'bias' in name or 'ln' in name or 'emb' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        optimizer_groups = [
            {'params': decay_params, 'weight_decay': config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        all_cuda = all(p.is_cuda for g in optimizer_groups for p in g['params'])
        kw = {'fused': True} if all_cuda else {}
        return torch.optim.AdamW(
            optimizer_groups,
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            **kw,
        )
