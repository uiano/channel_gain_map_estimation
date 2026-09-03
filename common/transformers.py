"""
Dual-mode transformer implementation supporting both nested tensors and traditional padding.

This module provides transformer networks that can operate in two modes:

1. **Nested Tensors Mode** (nested_tensors=True, default):
   - Uses PyTorch nested tensors for variable-length sequences
   - No padding overhead (memory/computation)
   - Simpler implementation (no mask bookkeeping)
   - Requirements: PyTorch >= 2.1, CPU or CUDA device (MPS not supported)
   - Limitation: Limited backward pass support (forward-only or inference recommended)

2. **Padding + Masking Mode** (nested_tensors=False):
   - Traditional approach with zero-padding and attention masks
   - Full backward pass support for training
   - Compatible with transformers.py implementation (produces identical results)
   - Works on all devices (CPU, CUDA, MPS)

Usage:
    # Nested tensors mode (inference/forward-only)
    model = AvgTransformerNT(conf, nested_tensors=True, ...)
    
    # Padding mode (training)
    model = AvgTransformerNT(conf, nested_tensors=False, ...)
"""

import torch
import math
from torch import nn
import torch.nn.functional as F
import logging

logger = logging.getLogger("avms")


class AttnConf():

    def __init__(self,
                 num_heads=1,
                 dim_embedding=1,
                 num_blocks=1,
                 b_causal=False,
                 mlp_expansion_factor=4,
                 dropout_prob=0.,
                 bias=True,
                 device_type=None):

        self.num_heads = num_heads
        self.dim_embedding = dim_embedding
        self.num_blocks = num_blocks
        self.b_causal = b_causal
        self.mlp_expansion_factor = mlp_expansion_factor
        self.dropout_prob = dropout_prob
        self.bias = bias
        self.device_type = device_type


class AttnUtilities():

    _mask_cache = {}

    @staticmethod
    def do_masking(t_qk):
        """
        Applies a triangular mask along the last two dimensions of t_qk. 
        
        Args:
            `t_qk` is of shape ... x num_embeddings x num_embeddings.

        Returns:
            `t_qk_masked`: of the same shape as 't_qk'. The entries [..., i, j]
            equal the corresponding entry of t_qk if i >= j and they equal -Inf
            otherwise.

        """

        num_embeddings = t_qk.shape[-1]
        device = t_qk.device
        key = (num_embeddings, device)

        # Populate the cache if a mask with key `key` is not available.
        if key not in AttnUtilities._mask_cache:
            AttnUtilities._mask_cache[key] = torch.tril(
                torch.ones((num_embeddings, num_embeddings), device=device))
            pass

        m_mask = AttnUtilities._mask_cache[key]

        return torch.masked_fill(t_qk, m_mask == 0, -torch.inf)


class MultiHeadAttnLayer(nn.Module):

    def __init__(self,
                 conf: AttnConf,
                 nested_tensors: bool = False,
                 use_sdpa: bool = True,
                 *args,
                 **kwargs):

        super().__init__(*args, **kwargs)

        if nested_tensors and not use_sdpa:
            raise ValueError(
                "nested_tensors=True requires use_sdpa=True. "
                "Nested tensors only work with scaled_dot_product_attention.")

        self.num_heads = conf.num_heads
        self.nested_tensors = nested_tensors
        self.use_sdpa = use_sdpa

        self.k = nn.Linear(conf.dim_embedding,
                           conf.dim_embedding,
                           bias=conf.bias)
        self.q = nn.Linear(conf.dim_embedding,
                           conf.dim_embedding,
                           bias=conf.bias)
        self.v = nn.Linear(conf.dim_embedding,
                           conf.dim_embedding,
                           bias=conf.bias)

        self.b_causal = conf.b_causal
        self.dim_embedding = conf.dim_embedding

    def forward(self, x, mask: torch.Tensor | None = None):
        """
        Args:
            `x`: NestedTensor (if nested_tensors=True) or regular tensor of shape
                 (batch_size, seq_len, dim_embedding) (if nested_tensors=False)
            `mask`: Optional boolean mask (batch_size, seq_len) where True = valid, False = padding.
                    Only used when nested_tensors=False.

        Returns:
            NestedTensor or regular tensor with same structure as input
        """
        if self.nested_tensors:
            return self._forward_nested(x)
        else:
            if self.use_sdpa:
                return self._forward_padded_sdpa(x, mask)
            else:
                return self._forward_padded_manual(x, mask)

    def _forward_nested(self, x):
        """
        Forward pass using nested tensors (no padding).
        """
        # Apply linear projections (works on nested tensors)
        t_k = self.k(x)
        t_q = self.q(x)
        t_v = self.v(x)

        # For nested tensors, we need to reshape each component individually
        batch_size = t_k.size(0)
        head_dim = self.dim_embedding // self.num_heads

        # Process each sequence: reshape, apply attention, reshape back
        out_list = []
        for i in range(batch_size):
            seq_len = t_k[i].size(0)

            # Reshape: (seq_len, dim_embedding) -> (seq_len, num_heads, head_dim) -> (num_heads, seq_len, head_dim)
            k_i = t_k[i].view(seq_len, self.num_heads,
                              head_dim).transpose(0, 1).unsqueeze(0)
            q_i = t_q[i].view(seq_len, self.num_heads,
                              head_dim).transpose(0, 1).unsqueeze(0)
            v_i = t_v[i].view(seq_len, self.num_heads,
                              head_dim).transpose(0, 1).unsqueeze(0)

            # Apply attention to this sequence
            attn_out = F.scaled_dot_product_attention(q_i,
                                                      k_i,
                                                      v_i,
                                                      attn_mask=None,
                                                      dropout_p=0.0,
                                                      is_causal=self.b_causal)

            # attn_out shape: (1, num_heads, seq_len, head_dim)
            # Reshape back: (1, num_heads, seq_len, head_dim) -> (seq_len, dim_embedding)
            out_i = attn_out.squeeze(0).transpose(0, 1).contiguous().view(
                seq_len, self.dim_embedding)
            out_list.append(out_i)

        # Convert back to nested tensor
        return torch.nested.nested_tensor(out_list)

    def _forward_padded_sdpa(self, x, mask: torch.Tensor | None = None):
        """
        Forward pass using padding + masking with SDPA.

        Args:
            x: (batch_size, seq_len, dim_embedding)
            mask: optional boolean attention mask (True = attend) of any shape
                that broadcasts to (batch, num_heads, L_q, L_k); typically a 2D
                mask of shape (L_q, L_k).
        """
        batch_len, num_obs, dim_embedding = x.shape

        t_k = self.k(x)
        t_q = self.q(x)
        t_v = self.v(x)

        # Reshape: (batch, seq, dim) -> (batch, heads, seq, head_dim)
        t_k = t_k.view(batch_len, num_obs, self.num_heads,
                       dim_embedding // self.num_heads).transpose(1, 2)
        t_q = t_q.view(batch_len, num_obs, self.num_heads,
                       dim_embedding // self.num_heads).transpose(1, 2)
        t_v = t_v.view(batch_len, num_obs, self.num_heads,
                       dim_embedding // self.num_heads).transpose(1, 2)

        t_out = F.scaled_dot_product_attention(t_q,
                                               t_k,
                                               t_v,
                                               attn_mask=mask,
                                               dropout_p=0.0,
                                               is_causal=self.b_causal)

        return t_out.transpose(1, 2).contiguous().view(batch_len, num_obs,
                                                       dim_embedding)

    def _forward_padded_manual(self, x, mask: torch.Tensor | None = None):
        """
        Forward pass using padding + masking with manual attention computation.

        Args:
            x: (batch_size, seq_len, dim_embedding)
            mask: optional boolean attention mask (True = attend) of any shape
                that broadcasts to (batch, num_heads, L_q, L_k); typically a 2D
                mask of shape (L_q, L_k).
        """

        def reshape_for_multihead_attention(t_in):
            """
            Args:
                . t_in: a tensor of size (batch_len x num_obs x dim_embedding)
            Returns:
                . a tensor of size:
                    (batch_len x num_heads x num_obs x dim_embedding/num_heads)
            """
            t_split_embeddings = t_in.view(batch_len, num_obs, self.num_heads,
                                           dim_embedding // self.num_heads)
            return t_split_embeddings.transpose(1, 2).contiguous(
            )  # batch_len x num_heads x num_obs x dim_embedding/num_heads

        batch_len, num_obs, dim_embedding = x.shape

        t_k = self.k(x)  # batch_len x num_obs x dim_embedding
        t_q = self.q(x)
        t_v = self.v(x)

        # batch_len x num_heads x num_obs x dim_embedding/num_heads
        t_k = reshape_for_multihead_attention(t_k)
        t_q = reshape_for_multihead_attention(t_q)
        t_v = reshape_for_multihead_attention(t_v)

        t_qk = t_q @ t_k.transpose(
            -2, -1).contiguous()  # batch_len x num_heads x num_obs x num_obs

        scale = 1 / ((dim_embedding // self.num_heads)**0.5)
        t_qk = t_qk * scale

        if self.b_causal:
            t_qk = AttnUtilities.do_masking(t_qk)

        if mask is not None:
            t_qk = t_qk.masked_fill(~mask, float('-inf'))

        t_weights = F.softmax(
            t_qk, dim=-1)  # batch_len x num_heads x num_obs x num_obs

        t_out_heads = t_weights @ t_v  # batch_len x num_heads x num_obs x dim_embedding/num_heads

        return t_out_heads.transpose(1, 2).contiguous().view(
            batch_len, num_obs, dim_embedding)

    @property
    def name_on_figs(self):
        return f"{self.__class__.__name__} (NestedTensor)" + f" {self.num_heads} heads."


class AttnBlock(nn.Module):

    def __init__(self,
                 conf: AttnConf,
                 nested_tensors: bool = False,
                 use_sdpa: bool = True,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.ln_1 = nn.LayerNorm(conf.dim_embedding)

        self.att = MultiHeadAttnLayer(conf,
                                      nested_tensors=nested_tensors,
                                      use_sdpa=use_sdpa)

        self.ln_2 = nn.LayerNorm(conf.dim_embedding)

        self.mlp = nn.ModuleDict(
            dict(
                fc_1=nn.Linear(conf.dim_embedding,
                               conf.mlp_expansion_factor * conf.dim_embedding),
                gelu=nn.GELU(approximate='tanh'),
                fc_2=nn.Linear(conf.mlp_expansion_factor * conf.dim_embedding,
                               conf.dim_embedding),
                dropout=nn.Dropout(conf.dropout_prob),
            ))

    def mlp_forward(self, x):
        """
        Args: 
            . x: NestedTensor with variable-length sequences
        Returns:
            . a nested tensor of the same structure as x
        """
        return self.mlp.dropout(self.mlp.fc_2(self.mlp.gelu(self.mlp.fc_1(x))))

    def forward(self, x, mask: torch.Tensor | None = None):
        """
        Args:
            `x`: NestedTensor (if nested_tensors=True) or regular tensor (if nested_tensors=False)
            `mask`: Optional boolean mask (only used when nested_tensors=False)

        Returns:
            `y`: NestedTensor or regular tensor with the same structure
        """

        x = x + self.att(self.ln_1(x), mask=mask)
        y = x + self.mlp_forward(self.ln_2(x))
        return y
