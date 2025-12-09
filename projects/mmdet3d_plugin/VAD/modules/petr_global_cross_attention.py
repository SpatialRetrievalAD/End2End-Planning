import torch
import torch.nn as nn
from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.cnn import xavier_init

@ATTENTION.register_module()
class PetrGlobalCrossAttention(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.0,
                 batch_first=True,
                 init_cfg=None,
                 from_scratch=True,
                 norm_q=True,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.from_scratch = from_scratch
        self.norm_q = norm_q
        
        self.q_norm = nn.LayerNorm(embed_dims) if norm_q else None
        self.feat_norm = nn.LayerNorm(embed_dims)
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=batch_first)
        self.proj_drop = nn.Dropout(dropout)
        self.zero_init_gate = nn.Linear(embed_dims, embed_dims)

        self.init_weight()

    def init_weight(self):
        if hasattr(self.attn, 'in_proj_weight') and self.attn.in_proj_weight is not None:
            xavier_init(self.attn.in_proj_weight, distribution='uniform')
        if hasattr(self.attn, 'in_proj_bias') and self.attn.in_proj_bias is not None:
            nn.init.zeros_(self.attn.in_proj_bias)
        if hasattr(self.attn, 'out_proj'):
            xavier_init(self.attn.out_proj, distribution='uniform', bias=0.)
        if not self.from_scratch:
            nn.init.zeros_(self.zero_init_gate.weight)
            if self.zero_init_gate.bias is not None:
                nn.init.zeros_(self.zero_init_gate.bias)
        else:
            xavier_init(self.zero_init_gate, distribution='uniform', bias=0.)

    def forward(self,
                query: torch.Tensor,   # [B, Lq, C]
                key: torch.Tensor,     # [B, Lk, C]
                value: torch.Tensor,   # [B, Lk, C]
                identity: torch.Tensor = None,
                query_pos: torch.Tensor = None,
                key_pos: torch.Tensor = None,
                attn_mask: torch.Tensor = None,
                key_padding_mask: torch.Tensor = None,
                **kwargs) -> torch.Tensor:
        q = query + query_pos if query_pos is not None else query
        if self.norm_q:
            q = self.q_norm(q)
        feat = self.feat_norm(key)
        k = feat
        v = feat
        k = k + key_pos if key_pos is not None else k

        q = torch.nan_to_num(q)
        k = torch.nan_to_num(k)
        v = torch.nan_to_num(v)

        if key_padding_mask is not None and key_padding_mask.dim() == 2:
            if key_padding_mask.dtype is not torch.bool:
                key_padding_mask = key_padding_mask.to(torch.bool)
            all_masked = key_padding_mask.all(dim=1)  # [B]
            if all_masked.any():
                k = k.clone()
                v = v.clone()
                bidx = torch.nonzero(all_masked, as_tuple=False).squeeze(-1)
                k[bidx] = 0
                v[bidx] = 0
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked] = False

        save_attn_stats = kwargs.get('save_attn_stats', False)
        need_weights = save_attn_stats
        
        attn_output = self.attn(q, k, v, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=need_weights)
        out = attn_output[0]
        
        if save_attn_stats and len(attn_output) > 1:
            attn_weights = attn_output[1]  # [B, Lq, Lk] or [B, num_heads, Lq, Lk]
            
            with torch.no_grad():
                if attn_weights.dim() == 4:
                    attn_weights = attn_weights.mean(dim=1)  # [B, Lq, Lk]
                
                B, Lq, Lk = attn_weights.shape
                
                s_peak, _ = attn_weights.max(dim=-1)  # [B, Lq]
                
                topk_values, _ = attn_weights.topk(k=min(2, Lk), dim=-1)  # [B, Lq, 2]
                if topk_values.shape[-1] >= 2:
                    s_margin = topk_values[..., 0] - topk_values[..., 1]  # [B, Lq]
                else:
                    s_margin = topk_values[..., 0]  # [B, Lq]
                
                eps = 1e-10
                attn_weights_safe = attn_weights + eps
                s_entropy = -(attn_weights * torch.log(attn_weights_safe)).sum(dim=-1)  # [B, Lq]
                
                ess = 1.0 / (attn_weights ** 2).sum(dim=-1).clamp(min=eps)  # [B, Lq]
                
                normalized_entropy = s_entropy / (torch.log(torch.tensor(float(Lk), device=attn_weights.device)) + eps)
                normalized_ess = ess / float(Lk)
                
                stats = {
                    's_peak': s_peak.cpu(),  # [B, Lq]
                    's_margin': s_margin.cpu(),
                    's_entropy': s_entropy.cpu(),
                    'ess': ess.cpu(),
                    'normalized_entropy': normalized_entropy.cpu(),
                    'normalized_ess': normalized_ess.cpu(),
                    'attn_weights': attn_weights.cpu()  # 保存完整的attention weights用于可视化
                }
                
                if 'attn_stats_dict' not in kwargs:
                    kwargs['attn_stats_dict'] = {}
                
                modality = kwargs.get('attn_modality', 'unknown')
                kwargs['attn_stats_dict'][modality] = stats
        
        out = torch.nan_to_num(out)
        out = self.proj_drop(out)
        out = self.zero_init_gate(out)
        if identity is None:
            identity = query
        out = out + identity
        return out