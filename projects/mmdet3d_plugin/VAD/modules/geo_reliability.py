"""
Geo Reliability Estimator Module

Implements adaptive fusion with reliability estimation for street view data.
Uses ZNCC (Zero-Normalized Cross-Correlation) and GPS distance to estimate
the reliability of geographic features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule


class GeoReliabilityEstimator(BaseModule):
    def __init__(self,
                 hidden_dim=64,
                 distance_scale=50.0,
                 onboard_feat_index=0,
                 embed_dims=256,
                 init_cfg=None):
        super().__init__(init_cfg)
        
        self.hidden_dim = hidden_dim
        self.distance_scale = distance_scale
        self.onboard_feat_index = onboard_feat_index
        self.embed_dims = embed_dims
        
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def compute_zncc(self, feat1, feat2):

        if feat1.dim() == 4:
            feat1 = feat1.mean(dim=[2, 3])  # [B, C]
        if feat2.dim() == 4:
            feat2 = feat2.mean(dim=[2, 3])  # [B, C]
        
        assert feat1.shape == feat2.shape, f"Feature shapes mismatch: {feat1.shape} vs {feat2.shape}"
        
        feat1_centered = feat1 - feat1.mean(dim=1, keepdim=True)
        feat2_centered = feat2 - feat2.mean(dim=1, keepdim=True)
        
        eps = 1e-8
        feat1_std = feat1_centered.std(dim=1, keepdim=True) + eps
        feat2_std = feat2_centered.std(dim=1, keepdim=True) + eps
        
        feat1_normed = feat1_centered / feat1_std
        feat2_normed = feat2_centered / feat2_std
        
        zncc = (feat1_normed * feat2_normed).mean(dim=1)  # [B]
        
        return zncc
    
    def forward(self, onboard_feats, street_feats, street_metas):
        B = onboard_feats.shape[0]
        device = onboard_feats.device
        dtype = onboard_feats.dtype
        
        onboard_front = onboard_feats[:, self.onboard_feat_index]  # [B, C, H, W]
        street_front = street_feats[:, self.onboard_feat_index]    # [B, C, H, W]
        
        zncc = self.compute_zncc(onboard_front, street_front)  # [B]
        
        distances = []
        labels = []
        
        if isinstance(street_metas, dict):
            dist = street_metas.get('distance', 0.0)
            if dist is None:
                dist = 0.0
            distances.append(dist)
            label = street_metas.get('quality_label', None)
            labels.append(label if label is not None else -1.0)
        elif isinstance(street_metas, list):
            for meta in street_metas:
                if meta is None:
                    distances.append(0.0)
                    labels.append(-1.0)
                else:
                    dist = meta.get('distance', 0.0)
                    if dist is None:
                        dist = 0.0
                    distances.append(dist)
                    label = meta.get('quality_label', None)
                    labels.append(label if label is not None else -1.0)
        
        distances = torch.tensor(distances, device=device, dtype=dtype)
        reliability_label = torch.tensor(labels, device=device, dtype=dtype)
        
        normalized_distance = distances / self.distance_scale
        normalized_distance = torch.clamp(normalized_distance, 0.0, 1.0)
        
        zncc_normalized = (zncc + 1.0) / 2.0  # [B]
        
        mlp_input = torch.stack([zncc_normalized, normalized_distance], dim=1)  # [B, 2]
        
        reliability_logit = self.mlp(mlp_input).squeeze(-1)  # [B]
        reliability_weight = torch.sigmoid(reliability_logit)  # [B] in [0, 1]
        
        return reliability_weight, reliability_logit, reliability_label

