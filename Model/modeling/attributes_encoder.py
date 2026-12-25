"""Leakage-safe PIEnet/JAAD attribute encoder.

Only static pedestrian and traffic-scene fields are consumed.  Future
intention fields (crossing, decision_point, crossing_point) are deliberately
not part of this module.
"""
import torch
from torch import nn


class AttributesEncoder(nn.Module):
    def __init__(self, hidden_size=256, ped_dim=3, scene_dim=10):
        super().__init__()
        self.ped = nn.Sequential(nn.Linear(ped_dim + 1, 64), nn.ReLU(),
                                 nn.Linear(64, hidden_size // 2), nn.ReLU())
        self.scene = nn.Sequential(nn.Linear(scene_dim + 1, 128), nn.ReLU(),
                                   nn.Linear(128, hidden_size), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(hidden_size + hidden_size // 2, hidden_size),
                                  nn.LayerNorm(hidden_size), nn.ReLU())
        # Start as a near-zero residual.  The gate is learned from data rather
        # than forcing an unreliable attribute value into every trajectory.
        self.gate = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Sigmoid())

    def forward(self, ped_attribute, scene_attribute, attribute_mask=None):
        if ped_attribute is None or scene_attribute is None:
            return None
        if attribute_mask is None:
            attribute_mask = ped_attribute.new_ones(ped_attribute.shape[0], 2)
        pm = attribute_mask[:, 0:1]
        sm = attribute_mask[:, 1:2]
        p = self.ped(torch.cat([ped_attribute, pm], dim=-1)) * pm
        s = self.scene(torch.cat([scene_attribute, sm], dim=-1)) * sm
        h = self.fuse(torch.cat([p, s], dim=-1))
        return h * self.gate(h) * 0.25


__all__ = ["AttributesEncoder"]
