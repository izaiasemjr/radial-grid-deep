"""Shared local FPFH encoder, candidate-conditioned gates and rejection cost."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from model import ThreeChannelCNN

VARIANTS = {
    "cnn_n1": {"family": "cnn", "regime": "N1", "gate": "none"},
    "mean_n0": {"family": "local", "regime": "N0", "gate": "none"},
    "mean_n1": {"family": "local", "regime": "N1", "gate": "none"},
    "utility_n0": {"family": "local", "regime": "N0", "gate": "utility"},
    "utility_n1": {"family": "local", "regime": "N1", "gate": "utility"},
    "reliability_n1": {"family": "local", "regime": "N1", "gate": "reliability"},
}


def rejection_distance(distance, weight, rejection_cost=.5):
    """Keep a cost for rejected evidence; never divide by gate mass."""
    return (weight * distance + (1 - weight) * rejection_cost).mean(dim=-1)


class LocalMatcher(nn.Module):
    def __init__(self, positions, mean, std, gate="reliability", rejection_cost=.5, temperature=.1):
        super().__init__()
        if gate not in ("none", "utility", "reliability"):
            raise ValueError("Unknown local gate")
        if not 0 < rejection_cost < 1 or temperature <= 0:
            raise ValueError("Invalid rejection cost or temperature")
        self.gate_mode, self.rejection_cost, self.temperature = gate, rejection_cost, temperature
        self.register_buffer("positions", torch.as_tensor(positions, dtype=torch.float32).clone())
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).reshape(1, 1, 33).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).reshape(1, 1, 33).clone())
        self.encoder = nn.Sequential(nn.Linear(36, 64), nn.LayerNorm(64), nn.LeakyReLU(.1),
                                     nn.Linear(64, 32), nn.LayerNorm(32))
        if gate != "none":
            self.gates = nn.Sequential(nn.Linear(68, 32), nn.LeakyReLU(.1), nn.Linear(32, 2 if gate == "reliability" else 1))

    def encode(self, l1):
        standardized = (l1-self.mean)/self.std
        positions = self.positions.expand(len(l1), -1, -1)
        return F.normalize(self.encoder(torch.cat((standardized, positions), dim=-1)), dim=-1, eps=1e-6)

    def compare_encoded(self, query, gallery, return_details=False, gate_override=None):
        q, g = query[:, None], gallery[None]
        distance = ((1-(q*g).sum(-1))*.5).clamp(0, 1)
        if self.gate_mode == "none":
            reliability = utility = torch.ones_like(distance)
        else:
            position = self.positions.expand(len(query), len(gallery), -1, -1)
            pair = torch.cat(((q-g).abs(), q*g, position, distance[..., None]), dim=-1)
            values = self.gates(pair).sigmoid()
            if self.gate_mode == "reliability":
                reliability, utility = values.unbind(-1)
            else:
                utility, reliability = values[..., 0], torch.ones_like(distance)
        weight = reliability*utility
        if gate_override == "uniform":
            weight = torch.ones_like(weight)
        elif gate_override == "permuted":
            weight = weight.flip(-1)
        elif gate_override is not None:
            raise ValueError("Unknown gate intervention")
        scores = rejection_distance(distance, weight, self.rejection_cost)
        logits = -scores/self.temperature
        if return_details:
            return logits, {"distance": distance, "reliability": reliability, "utility": utility, "weight": weight}
        return logits

    def forward(self, query_l1, gallery_l1, return_details=False):
        return self.compare_encoded(self.encode(query_l1), self.encode(gallery_l1), return_details)


class CNNControl(nn.Module):
    def __init__(self, mean, std, classes, settings):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).reshape(1, 1, 33).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).reshape(1, 1, 33).clone())
        self.network = ThreeChannelCNN(classes, settings)

    def forward(self, query_l1, gallery_l1=None, return_details=False):
        x = ((query_l1-self.mean)/self.std).reshape(-1, 106, 3, 11).permute(0, 2, 1, 3).contiguous()
        logits = self.network(x)
        return (logits, {}) if return_details else logits


def make_model(variant, positions, mean, std, settings, classes):
    spec = VARIANTS[variant]
    if spec["family"] == "cnn":
        return CNNControl(mean, std, classes, settings["cnn"])
    return LocalMatcher(positions, mean, std, spec["gate"], settings["rejection_cost"], settings["temperature"])


def reliability_loss(reliability, target):
    """Balance intact/contaminated tokens, supervise every candidate identically."""
    truth = target[:, None].expand_as(reliability)
    loss = F.binary_cross_entropy(reliability.clamp(1e-6, 1-1e-6), truth, reduction="none")
    intact = truth == 1
    groups = [loss[mask].mean() for mask in (intact, ~intact) if mask.any()]
    return torch.stack(groups).mean()
