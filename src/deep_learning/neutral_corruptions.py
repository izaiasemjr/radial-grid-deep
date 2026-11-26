"""Reproducible donor mixtures on L1 FPFH from TRAINING neutrals only."""
from __future__ import annotations

import numpy as np

KINDS = ("clean", "disk", "independent", "band")


class NeutralCorruptions:
    def __init__(self, training_l1, training_labels, training_ids, positions, seed, fractions=(.1, .25, .4)):
        self.donors = np.asarray(training_l1, dtype=np.float32)
        self.labels = np.asarray(training_labels)
        self.ids = np.asarray(training_ids)
        self.positions = np.asarray(positions)
        self.rng = np.random.default_rng(seed)
        self.fractions = fractions
        if not (len(self.donors) == len(self.labels) == len(self.ids)):
            raise ValueError("Unaligned training donor bank")
        if len(set(self.ids)) != len(self.ids) or not all("_N_N_" in s and s.rsplit("_", 1)[-1] in ("0", "1") for s in self.ids):
            raise ValueError("Donors must be unique training neutrals 0/1")
        if not np.isfinite(self.donors).all() or (self.donors < 0).any() or not np.allclose(self.donors.reshape(-1,106,3,11).sum(-1),1,atol=1e-5):
            raise ValueError("Donor bank must contain finite L1 FPFH")

    def apply(self, queries, labels, kind=None, fraction=None):
        result = np.array(queries, dtype=np.float32, copy=True)
        targets = np.ones(result.shape[:2], dtype=np.float32)
        traces = []
        for i, label in enumerate(labels):
            chosen = kind or self.rng.choice(("clean", "disk", "independent"), p=(.5,.35,.15))
            count = 0 if chosen == "clean" else int(round(106*(fraction if fraction is not None else self.rng.choice(self.fractions))))
            mask = np.zeros(106, dtype=bool)
            donor, eta = -1, 0.
            if count:
                if chosen == "disk":
                    center = self.positions[self.rng.integers(106), :2]
                    order = np.argsort(((self.positions[:, :2]-center)**2).sum(1), kind="stable")
                elif chosen == "band":
                    angle = self.rng.uniform(0, 2*np.pi)
                    projection = self.positions[:, :2] @ np.array([np.cos(angle),np.sin(angle)])
                    order = np.argsort(np.abs(projection-self.rng.uniform(projection.min(),projection.max())),kind="stable")
                elif chosen == "independent":
                    order = self.rng.permutation(106)
                else:
                    raise ValueError("Unknown corruption geometry")
                mask[order[:count]] = True
                candidates = np.flatnonzero(self.labels != label)
                if not len(candidates):
                    raise ValueError("No donor with a different training identity")
                donor = int(self.rng.choice(candidates))
                eta = float(self.rng.uniform(.6, 1.))
                result[i, mask] = (1-eta)*result[i, mask]+eta*self.donors[donor, mask]
                targets[i, mask] = 1-eta
            traces.append({"kind": KINDS.index(chosen), "donor_index": donor, "eta": eta,
                           "mask": np.packbits(mask), "changed": count})
        return result, targets, traces


def fixed_validation_bank(train, labels, ids, positions, validation, validation_labels, seed):
    generator = NeutralCorruptions(train, labels, ids, positions, seed)
    views, targets, traces = [], [], []
    for kind in ("disk", "band", "independent"):
        for fraction in (.1, .25, .4):
            x, v, trace = generator.apply(validation, validation_labels, kind, fraction)
            views.append(x); targets.append(v); traces.extend(trace)
    return np.stack(views), np.stack(targets), traces
