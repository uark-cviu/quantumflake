import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    m = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, out_dim),
    )
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


class CLIFHead(nn.Module):
    def __init__(self, d_z: int, d_e: int = 128,
                 init_materials: List[str] = None, delta_hidden: int = None, add_base: bool = True):
        super().__init__()
        self.add_base = add_base
        self.d_z = d_z
        self.d_e = d_e
        self.delta_hidden = delta_hidden or max(64, d_z // 2)
        self.base_head = nn.Linear(d_z, 3)
        self.materials: List[str] = []
        self.name_to_id: Dict[str, int] = {}
        self.material_embedding = nn.Embedding(max(1, len(init_materials or [])), d_e)
        self.gate_proj = nn.Linear(d_z, d_e)
        self.material_fcs = nn.ModuleDict()
        if init_materials:
            for name in init_materials:
                self.ensure_material(name)

    @property
    def num_materials(self) -> int:
        return len(self.materials)

    def ensure_material(self, name: str) -> int:
        if name in self.name_to_id:
            return self.name_to_id[name]

        mid = len(self.materials)
        self.materials.append(name)
        self.name_to_id[name] = mid

        if mid >= self.material_embedding.num_embeddings:
            self._expand_embeddings(mid + 1)

        in_dim = self.d_z + self.d_e
        head = _mlp(in_dim, self.delta_hidden, 3)

        dev = next(self.base_head.parameters()).device
        dt = next(self.base_head.parameters()).dtype
        head.to(device=dev, dtype=dt)

        self.material_fcs[f"material_{mid}"] = head
        with torch.no_grad():
            self.material_embedding.weight[mid].zero_()

        return mid

    def _expand_embeddings(self, new_n: int):
        old = self.material_embedding
        dev, dt = old.weight.device, old.weight.dtype
        new = nn.Embedding(new_n, self.d_e).to(device=dev, dtype=dt)
        with torch.no_grad():
            new.weight[:old.num_embeddings].copy_(old.weight)
            if new_n > old.num_embeddings:
                nn.init.normal_(new.weight[old.num_embeddings:], mean=0.0, std=0.01)
        self.material_embedding = new

    def material_delta(self, features, material_id):
        embedding = self.material_embedding.weight[material_id].expand(features.size(0), -1)
        return self.material_fcs[f"material_{material_id}"](torch.cat([features, embedding], dim=1))

    def material_logits(self, features, material_id):
        delta = self.material_delta(features, material_id)
        if self.add_base or material_id == 0:
            return self.base_head(features) + delta
        return delta

    def logits_3M(self, features):
        base = self.base_head(features)
        query = F.normalize(self.gate_proj(features), dim=1)
        keys = F.normalize(self.material_embedding.weight, dim=1)
        similarities = query @ keys.T
        blocks = []
        for material_id in range(self.num_materials):
            delta = self.material_delta(features, material_id)
            blocks.append(base + delta if self.add_base or material_id == 0 else delta)
        return torch.cat(blocks, dim=1), similarities
