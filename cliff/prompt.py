import torch
from torch import nn


class Prompt(nn.Module):
    def __init__(self, embed_dim, pool_size=30, length=8):
        super().__init__()
        self.prompt = nn.Parameter(torch.randn(pool_size, length, embed_dim))
        nn.init.uniform_(self.prompt, -1, 1)
        self.prompt_key = nn.Parameter(torch.randn(pool_size, embed_dim))
        nn.init.uniform_(self.prompt_key, -1, 1)

    @staticmethod
    def _normalize(x):
        return x * torch.rsqrt(torch.clamp(torch.sum(x ** 2, dim=1, keepdim=True), min=1e-12))

    def forward(self, patches):
        query = self._normalize(patches.mean(dim=1))
        keys = self._normalize(self.prompt_key)
        similarity, selected = (query @ keys.T).topk(1, dim=1)
        tokens = self.prompt[selected[:, 0]]
        return {
            "prompted_embedding": torch.cat([tokens, patches], dim=1),
            "top_k_sim": similarity,
        }
