import torch
import torch.nn as nn
from functools import partial

from timm.models.vision_transformer import VisionTransformer as TimmViT


class VisionTransformer(TimmViT):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.head = nn.Identity()

    def forward(self, x, prompt=None):
        out = self.forward_features(x, prompt=prompt)
        out['logits'] = out['pre_logits']
        return out

    def forward_features(self, x, prompt=None):
        return self.forward_patches(self.patch_embed(x), prompt)

    def forward_patches(self, x, prompt=None):
        B = x.shape[0]

        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]

        if prompt is not None:
            p_out = prompt(x)
            x_with_prompts = p_out['prompted_embedding']  # [B, P+N, D]
            cls_tokens_with_pos = cls_tokens + self.pos_embed[:, :1, :]
            prompt_count = x_with_prompts.size(1) - x.size(1)
            prompts = x_with_prompts[:, :prompt_count, :]
            patches = x_with_prompts[:, prompt_count:, :] + self.pos_embed[:, 1:, :]
            x = torch.cat((cls_tokens_with_pos, prompts, patches), dim=1)
        else:
            x = torch.cat((cls_tokens, x), dim=1)
            x = x + self.pos_embed

        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        cls_token_features = x[:, 0]  # [B, D]
        out = {'x': x, 'pre_logits': cls_token_features}
        if prompt is not None and 'top_k_sim' in p_out:
            out['prompt_similarity'] = p_out['top_k_sim'].mean()
        return out


def vit_base_patch16_224(pretrained=False, weights=None, **kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    if weights is not None:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    elif pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth",
            map_location="cpu", check_hash=True, weights_only=True
        )
    if pretrained or weights is not None:
        missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
        if missing or set(unexpected) - {"head.weight", "head.bias"}:
            raise ValueError("The initialization checkpoint must contain DeiT-Base backbone weights")
        print("Loaded DeiT-B weights.")
    return model
