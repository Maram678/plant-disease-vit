"""Vision Transformer assembled from individual PyTorch layers."""

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Split an image into square patches and project each one to a vector."""

    def __init__(self, image_size=224, patch_size=16, in_channels=3, embedding_dim=128):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size * in_channels
        self.projection = nn.Linear(self.patch_dim, embedding_dim)

    def forward(self, x):
        # [B, C, H, W] -> [B, C, H/P, W/P, P, P]
        patches = x.unfold(2, self.patch_size, self.patch_size)
        patches = patches.unfold(3, self.patch_size, self.patch_size)
        # Group by patch, then flatten: [B, num_patches, C * P * P]
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(x.shape[0], self.num_patches, self.patch_dim)
        return self.projection(patches)


class TransformerBlock(nn.Module):
    """Pre-norm encoder block: self-attention and an MLP, each with a residual."""

    def __init__(self, embedding_dim=128, num_heads=4, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        normalized = self.norm1(x)
        attention_output, _ = self.attention(normalized, normalized, normalized)
        x = x + attention_output
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT classifier that reads its prediction from a learnable CLS token."""

    def __init__(
        self,
        num_classes,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embedding_dim=128,
        num_heads=4,
        depth=6,
        mlp_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(image_size, patch_size, in_channels, embedding_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.patch_embedding.num_patches + 1, embedding_dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Sequential(
            *[TransformerBlock(embedding_dim, num_heads, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        x = self.patch_embedding(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.dropout(x + self.position_embedding)
        x = self.transformer(x)
        return self.head(self.norm(x[:, 0]))
