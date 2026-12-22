import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self,img_size=28,patch_size=4,in_channels=1,embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self,embed_dim,seq_len):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1,seq_len+1,embed_dim))

    def forward(self,x):
        x = x + self.pos_emb
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self,embed_dim,num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim,num_heads,batch_first=True)

    def forward(self,x):
        return self.attention(x,x,x)[0]

class TransformerEncoderBlock(nn.Module):
    def __init__(self,embed_dim, num_heads, mlp_dims):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim,num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dims),
            nn.ReLU(),
            nn.Linear(mlp_dims, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self,x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    def __init__(self, img_size=28,patch_size=4,num_classes=10,embed_dim=256,num_heads=8,mlp_dim=512,depth=4,in_channels=1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size=img_size,patch_size=patch_size,in_channels=in_channels)
        self.pos_enc = PositionalEncoding(embed_dim,(img_size//patch_size)**2)
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim) for _ in range(depth)
        ])
        self.cls_token = nn.Parameter(torch.randn(1,1,embed_dim))
        self.mlp_head = nn.Linear(embed_dim, num_classes)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self,x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_enc(x)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x)
        return self.mlp_head(x[:,0])