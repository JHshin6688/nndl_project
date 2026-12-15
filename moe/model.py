"""DINO features -> linear projection -> 3-layer decoder with one top-1 MoE layer.

In the MoE block the feed-forward part is split by position type: word positions go through the router and
the 8 experts, the 196 image positions go through one ordinary FFN and never reach the router."""
import torch, torch.nn as nn, torch.nn.functional as F
from data import PAD, MAX_WORDS

N_IMG = 196

def ffn(d):
    return nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

class MoE(nn.Module):
    def __init__(self, d, n_experts=8):
        super().__init__()
        self.n = n_experts
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(ffn(d) for _ in range(n_experts))
        self.zero = None   # bool [B,T]: zero the MoE output here (ablation)
        self.remap = None  # long [n]: tokens routed to i are processed by expert remap[i] (swap)

    def forward(self, h, valid):
        """h: [B, T, d], the word positions only. valid: bool [B, T], False at padding."""
        B, L, d = h.shape
        x = h.reshape(B * L, d)
        p = F.softmax(self.router(x).float(), dim=-1)
        top_p, e = p.max(-1)
        run = e if self.remap is None else self.remap[e]
        out = None
        for i in range(self.n):
            idx = (run == i).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y = self.experts[i](x[idx])
            if out is None:
                out = y.new_zeros(B * L, d)
            out.index_copy_(0, idx, y)
        out = out * top_p.unsqueeze(-1).to(out.dtype)  # weight stays p of the originally routed expert
        if self.zero is not None:
            out = out.masked_fill(self.zero.reshape(-1, 1), 0)
        # Switch-style balance loss over the word positions of the batch, padding excluded
        m = valid.reshape(-1)
        f = F.one_hot(e[m], self.n).float().mean(0)
        self.aux = self.n * (f * p[m].mean(0)).sum()
        self.route = e.reshape(B, L)
        self.probs = p.reshape(B, L, self.n)
        return out.reshape(B, L, d)

class Block(nn.Module):
    def __init__(self, d, heads, moe):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.is_moe = moe
        self.mlp = MoE(d) if moe else ffn(d)
        self.img_ffn = ffn(d) if moe else None  # MoE block only: the FFN of the image positions

    def forward(self, x, mask, valid):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        h = self.n2(x)
        if not self.is_moe:
            return x + self.mlp(h)
        img = self.img_ffn(h[:, :N_IMG])
        word = self.mlp(h[:, N_IMG:], valid[:, N_IMG:])
        return x + torch.cat([img, word.to(img.dtype)], 1)

class Captioner(nn.Module):
    def __init__(self, vocab_size, d=384, heads=6, layers=3, moe_layer=1):
        """moe_layer: 0 or 1 (a non-final layer); -1 = dense baseline."""
        super().__init__()
        assert moe_layer < layers - 1
        self.proj = nn.Linear(384, d)
        self.img_pos = nn.Parameter(torch.randn(N_IMG, d) * 0.02)
        self.word = nn.Embedding(vocab_size, d)
        self.word_pos = nn.Parameter(torch.randn(MAX_WORDS + 2, d) * 0.02)
        nn.init.normal_(self.word.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads, i == moe_layer) for i in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.word.weight
        self.moe = self.blocks[moe_layer].mlp if moe_layer >= 0 else None

    def forward(self, feats, words):
        B, T = words.shape
        L = N_IMG + T
        x = torch.cat([self.proj(feats) + self.img_pos, self.word(words) + self.word_pos[:T]], 1)
        # image tokens see all image tokens; words see all image tokens and earlier words
        mask = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        mask[:N_IMG, :N_IMG] = True
        valid = torch.cat([torch.ones(B, N_IMG, dtype=torch.bool, device=x.device), words != PAD], 1)
        for blk in self.blocks:
            x = blk(x, mask, valid)
        return self.head(self.norm(x[:, N_IMG:]))
