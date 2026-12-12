from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

# GPT config (hyperparameters)
@dataclass
class GPTconfig:
    block_size: int = 1024 # max context length
    vocab_size: int = 50257 # GPT2 BPE vocab size
    n_layer: int  = 12 # 12 Transformer blocks
    n_head: int = 12 # number of attention heads
    n_embd: int = 768 # internal embeddings

# causal self attention block

class CausalSelfAttention(nn.Module):
    def __init__(self, config : GPTconfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd) # split incoming matrix into q.k.v dims
        self.c_proj = nn.Linear(config.n_embd, config.n_embd) # to bring back all attention heads' results into embedding space
        self.n_head = config.n_head
        self.n_embd = config.n_embd

        # upper triangular mask
        future_mask = torch.triu(torch.ones(config.block_size, config.block_size, dtype=torch.bool), diagonal=1) # triu puts 1s on upper
        self.register_buffer("future_mask", future_mask) # non trainable mask

    def forward(self, x):
        B, T, C = x.size()

        # project onto Q K V each with [b, t, 768]
        q, k, v = self.c_attn(x).split(self.n_embd, dim = 2) # chops dim=2 into 3x768 channels
        head_size = C // self.n_head # size of attention head 768//12 = 64
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2) # shape - [B, 12, T, 64] the last 768 into 12x64
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2) # transpose(1,2) transpose dim2 to dim1 and vice versa
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # scaled dot product attention
        att = (q @ k.transpose(-2, -1)) * (head_size**-0.5) # (B, 12, T, T)
        att = att.masked_fill(self.future_mask[:T, :T], float('-inf')) # dynamic mask
        att = F.softmax(att, dim = -1)

        # weighted sum back to B, T, C
        y = att @ v
        y = y.transpose(1,2).contiguous().view(B, T, C) # transpose - (B, 12, T, 64)  to  (B, T, 12, 64)
        return self.c_proj(y) # project back into embedding space
    


        