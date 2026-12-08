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

        # lower triangular mask

        self.register_buffer( # non trainable utility matrix for preventing leak
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size)
        )
    def forward(self, x):
        B, T, C = x.size()

        # project onto Q K V

        q, k, v = self.c_attn(x).split(self.n_embd, dim = 2)
        head_size = C // self.n_head # size of attention head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # scaled dot product attention
        att = (q @ k.transpose(-2, -1)) * (head_size**0.5)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('inf'))
        att = F.softmax(att, dim = -1)

        # weighted sum back to B, T, C
        y = att @ v
        y = y.transpose(1,2).contiguous().view(B, T, C)
        return self.c_proj(y)
    


        