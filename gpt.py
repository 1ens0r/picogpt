# imports
import torch
import torch.nn as nn
import torch.nn.functional as F

# hyperparameters
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 300
eval_iters = 200
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
vocab_size = 65
n_embd = 32

torch.manual_seed(1337)

# read the data
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

length = len(text)
print("length of the dataset - ", length)

# build out the vocabulary of the dataset
chars = sorted(list(set(text)))
vocab_size = len(chars) # size = 65

# create encode decode functions
stoi = {s : i for i,s in enumerate(chars)}
itos = {i : s for s,i in stoi.items()}

def encode(s):
    out = []
    for i in s:
        out.append(stoi[i])
    return out
def decode(s):
    out = ""
    for i in s:
        out+=itos[i]
    return out

# preparing the data 
data = torch.tensor(encode(text), dtype=torch.long)

# split into train and val
limit = int(0.9 * len(data))
Xtr = data[:limit] # (torch.Size([1003854])
Xval = data[limit:] # torch.Size([111540])

def get_batch(split):
    data = Xtr if split=='train' else Xval
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

# the fun part
class Head(nn.Module):

    # one head of self attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias= False)
        self.value = nn.Linear(n_embd, head_size, bias= False)
        self.query = nn.Linear(n_embd, head_size, bias= False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # part of the architecture but not trainable

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        v = self.value(x)
        q = self.query(x)

        # compute attention scores

        wei = q @ k.transpose(-2, -1) * (C**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T]==0, float("-inf"))
        wei = F.softmax(wei, dim = -1)

        # aggregate with all the values

        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size=head_size) for _ in range(num_heads)])

    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim = -1) # concat every head output in channel dim

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, num_heads):
        super().__init__()
        head_size = n_embd//num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = self.sa(x)
        x = self.ffwd(x)
        return x


class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(4, n_embd//4)
        self.ffwd = FeedForward(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size) # to get the model's internal embedding state onto the vocab space

    def forward(self, idx, targets=None):   
        B, T = idx.shape
        token_embeddings = self.token_embedding_table(idx) #(B,T,C)
        position_embeddings = self.position_embedding_table(torch.arange(T, device=device)) # positional embeddings to denote order in each batch (T,C)
        x = position_embeddings + token_embeddings # (B, T, C) yayy
        sa_out = self.sa_heads(x)
        ffwd_out = self.ffwd(sa_out)
        logits = self.lm_head(ffwd_out) # (B, T, voacb_size)

        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T, C) # pytorch expects this dim
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
        
m = BigramLanguageModel().to(device) # vocab size is hyperparameter

# optimiser
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for it in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if it % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
m.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)

print("===========================OUTPUT===========================")
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))


# step 99900: train loss 2.4754, val loss 2.4926
