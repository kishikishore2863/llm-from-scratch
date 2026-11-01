from dataclasses import dataclass
import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # not really a 'bias', more of a mask but following the openAI/HF naming though
        self.register_buffer('bias', torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch
        # nh is "number of heads", hs is "head size" and C (number of channels) = nh * hs
        # e.g. in gpt, n_head = 12, hs = 64, so nh*hs=C=768 channels in the Transformer

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        

        # attention (materializes the large (T,T) matrix for all the queries and keys)

        # att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        # y = att @ v  # (B, nh, T, T) * (B, nh, T, hs) -> (B, nh, T, hs)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        # put projection
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        positions = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(positions)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss



    def configure_optimizers(self, weight_decay, learning_rate, device):
       #start with of the candiatte parameters
       param_dict = {pn: p for pn, p in self.named_parameters()}
       param_dict = {}
    

device ='cpu'
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends,'mps')and torch.backends.mps.is_available():
    device = 'mps'

print(f'using device:{device}')



#===================================
import time
import tiktoken

enc = tiktoken.get_encoding('gpt2')

class DataLoaderLite:
    def __init__(self,B,T):
        self.B=B
        self.T = T

        #at init load tokens from disk and store them in memory 
        with open(Path(__file__).parent / 'data' / 'tinyshakespeare.txt', 'r', encoding='utf-8') as f:
            text =f.read()
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        print(f'loaded {len(self.tokens)}tokens')
        print(f'1 epoch ={len(self.tokens)//(B*T)}batches')


        #state
        self.current_position =0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position+B*T+1]
        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)
        #adavace the position in the tensor
        self.current_position += B*T
        #if loading the next batch would be out of bounds, reset 
        if self.current_position + (B*T+1)>len(self.tokens):
            self.current_position = 0
        return x,y



train_loader = DataLoaderLite(B=4,T=1024)

config = GPTConfig(vocab_size=enc.n_vocab)
model = GPT(config)
model.to(device)


max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps =10
max_steps = 50
def get_lr(it):
    # 1) linear warmup for warmup_steps steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learining rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

#optimize
optimizer = torch.optim.AdamW(model.parameters(),lr=6e-4,betas=(0.9,0.95),eps=1e-8)
# optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device=device)


for step in range(max_steps):
    t0 = time.time()
    x,y = train_loader.next_batch()
    x,y = x.to(device),y.to(device)
    optimizer.zero_grad()
    logits,loss = model(x,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    #dtermine and set the learning rate for this iteration
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1-t0) #time difference in milliseconds
    tokens_processed = train_loader.B * train_loader.T
    tokens_pre_sec = tokens_processed / dt
    print(f'step {step} | loss :{loss.item():.6f} | norm: {norm:.4f} | dt:{dt*1000:.2f}ms | tok/sec: {tokens_pre_sec*1000:.2f}')


print(logits.shape)

Path(__file__).parent.joinpath('out').mkdir(exist_ok=True)
torch.save({'model': model.state_dict(), 'config': config.__dict__}, Path(__file__).parent / 'out' / 'gpt2_tinyshakespeare_tiktoken.pt')


#prefix token

num_return_sequences = 5
max_length =50

tokens = enc.encode("Hello ,I'm trained on Tiny sheaksphere")
tokens = torch.tensor(tokens, dtype=torch.long) #(8,)
tokens = tokens.unsqueeze(0).repeat(num_return_sequences,1)#(5,8)
x = tokens.to(device)




#appending genrated tokens and decoding
torch.manual_seed(42)
if device == 'cuda':
    torch.cuda.manual_seed(42)
while x.size(1)<max_length:
    with torch.no_grad():
        logits, _ = model(x[:, -model.config.block_size:])
        #take the logits at the last position
        logits = logits[:,-1,:]#(B,vocab_size)
        #get the probabilites
        probs = F.softmax(logits,dim=-1)
        #do top-k sampling of 50
        #topk_probs here bcomes(5,50), topk_indices is (5,50)
        topk_probs,topk_indices = torch.topk(probs,50,dim=-1)
        #select a token from the top-k probabilities 
        ix = torch.multinomial(topk_probs,1)#(B,1)
        #gather the corresponding indices
        xcol = torch.gather(topk_indices, -1, ix)#(B,1)
        #append to the sequesnce
        x = torch.cat((x,xcol),dim=1)


print('Generated sequences:')
for i in range(num_return_sequences):
    tokens = x[i,:max_length].tolist()
    decoded = enc.decode(tokens)
    print('>',decoded)