import torch
from torch import nn
from torch.nn import functional as F
from data import K, V, WORDS

TEXT_START = WORDS.index("a")

def block(width):
    return nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., batch_first=True, activation='gelu')


class ImageVQ(nn.Module):
    """ViT contextual patch features, nearest-code lookup and patch decoder."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(192, 64)
        self.pos = nn.Parameter(torch.randn(1,16,64)*.02)
        self.vit = block(64)
        self.decode_patch = nn.Linear(64,192)
        self.register_buffer('book', torch.zeros(K,64))

    def features(self, images):
        patches = F.pixel_unshuffle(images,8).flatten(2).transpose(1,2)
        return self.vit(self.proj(patches)+self.pos)

    def pixels(self, z):
        a = self.decode_patch(z).transpose(1,2).reshape(-1,192,4,4)
        return F.pixel_shuffle(a,8).sigmoid()

    @torch.no_grad()
    def fit_book(self, images):
        # Lloyd iterations on the training split only, with farthest-first seeds.
        z = self.features(images).reshape(-1,64)
        dist = torch.full((len(z),), float('inf'), device=z.device)
        j = 0
        for center in self.book:
            center.copy_(z[j])
            dist = torch.minimum(dist,(z-center).square().sum(1))
            j = dist.argmax()
        for _ in range(10):
            idx = torch.cdist(z,self.book).argmin(1)
            counts = torch.bincount(idx,minlength=K)[:,None]
            means = torch.zeros_like(self.book).index_add_(0,idx,z)/counts.clamp_min(1)
            self.book.copy_(torch.where(counts>0,means,self.book))

    def encode(self, images):
        return torch.cdist(self.features(images), self.book).argmin(-1)+V

    def decode(self, ids):
        return self.pixels(self.book[ids-V])


class Unified(nn.Module):
    """One causal network and one vocabulary for all four tasks."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V+K,64)
        self.pos = nn.Parameter(torch.randn(1,40,64)*.1)
        self.layers = nn.ModuleList([block(64),block(64)])
        self.head = nn.Linear(64,V+K)
        self.register_buffer('mask',torch.ones(40,40,dtype=torch.bool).triu(1))

    def forward(self,x):
        n = x.shape[1]
        h = self.embed(x)+self.pos[:,:n]
        for layer in self.layers:
            h = layer(h,src_mask=self.mask[:n,:n])
        return self.head(h)

    @torch.no_grad()
    def generate(self,prefix,n,image=False,cfg=1.,temperature=0.):
        x = prefix
        start = x.size(1)
        for _ in range(n):
            logits = self(x)[:,-1]
            if cfg != 1.:
                blank = x.clone()
                blank[:,1:start] = WORDS.index("null")
                base = self(blank)[:,-1]
                logits = base + cfg*(logits-base)
            logits = logits[:,V:] if image else logits[:,TEXT_START:V]
            if temperature:
                choice = torch.multinomial((logits/temperature).softmax(-1),1)
            else:
                choice = logits.argmax(-1,keepdim=True)
            x = torch.cat([x,choice+(V if image else TEXT_START)],1)
        return x[:,start:]
