"""Run from this directory. CPU by default."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from data import dataset, tasks, V, ids
from model import ImageVQ, Unified


def pack(vq, split, device):
    x,y,labels = split
    with torch.no_grad():
        a,b = [torch.cat([vq.encode(batch.to(device)) for batch in im.split(128)]) for im in (x,y)]
    pairs = list(tasks(a,b,labels))
    return [(torch.tensor(p,device=device),torch.tensor(q,device=device))
            for k in range(4) for p,q in [zip(*pairs[k::4])]]


def loss(net,p,q):
    # Predict target only, shifted by one. No future target in the input context.
    z = net(torch.cat([p,q[:,:-1]],1))[:,p.size(1)-1:]
    return F.cross_entropy(z.flatten(0,1),q.flatten())


def update(opt, value):
    opt.zero_grad()
    value.backward()
    opt.step()


def train(n, steps, device):
    torch.manual_seed(123)
    torch.set_num_threads(4)
    trainset, val = dataset(n,42), dataset(72,999)
    vq = ImageVQ().to(device)
    x = trainset[0].to(device)
    opt = torch.optim.AdamW(vq.parameters(), lr=.003)
    for i in range(200):
        batch = x[torch.randint(n,(32,))]
        update(opt,F.mse_loss(vq.pixels(vq.features(batch)),batch))
    vq.fit_book(x[:512])
    # Tune decoder on quantized patches, keeping token identities fixed.
    opt = torch.optim.AdamW(vq.decode_patch.parameters(),lr=.004)
    for i in range(100):
        batch = x[torch.randint(n,(32,))]
        with torch.no_grad():
            codes = vq.encode(batch)
        update(opt,F.mse_loss(vq.decode(codes),batch))
    vq.eval().requires_grad_(False)
    train_pairs, valid = [pack(vq, split, device) for split in (trainset,val)]
    net = Unified().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    with torch.no_grad():
        p,q = valid[2]
        baseline = (net.generate(p,6)==q).all(1).float().mean().item()
    history = []
    for i in range(steps+1):
        if i%200 == 0 or i==steps:
            with torch.no_grad():
                values = [round(loss(net,p,q).item(),4) for p,q in valid]
            history.append([i]+values)
            print('step, T2T, T2I, I2T, I2I:',history[-1],flush=True)
        if i==steps:
            break
        k = [0,1,2,3,1,3][i%6]
        p,q = train_pairs[k]
        idx = torch.randint(n,(32,))
        p,q = p[idx],q[idx]
        if k==1:
            p[torch.rand(32,device=device)<.15,1:] = ids('null')[0]
        update(opt,loss(net,p,q))
    Path('results').mkdir(exist_ok=True)
    torch.save(dict(model=net.state_dict(),vq=vq.state_dict(),history=history,
                    baseline=baseline,n=n,steps=steps),'results/demo.pt')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--samples',type=int,default=720)
    parser.add_argument('--steps',type=int,default=1200)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    train(args.samples,args.steps,args.device)
