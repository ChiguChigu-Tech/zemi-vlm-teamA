"""Evaluate on 72 new renders of the same 18 semantic combinations."""
import json
from pathlib import Path
import torch
from PIL import Image
from data import dataset, sentence, K, V
from model import ImageVQ, Unified
from train import pack

ROOT = Path('results')


def grid(rows, name):
    # rows contain batches of RGB tensors
    matrix = torch.cat([torch.cat(list(row),2) for row in rows],1)
    pic = Image.fromarray((255*matrix.permute(1,2,0)).round().byte().numpy())
    pic.resize((pic.width*3,pic.height*3), Image.Resampling.NEAREST).save(ROOT/name)


@torch.no_grad()
def evaluate():
    torch.set_num_threads(4)
    state = torch.load(ROOT/'demo.pt',map_location='cpu',weights_only=True)
    vq,net = ImageVQ().eval(),Unified().eval()
    vq.load_state_dict(state['vq'])
    net.load_state_dict(state['model'])
    split = dataset(72,999)
    x,y,labels = split
    valid = pack(vq,split,'cpu')
    codes = vq.encode(x)
    rec = vq.decode(codes)
    counts = torch.bincount((codes-V).flatten(),minlength=K)
    probs = counts[counts>0].float()/counts.sum()
    metrics = dict(samples=state['n'],steps=state['steps'],validation=72,
                   reconstruction_mse=(x-rec).square().mean().item(),
                   used_codes=len(probs),codebook_size=K,
                   perplexity=(-(probs*probs.log()).sum()).exp().item(),
                   i2t_before=state['baseline'],losses=state['history'])
    examples = []
    for i,task in [(0,'t2t'),(2,'i2t')]:
        p,q = valid[i]
        pred = net.generate(p,q.size(1))
        metrics[task+'_exact'] = (pred==q).all(1).float().mean().item()
        for j in [0,4,8,12,16]:
            examples.append([task,sentence(p[j].tolist()) if i==0 else f'image {j}',
                             sentence(q[j].tolist()),sentence(pred[j].tolist())])
    def synth(k):
        return vq.decode(net.generate(valid[k][0],16,image=True))
    gen,edit = synth(1),synth(3)
    metrics['t2i_mse'] = (gen-x).square().mean().item()
    metrics['i2i_mse'] = (edit-y).square().mean().item()
    mask = x.sum(1)>0
    color = (edit*mask[:,None]).sum((2,3))
    target = torch.tensor([d for c,s,p,d in labels])
    metrics['edit_color_accuracy'] = ((color.argmax(1)==target)&
        (color.amax(1)>mask.sum((1,2))*.5)).float().mean().item()
    metrics['background_mse'] = (edit-x).square().permute(0,2,3,1)[~mask].mean().item()
    grid([a[:9] for a in [x,rec,gen,y,edit]],'comparison.png')
    grid([x[[0,4,8,12,16]]],'caption_inputs.png')
    rows=[]
    for temp in [.5,.8,1.,1.2]:
        row=[]
        for cfg in [1.,3.,5.,7.5]:
            torch.manual_seed(7)
            row.append(vq.decode(net.generate(valid[1][0][:1],16,True,cfg,temp)))
        rows.append(torch.cat(row))
    grid(rows,'guidance.png')
    metrics['examples'] = examples
    text=json.dumps(metrics,indent=2)
    (ROOT/'metrics.json').write_text(text,encoding='utf8')
    print(text)


if __name__=='__main__':
    evaluate()
