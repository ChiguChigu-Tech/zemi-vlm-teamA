"""Synthetic 32x32 images and aligned tasks. No downloads."""
import torch

COLORS = ['red', 'green', 'blue']
SHAPES = ['circle', 'square', 'triangle']
SIDES = ['left', 'right']
WORDS = 'pad t2t t2i i2t i2i null change to a on the is'.split() + COLORS + SHAPES + SIDES
V = len(WORDS)
K = 64


def ids(text):
    return [WORDS.index(w) for w in text.split()]


def sentence(seq):
    return ' '.join(WORDS[i] for i in seq)


def caption(c, s, p):
    return f'a {COLORS[c]} {SHAPES[s]} on the {SIDES[p]}'


def draw(c, s, p, dx=0., dy=0., radius=5.5):
    y, x = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing='ij')
    x, y = x - (8 + 15*p + dx), y - (15.5 + dy)
    mask = [x.square()+y.square() <= radius**2,
            torch.maximum(x.abs(), y.abs()) <= radius,
            (y.abs() <= radius) & (2*x.abs() <= y+radius)][s]
    im = torch.zeros(3, 32, 32)
    im[c, mask] = 1
    return im


def dataset(n, seed):
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        c, s, p = i % 3, i//3 % 3, i//9 % 2
        dst = (c+1+i//18 % 2) % 3
        a, b, d = torch.rand(3, generator=rng).tolist()
        geo = (2*a-1, 4*b-2, 5+d)
        rows.append((draw(c,s,p,*geo), draw(dst,s,p,*geo), (c,s,p,dst)))
    x, y, labels = zip(*rows)
    return torch.stack(x), torch.stack(y), labels


def tasks(x, y, labels):
    for im, edited, (c,s,p,dst) in zip(x.tolist(), y.tolist(), labels):
        cap = ids(caption(c,s,p))
        yield ids('t2t the '+SHAPES[s]+' on the '+SIDES[p]+' is '+COLORS[c]+' a'), cap[1:]
        yield ids('t2i') + cap, im
        yield ids('i2t') + im, cap
        yield ids('i2i') + im + ids('change to '+COLORS[dst]), edited
