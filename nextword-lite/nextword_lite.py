# NextWord-Lite: word-level autocomplete Transformer (script version of my_project.ipynb)

# A small decoder-only Transformer (self-attention) that predicts the next word, built from scratch in PyTorch.
# Grammar-generated corpus; no dataset download is required.

import math, random, time, copy, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from dataclasses import dataclass

SEED = 7
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

@dataclass
class Config:
    n_sentences: int = 7000
    block: int = 24
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.1
    batch: int = 64
    steps: int = 1200
    warmup: int = 200
    lr_factor: float = 0.2
    eval_every: int = 100
    eval_batches: int = 20
    clip: float = 1.0

cfg = Config()

# 1. Grammar-based corpus and word-level tokenizer
SUBJ = [("the model","the models"),("the student","the students"),("the network","the networks"),
        ("the teacher","the teachers"),("the engineer","the engineers"),("the robot","the robots"),
        ("the system","the systems"),("the researcher","the researchers")]
DIST = [("the image","the images"),("the dataset","the datasets"),("the sentence","the sentences"),
        ("the signal","the signals"),("the graph","the graphs"),("the report","the reports")]
REL  = [("reads","read"),("sees","see"),("checks","check"),("studies","study"),("scans","scan")]
MAIN = [("learns","learn"),("predicts","predict"),("improves","improve"),("needs","need"),
        ("uses","use"),("finds","find")]
OBJ  = ["good patterns","more data","clear labels","fast results","small errors","useful features"]

def make_corpus(n_total, seed=SEED):
    rng, seen = random.Random(seed), {}
    while len(seen) < n_total:
        r, sn, dn = rng.random(), rng.randint(0, 1), rng.randint(0, 1)
        subj, obj = rng.choice(SUBJ)[sn].split(), rng.choice(OBJ).split()
        i, j = rng.randrange(len(REL)), rng.randrange(len(MAIN))
        if r < 0.6:
            dist = rng.choice(DIST)[dn].split()
            toks = subj + ["that", REL[i][sn]] + dist + [MAIN[j][sn]] + obj + ["."]
            meta = dict(tpl="A", sn=sn, dn=dn, cut=len(subj) + 2 + len(dist))
        elif r < 0.8:
            toks = subj + [MAIN[j][sn]] + obj + ["."]
            meta = dict(tpl="B", sn=sn, dn=-1, cut=len(subj))
        else:
            toks = ["why", ["does", "do"][sn]] + subj + [MAIN[j][1]] + obj + ["?"]
            meta = dict(tpl="C", sn=sn, dn=-1, cut=2 + len(subj))
        seen[" ".join(toks)] = dict(toks=toks, **meta)
    items = list(seen.values()); rng.shuffle(items)
    return items

items = make_corpus(cfg.n_sentences)
n = len(items); n_tr, n_va = int(.8 * n), int(.1 * n)
train_items, val_items, test_items = items[:n_tr], items[n_tr:n_tr+n_va], items[n_tr+n_va:]
print(f"unique sentences -> train {len(train_items)} | val {len(val_items)} | test {len(test_items)}")

specials = ["<bos>", "<eos>", "<unk>"]
words = sorted({w for it in train_items for w in it["toks"]})
itos = specials + words
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos); BOS, EOS, UNK = stoi["<bos>"], stoi["<eos>"], stoi["<unk>"]

def encode_words(ws): return [stoi.get(w, UNK) for w in ws]
def decode_ids(ids): return " ".join(itos[i] for i in ids)

def to_stream(item_list):
    ids = []
    for it in item_list: ids += [BOS] + encode_words(it["toks"]) + [EOS]
    return torch.tensor(ids, dtype=torch.long, device=device)

train_data, val_data, test_data = to_stream(train_items), to_stream(val_items), to_stream(test_items)

def get_batch(data):
    ix = torch.randint(len(data) - cfg.block - 1, (cfg.batch,), device=data.device)
    x = torch.stack([data[i:i+cfg.block] for i in ix])
    y = torch.stack([data[i+1:i+cfg.block+1] for i in ix])
    return x, y

# 2. Transformer with explicit causal self-attention
class SelfAttention(nn.Module):
    def __init__(s, d, h, p):
        super().__init__()
        s.h, s.dk = h, d // h
        s.wq, s.wk, s.wv, s.wo = (nn.Linear(d, d) for _ in range(4))
        s.drop = nn.Dropout(p)
        s.last = None
    def forward(s, x, mask):
        B, T, D = x.shape
        q, k, v = (w(x).view(B, T, s.h, s.dk) for w in (s.wq, s.wk, s.wv))
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(s.dk)
        scores = scores.masked_fill(~mask[:T, :T], float("-inf"))
        a = F.softmax(scores, dim=-1)
        s.last = a.detach()
        out = torch.einsum("bhqk,bkhd->bqhd", s.drop(a), v).reshape(B, T, D)
        return s.wo(out)

class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.attn = SelfAttention(c.d_model, c.n_heads, c.dropout)
        s.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.ReLU(), nn.Linear(c.d_ff, c.d_model))
        s.ln1, s.ln2, s.drop = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model), nn.Dropout(c.dropout)
    def forward(s, x, mask):
        x = s.ln1(x + s.drop(s.attn(x, mask)))
        return s.ln2(x + s.drop(s.ff(x)))

def sinusoidal(T, d):
    pos, i = torch.arange(T).unsqueeze(1), torch.arange(0, d, 2).unsqueeze(0)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d); pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe

class NextWordTransformer(nn.Module):
    def __init__(s, c, vocab):
        super().__init__()
        s.c = c
        s.emb = nn.Embedding(vocab, c.d_model)
        s.register_buffer("pe", sinusoidal(c.block, c.d_model))
        s.register_buffer("mask", torch.tril(torch.ones(c.block, c.block, dtype=torch.bool)))
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        s.drop = nn.Dropout(c.dropout)
        s.head = nn.Linear(c.d_model, vocab, bias=False); s.head.weight = s.emb.weight
        nn.init.normal_(s.emb.weight, std=c.d_model ** -0.5)
    def forward(s, idx):
        T = idx.size(1)
        x = s.drop(s.emb(idx) * math.sqrt(s.c.d_model) + s.pe[:T])
        for b in s.blocks: x = b(x, s.mask)
        return s.head(x)

model = NextWordTransformer(cfg, V).to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e3:.1f}K")

# 3. Evaluation and bigram baseline
@torch.no_grad()
def evaluate(logit_fn, data):
    T = cfg.block; m = (len(data) - 1) // T * T
    X, Y = data[:m].view(-1, T), data[1:m+1].view(-1, T)
    tl, n, h1, h3 = 0.0, 0, 0, 0
    for i in range(0, len(X), 64):
        logits, y = logit_fn(X[i:i+64]).float(), Y[i:i+64]
        keep = y != BOS
        lg, yy = logits[keep], y[keep]
        tl += F.cross_entropy(lg, yy, reduction="sum").item(); n += yy.numel()
        top3 = lg.topk(3, dim=-1).indices
        h1 += (top3[:, 0] == yy).sum().item(); h3 += (top3 == yy[:, None]).any(1).sum().item()
    return dict(loss=tl / n, ppl=math.exp(tl / n), top1=h1 / n, top3=h3 / n)

counts = torch.full((V, V), 0.01, device=device)
for a, b in zip(train_data[:-1].tolist(), train_data[1:].tolist()): counts[a, b] += 1
bigram_logp = torch.log(counts / counts.sum(1, keepdim=True))
bigram_fn = lambda X: bigram_logp[X]
bi_val, bi_test = evaluate(bigram_fn, val_data), evaluate(bigram_fn, test_data)
print(f"Bigram baseline | test ppl {bi_test['ppl']:.2f} | top-1 {bi_test['top1']*100:.1f}% | top-3 {bi_test['top3']*100:.1f}%")

# 4. Training with Adam and Noam learning-rate schedule
opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
def noam(step):
    return cfg.lr_factor * cfg.d_model ** -0.5 * min(step ** -0.5, step * cfg.warmup ** -1.5)

hist = dict(step=[], train=[], val=[]); best_val, best_state, t0 = 1e9, None, time.time()
model.train()
for step in range(1, cfg.steps + 1):
    for g in opt.param_groups: g["lr"] = noam(step)
    x, y = get_batch(train_data)
    loss = F.cross_entropy(model(x).view(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip); opt.step()
    if step % cfg.eval_every == 0 or step == 1:
        model.eval()
        with torch.no_grad():
            tr = np.mean([F.cross_entropy(model(a).view(-1, V), b.reshape(-1)).item() for a, b in (get_batch(train_data) for _ in range(cfg.eval_batches))])
            va = np.mean([F.cross_entropy(model(a).view(-1, V), b.reshape(-1)).item() for a, b in (get_batch(val_data) for _ in range(cfg.eval_batches))])
        model.train()
        hist["step"].append(step); hist["train"].append(tr); hist["val"].append(va)
        if va < best_val: best_val, best_state = va, copy.deepcopy(model.state_dict())
        print(f"step {step:5d} | train {tr:.3f} | val {va:.3f} | val ppl {math.exp(va):6.2f} | lr {noam(step):.2e} | {time.time()-t0:.0f}s")
model.load_state_dict(best_state); model.eval()
print("Best validation loss:", round(best_val, 4))

plt.figure(figsize=(7, 4))
plt.plot(hist["step"], hist["train"], label="train"); plt.plot(hist["step"], hist["val"], label="validation")
plt.xlabel("training step"); plt.ylabel("cross-entropy loss"); plt.title("NextWord-Lite training curve")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("fig_training_curve.png", dpi=130); plt.show()

# 5. Test results: Transformer vs bigram baseline
tf_fn = lambda X: F.log_softmax(model(X), dim=-1)
tf_test = evaluate(tf_fn, test_data)
print(f"{'':18}{'perplexity':>12}{'top-1 acc':>12}{'top-3 acc':>12}")
print(f"{'Bigram baseline':18}{bi_test['ppl']:12.2f}{bi_test['top1']*100:11.1f}%{bi_test['top3']*100:11.1f}%")
print(f"{'Transformer':18}{tf_test['ppl']:12.2f}{tf_test['top1']*100:11.1f}%{tf_test['top3']*100:11.1f}%")
print(f"(random guessing would give perplexity {V})")

# Subject-verb agreement probe on unseen sentences
sg_verbs = [stoi[m[0]] for m in MAIN]; pl_verbs = [stoi[m[1]] for m in MAIN]
probes = [it for it in test_items if it["tpl"] == "A" and it["sn"] != it["dn"]]

@torch.no_grad()
def agreement_acc(next_dist_fn):
    ok = 0
    for it in probes:
        prefix = torch.tensor([[BOS] + encode_words(it["toks"][:it["cut"]])], device=device)
        p = next_dist_fn(prefix)
        good, bad = (sg_verbs, pl_verbs) if it["sn"] == 0 else (pl_verbs, sg_verbs)
        ok += int(p[good].sum() > p[bad].sum())
    return ok / len(probes)

tf_next = lambda prefix: F.softmax(model(prefix)[0, -1].float(), -1)
bi_next = lambda prefix: F.softmax(bigram_logp[prefix[0, -1]], -1)
agr_bi, agr_tf = agreement_acc(bi_next), agreement_acc(tf_next)
print(f"Probe sentences (subject/distractor mismatch): {len(probes)}")
print(f"Bigram baseline agreement accuracy : {agr_bi*100:5.1f}%")
print(f"Transformer     agreement accuracy : {agr_tf*100:5.1f}%")

fig, ax = plt.subplots(figsize=(7, 4)); names = ["top-1 accuracy", "top-3 accuracy", "agreement probe"]
bv = [bi_test["top1"]*100, bi_test["top3"]*100, agr_bi*100]; tv = [tf_test["top1"]*100, tf_test["top3"]*100, agr_tf*100]
xs = np.arange(3); ax.bar(xs - .18, bv, .36, label="Bigram baseline"); ax.bar(xs + .18, tv, .36, label="Transformer")
ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylabel("%"); ax.set_ylim(0, 105); ax.legend(); ax.grid(axis="y", alpha=.3)
ax.set_title("Transformer vs bigram baseline (unseen test sentences)")
plt.tight_layout(); plt.savefig("fig_results.png", dpi=130); plt.show()

# 6. Autocomplete demo
def suggest(text, k=3):
    ids = torch.tensor([[BOS] + encode_words(text.split())], device=device)
    with torch.no_grad(): p = F.softmax(model(ids[:, -cfg.block:])[0, -1].float(), -1)
    top = p.topk(k)
    return [(itos[i], round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]

for prefix in ["the models that read the image", "the student that sees the graphs", "why do the", "why does the teacher",
               "the network", "the robots that scan the report"]:
    print(f"{prefix!r:42} -> {suggest(prefix)}")

@torch.no_grad()
def complete(text, max_new=12):
    ids = [BOS] + encode_words(text.split())
    for _ in range(max_new):
        nxt = model(torch.tensor([ids[-cfg.block:]], device=device))[0, -1].argmax().item()
        if nxt == EOS: break
        ids.append(nxt)
    return decode_ids(ids[1:])

print()
for p in ["the engineers that check the dataset", "the teacher that studies the signals", "why does the system"]:
    print("  ", complete(p))

# 7. Visualise self-attention
sent = "the models that read the image learn good patterns ."
ids = torch.tensor([[BOS] + encode_words(sent.split())], device=device)
with torch.no_grad(): model(ids)
toks = ["<bos>"] + sent.split()

def heatmaps(layer, fname=None):
    fig, axes = plt.subplots(1, cfg.n_heads, figsize=(4.2 * cfg.n_heads, 4.4))
    for h, ax in enumerate(axes):
        ax.imshow(model.blocks[layer].attn.last[0, h].cpu(), cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(toks))); ax.set_xticklabels(toks, rotation=90, fontsize=8)
        ax.set_yticks(range(len(toks))); ax.set_yticklabels(toks, fontsize=8)
        ax.set_title(f"Layer {layer} | Head {h}")
    plt.tight_layout()
    if fname: plt.savefig(fname, dpi=120)
    plt.show()

heatmaps(0, "fig_attention_layer0.png")
heatmaps(cfg.n_layers - 1, "fig_attention_last_layer.png")

q, subj_pos = toks.index("image"), toks.index("models")
print(f"Attention from 'image' (query) to 'models' (subject, {q - subj_pos} words away):")
for L in range(cfg.n_layers):
    row = model.blocks[L].attn.last[0, :, q, :]
    print(f"  layer {L}: " + "  ".join(f"head{h}={row[h, subj_pos].item()*100:4.0f}%" for h in range(cfg.n_heads)))

# 8. Save model and metrics
torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "itos": itos}, "nextword_lite.pt")
json.dump(dict(bigram=dict(bi_test, agreement=agr_bi), transformer=dict(tf_test, agreement=agr_tf), vocab=V,
               params=sum(p.numel() for p in model.parameters())), open("results.json", "w"), indent=2)
print("Saved nextword_lite.pt and results.json")
