
# bass_experiments.py — Paper B experiments (ESC-50, 5-fold CV). Generated in the paper chat; port as-is (spec B0).
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, snntorch as snn
from snntorch import surrogate
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(2)
E_MAC, E_AC = 4.6, 0.9          # pJ, 45 nm 32-bit float (Horowitz 2014) - same constants as AVRLM / STEP
NATURE = ["rain","wind","crickets","insects","chirping_birds","sea_waves","crackling_fire",
          "water_drops","thunderstorm","frog","pouring_water","crow","rooster","hen","sheep","cow","pig","dog","cat"]
THREATS = {"T1_chainsaw":["chainsaw"], "T2_intrusion":["chainsaw","hand_saw","engine","footsteps"]}

# ---------------- encoders: (B,T,M) normalised log-mel -> (B,T,C) network input ----------------
def enc_direct(z, **k): return z                                   # analog current (layer-1 does MACs)
def enc_rate(z, gen=None, **k):
    p = torch.sigmoid(z - 1.0)                                       # bias -1 => sparser code
    return (torch.rand(p.shape, generator=gen) < p).float()
def enc_delta(z, theta=0.35, **k):                                   # send-on-delta, ON/OFF channels
    B,T,M = z.shape; ref = z[:,0].clone(); out = torch.zeros(B,T,2*M)
    for t in range(1,T):
        d = z[:,t]-ref; up = (d>theta).float(); dn = (d<-theta).float()
        ref = ref + theta*(up-dn); out[:,t,:M]=up; out[:,t,M:]=dn
    return out
ENCODERS = {"direct":(enc_direct,40), "rate":(enc_rate,40), "delta":(enc_delta,80)}

# ---------------- spiking detector: FC-LIF x2 + leaky-integrator readout ----------------
class SNN(nn.Module):
    def __init__(s, n_in, h1=128, h2=64, beta=0.9):
        super().__init__(); sg = surrogate.fast_sigmoid(slope=25)
        s.fc1, s.fc2, s.fc3 = nn.Linear(n_in,h1), nn.Linear(h1,h2), nn.Linear(h2,2)
        s.lif1 = snn.Leaky(beta=beta, spike_grad=sg); s.lif2 = snn.Leaky(beta=beta, spike_grad=sg)
        s.beta = beta
    def forward(s, x, record=False):                                  # x (B,T,C)
        B,T,_ = x.shape; m1=s.lif1.init_leaky(); m2=s.lif2.init_leaky(); m3=torch.zeros(B,2)
        outs=[]; rec={"in":[], "s1":[], "s2":[], "m1":[]}
        for t in range(T):
            s1,m1 = s.lif1(s.fc1(x[:,t]), m1); s2,m2 = s.lif2(s.fc2(s1), m2)
            m3 = s.beta*m3 + s.fc3(s2); outs.append(m3)
            if record: rec["in"].append(x[:,t]); rec["s1"].append(s1); rec["s2"].append(s2); rec["m1"].append(m1)
        logits = torch.stack(outs,1).mean(1)
        return (logits, {k:torch.stack(v,1) for k,v in rec.items()}) if record else logits

def snn_ops(model, rec, analog_input):
    """Per-sample op counts. Layer-1 is dense MACs if input is analog, else ACs on input spikes."""
    T = rec["s1"].shape[1]; h1,h2 = model.fc1.out_features, model.fc2.out_features
    n_in_events = (rec["in"]!=0).float().sum((1,2))
    l1 = (rec["in"].shape[2]*h1*T)*torch.ones_like(n_in_events) if analog_input else n_in_events*h1
    l2 = rec["s1"].sum((1,2))*h2; l3 = rec["s2"].sum((1,2))*2
    neur = torch.full_like(l2, (h1+h2+2)*T)                             # membrane decay+add per neuron per step
    mac = (l1 if analog_input else 0) + neur
    ac  = (0 if analog_input else l1) + l2 + l3
    return {"mac":mac, "ac":ac, "energy_pJ":mac*E_MAC+ac*E_AC,
            "rate_s1":rec["s1"].mean((1,2)), "rate_s2":rec["s2"].mean((1,2)), "in_density":(rec["in"]!=0).float().mean((1,2))}

# ---------------- CNN baseline: compact depthwise-separable CNN (MobileNet-like) ----------------
def dw(cin,cout,s): return nn.Sequential(nn.Conv2d(cin,cin,3,s,1,groups=cin,bias=False),nn.BatchNorm2d(cin),nn.ReLU(),
                                         nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU())
class DSCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(1,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
                            dw(32,64,2), dw(64,64,1), dw(64,128,2), nn.AdaptiveAvgPool2d(1))
        s.fc = nn.Linear(128,2)
    def forward(s,x): return s.fc(s.f(x.unsqueeze(1)).flatten(1))
def cnn_macs(model, T=101, M=40):
    macs=[0]
    def hook(m,i,o):
        if isinstance(m,nn.Conv2d): macs[0]+=o.numel()//o.shape[0]*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1]
        if isinstance(m,nn.Linear): macs[0]+=m.in_features*m.out_features
    hs=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,(nn.Conv2d,nn.Linear))]
    model.eval();
    with torch.no_grad(): model(torch.zeros(1,T,M))
    for h in hs: h.remove()
    return macs[0]

# ---------------- data helpers ----------------
def mel_power(X): return np.exp(X)
def mix_logmel(sig, noise, snr_db):                                    # mix in mel-power domain (training aug)
    ps, pn = np.exp(sig), np.exp(noise)
    g = ps.sum()/(pn.sum()*10**(snr_db/10)+1e-12)
    return np.log(ps + g*pn).astype(np.float32)

def standardise(X, mu, sd): return (X-mu)/sd

def metrics(y, score, thr):
    pred = (score>=thr).astype(int); neg = y==0
    fpr = pred[neg].mean() if neg.any() else np.nan
    return {"auroc":roc_auc_score(y,score), "ap":average_precision_score(y,score), "f1":f1_score(y,pred,zero_division=0),
            "recall":pred[y==1].mean(), "fpr":fpr, "fa_per_hour":fpr*720}   # 720 five-second windows per hour

def best_threshold(y, score):
    cands = np.unique(score); best=(-1,0.5)
    for c in cands:
        f = f1_score(y,(score>=c).astype(int),zero_division=0)
        if f>best[0]: best=(f,c)
    return best[1]

import time, pandas as pd
def make_task(meta, task):
    y = meta.category.isin(THREATS[task]).values.astype(int)
    nature_idx = np.where(meta.category.isin(NATURE).values)[0]
    return y, nature_idx

def split(meta, test_fold):
    val_fold = test_fold % 5 + 1
    f = meta.fold.values
    return np.where((f!=test_fold)&(f!=val_fold))[0], np.where(f==val_fold)[0], np.where(f==test_fold)[0]

def augment_batch(Xb, yb, Xall, bg_idx, rng):
    Xb = Xb.copy()
    for i in range(len(Xb)):
        Xb[i] = np.roll(Xb[i], rng.integers(0, Xb.shape[1]), axis=0)          # time shift (circular)
        if yb[i]==1 and rng.random()<0.7:                                      # positives: mix nature background
            Xb[i] = mix_logmel(Xb[i], Xall[rng.choice(bg_idx)], rng.uniform(-5,20))
        Xb[i] += rng.normal(0, 0.5)                                            # random gain (log domain)
    return Xb

def train_model(kind, enc, X, y, tr, va, bg_idx, seed=0, epochs=40, bs=64, lr=2e-3, log=False):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    mu = X[tr].mean((0,1)); sd = X[tr].std((0,1))+1e-6
    encf, n_in = ENCODERS.get(enc, (None,None))
    model = SNN(n_in) if kind=="snn" else DSCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = torch.tensor([1.0, (y[tr]==0).sum()/max((y[tr]==1).sum(),1)], dtype=torch.float32).sqrt()   # sqrt class weight
    pos, neg = tr[y[tr]==1], tr[y[tr]==0]
    def prep(idx, aug):
        Xb = X[idx]
        if aug: Xb = augment_batch(Xb, y[idx], X, np.intersect1d(bg_idx, tr), rng)
        z = torch.tensor(standardise(Xb, mu, sd))
        return encf(z, gen=gen) if kind=="snn" else z
    best=(-1,None)
    for ep in range(epochs):
        model.train()
        # balanced-ish sampling: every epoch sees all negatives once and positives oversampled x4
        idx = np.concatenate([neg, np.repeat(pos, 4)]); rng.shuffle(idx)
        for b in range(0, len(idx), bs):
            bi = idx[b:b+bs]; xb = prep(bi, True)
            loss = F.cross_entropy(model(xb), torch.tensor(y[bi]), weight=w)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if ep>=epochs//2 and (ep%4==3 or ep==epochs-1):
            s = predict(model, kind, prep, va); ap = average_precision_score(y[va], s)
            if ap>best[0]: best=(ap, {k:v.clone() for k,v in model.state_dict().items()})
            if log: print(ep, round(loss.item(),3), "val AP", round(ap,3))
    model.load_state_dict(best[1])
    return model, prep

def predict(model, kind, prep, idx, bs=200, Xover=None):
    model.eval(); out=[]
    with torch.no_grad():
        for b in range(0, len(idx), bs):
            out.append(F.softmax(model(prep(idx[b:b+bs], False)),1)[:,1])
    return torch.cat(out).numpy()

def wav_mix(sig, noise, snr_db):
    ps = (sig**2).mean()+1e-12; pn = (noise**2).mean()+1e-12
    return sig + noise*np.sqrt(ps/(pn*10**(snr_db/10)))

def dsp_baseline(X, y, tr, va, te):
    from sklearn.preprocessing import StandardScaler
    feat = lambda I: np.concatenate([X[I].mean(1), X[I].std(1)],1)
    sc = StandardScaler().fit(feat(tr)); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(feat(tr)), y[tr])
    s = lambda I: clf.predict_proba(sc.transform(feat(I)))[:,1]
    return s(va), s(te)

E_SRAM = 5.0   # pJ per 32-bit SRAM access (half of Horowitz 2014's 10 pJ per 64-bit 8KB SRAM access)
NEU_T = (128+64+2)*101
def mem_energy(row):
    if row["model"].startswith("SNN"):
        syn = row["mac"] - NEU_T + row["ac"]           # synaptic ops (MAC or AC), one weight read each
        return row["energy_pJ"] + E_SRAM*(syn + 2*NEU_T)  # + membrane read+write per neuron per step
    if row["model"].startswith("CNN"): return row["energy_pJ"] + E_SRAM*row["mac"]
    return np.nan

def load_model(task, name, fold):
    ck = torch.load(f"{CACHE}/models/{task}_{name}_f{fold}.pt", weights_only=False)
    enc = name.split("-")[1] if name.startswith("SNN") else None
    m = SNN(ENCODERS[enc][1]) if enc else DSCNN(); m.load_state_dict(ck["state"]); m.eval()
    return m, enc, ck

def scores(m, enc, ck, Xs, inputs_override=None):
    z = torch.tensor(standardise(Xs, ck["mu"], ck["sd"]))
    inp = (ENCODERS[enc][0](z, gen=torch.Generator().manual_seed(0)) if enc else z) if inputs_override is None else inputs_override
    with torch.no_grad(): return F.softmax(m(inp),1)[:,1].numpy()
