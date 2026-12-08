# Every cell the paper chat ran, in order (exported from the run notebook). Frozen reference for B0.
# Paths: ESC-50 was cloned to /home/claude/data/ESC-50 and cache files written to $CS_WORKDIR/.cache - adapt in B0.

import importlib, os, sys
for m in ["numpy","scipy","pandas","matplotlib","torch","snntorch","soundfile","sklearn"]:
    try:
        importlib.import_module(m); print(m,"ok")
    except Exception as e: print(m,"MISSING")
print(os.getcwd(), os.environ.get("CS_WORKDIR"), os.cpu_count())
print(os.path.exists("/home/claude/data/ESC-50/meta/esc50.csv"))

# %% ---------------------------------------------
import numpy as np, pandas as pd, soundfile as sf, os, time
from scipy.signal import resample_poly
ROOT="/home/claude/data/ESC-50"
CACHE=os.path.join(os.environ["CS_WORKDIR"],".cache"); os.makedirs(CACHE,exist_ok=True)
meta=pd.read_csv(f"{ROOT}/meta/esc50.csv")
SR=16000; NFFT=1024; HOP=800; NMEL=40
def mel_fb(sr=SR,n_fft=NFFT,n_mels=NMEL,fmin=50,fmax=8000):
    hz2mel=lambda f:2595*np.log10(1+f/700); mel2hz=lambda m:700*(10**(m/2595)-1)
    pts=mel2hz(np.linspace(hz2mel(fmin),hz2mel(fmax),n_mels+2))
    bins=np.floor((n_fft+1)*pts/sr).astype(int)
    fb=np.zeros((n_mels,n_fft//2+1))
    for i in range(1,n_mels+1):
        l,c,r=bins[i-1],bins[i],bins[i+1]
        for k in range(l,c): fb[i-1,k]=(k-l)/max(c-l,1)
        for k in range(c,r): fb[i-1,k]=(r-k)/max(r-c,1)
    return fb
FB=mel_fb(); WIN=np.hanning(NFFT)
def logmel(x):
    x=np.pad(x,(NFFT//2,NFFT//2))
    n=1+(len(x)-NFFT)//HOP
    idx=np.arange(NFFT)[None,:]+HOP*np.arange(n)[:,None]
    spec=np.abs(np.fft.rfft(x[idx]*WIN,axis=1))**2
    return np.log(spec@FB.T+1e-6).astype(np.float32)   # (frames, mels)
t=time.time(); wav=np.zeros((len(meta),80000),np.float32)
for i,f in enumerate(meta.filename):
    x,sr=sf.read(f"{ROOT}/audio/{f}",dtype="float32")
    if x.ndim>1: x=x.mean(1)
    y=resample_poly(x,160,441)[:80000]; wav[i,:len(y)]=y
X=np.stack([logmel(w) for w in wav])
print("X",X.shape,"time %.1fs"%(time.time()-t))
np.save(f"{CACHE}/wav16k.npy",wav.astype(np.float16)); np.save(f"{CACHE}/logmel.npy",X)
print(meta.category.value_counts().loc[["chainsaw","hand_saw","engine","footsteps"]])

# %% ---------------------------------------------
LIB = r'''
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
'''
exec(LIB)
import os
os.makedirs("/home/claude/pack/bass/research", exist_ok=True)
open("/home/claude/pack/bass/research/bass_lib.py","w").write(LIB)
m = SNN(40); c = DSCNN()
print("SNN params", sum(p.numel() for p in m.parameters()), "| CNN params", sum(p.numel() for p in c.parameters()), "| CNN MACs/clip", cnn_macs(c))

# %% ---------------------------------------------
TRAIN = r'''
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
'''
exec(TRAIN); open("/home/claude/pack/bass/research/bass_lib.py","a").write(TRAIN)
X = np.load(f"{CACHE}/logmel.npy")
y, bg = make_task(meta, "T1_chainsaw"); tr,va,te = split(meta, 1)
t=time.time(); m_, prep_ = train_model("snn","delta",X,y,tr,va,bg,epochs=4,log=True); print("snn 4 ep %.1fs"%(time.time()-t))
t=time.time(); c_, cprep_ = train_model("cnn",None,X,y,tr,va,bg,epochs=4,log=True); print("cnn 4 ep %.1fs"%(time.time()-t))

# %% ---------------------------------------------
RUN = r'''
def wav_mix(sig, noise, snr_db):
    ps = (sig**2).mean()+1e-12; pn = (noise**2).mean()+1e-12
    return sig + noise*np.sqrt(ps/(pn*10**(snr_db/10)))

def dsp_baseline(X, y, tr, va, te):
    feat = lambda I: np.concatenate([X[I].mean(1), X[I].std(1)],1)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(feat(tr)); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(feat(tr)), y[tr])
    s = lambda I: clf.predict_proba(sc.transform(feat(I)))[:,1]
    return s(va), s(te), 80*2+80   # params; ops ~ (mean,std over 101x40) + 80 MAC
'''
exec(RUN); open("/home/claude/pack/bass/research/bass_lib.py","a").write(RUN)
SNRS=[20,10,5,0,-5]; rows=[]; noise_rows=[]; os.makedirs(f"{CACHE}/models",exist_ok=True)
CNN_MACS = cnn_macs(DSCNN())
t0=time.time()
for task in THREATS:
    y, bg = make_task(meta, task)
    for fold in range(1,6):
        tr,va,te = split(meta, fold)
        rng = np.random.default_rng(100+fold)
        te_pos = te[y[te]==1]; te_bg = np.intersect1d(bg, te)
        noisy = {snr: np.stack([logmel(wav_mix(wav[i], wav[rng.choice(te_bg)], snr)) for i in te_pos]) for snr in SNRS}
        # DSP baseline
        sv, st, _ = dsp_baseline(X,y,tr,va,te); thr = best_threshold(y[va], sv)
        rows.append(dict(task=task,fold=fold,model="DSP-LogReg",**metrics(y[te],st,thr),energy_pJ=np.nan,mac=np.nan,ac=np.nan))
        for kind, enc in [("cnn",None),("snn","direct"),("snn","rate"),("snn","delta")]:
            name = "CNN (DS-CNN)" if kind=="cnn" else f"SNN-{enc}"
            model, prep = train_model(kind, enc, X, y, tr, va, bg, seed=fold)
            sv = predict(model, kind, prep, va); st = predict(model, kind, prep, te); thr = best_threshold(y[va], sv)
            r = dict(task=task, fold=fold, model=name, **metrics(y[te], st, thr))
            if kind=="snn":
                model.eval()
                with torch.no_grad(): _, rec = model(prep(te, False), record=True)
                ops = snn_ops(model, rec, analog_input=(enc=="direct"))
                r.update(energy_pJ=ops["energy_pJ"].mean().item(), mac=ops["mac"].mean().item(), ac=ops["ac"].mean().item(),
                         rate_s1=ops["rate_s1"].mean().item(), rate_s2=ops["rate_s2"].mean().item(), in_density=ops["in_density"].mean().item())
            else:
                r.update(energy_pJ=CNN_MACS*E_MAC, mac=CNN_MACS, ac=0)
            rows.append(r)
            # noise robustness: recall on test positives mixed with unseen test-fold nature sounds
            mu = X[tr].mean((0,1)); sd = X[tr].std((0,1))+1e-6
            encf = ENCODERS[enc][0] if kind=="snn" else None
            for snr, Xn in noisy.items():
                z = torch.tensor(standardise(Xn, mu, sd)); inp = encf(z, gen=torch.Generator().manual_seed(0)) if kind=="snn" else z
                with torch.no_grad(): s = F.softmax(model(inp),1)[:,1].numpy()
                noise_rows.append(dict(task=task,fold=fold,model=name,snr_db=snr,recall=(s>=thr).mean()))
            torch.save({"state":model.state_dict(),"thr":thr,"mu":mu,"sd":sd}, f"{CACHE}/models/{task}_{name}_f{fold}.pt")
        pd.DataFrame(rows).to_csv("bass_cv_per_fold.csv", index=False); pd.DataFrame(noise_rows).to_csv("bass_noise_per_fold.csv", index=False)
        print(task, "fold", fold, "done %.0fs"%(time.time()-t0), flush=True)
'''
open("/home/claude/pack/bass/research/run_cv.py","w").write(RUN.replace("open(","open(") if False else "")
exec(compile(RUN,"run_cv","exec"))

# %% ---------------------------------------------
RUN = r'''
def wav_mix(sig, noise, snr_db):
    ps = (sig**2).mean()+1e-12; pn = (noise**2).mean()+1e-12
    return sig + noise*np.sqrt(ps/(pn*10**(snr_db/10)))

def dsp_baseline(X, y, tr, va, te):
    from sklearn.preprocessing import StandardScaler
    feat = lambda I: np.concatenate([X[I].mean(1), X[I].std(1)],1)
    sc = StandardScaler().fit(feat(tr)); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(feat(tr)), y[tr])
    s = lambda I: clf.predict_proba(sc.transform(feat(I)))[:,1]
    return s(va), s(te)
'''
exec(RUN); open("/home/claude/pack/bass/research/bass_lib.py","a").write(RUN)
SNRS=[20,10,5,0,-5]; rows=[]; noise_rows=[]; os.makedirs(f"{CACHE}/models",exist_ok=True)
CNN_MACS = cnn_macs(DSCNN())
t0=time.time()
for task in THREATS:
    y, bg = make_task(meta, task)
    for fold in range(1,6):
        tr,va,te = split(meta, fold)
        rng = np.random.default_rng(100+fold)
        te_pos = te[y[te]==1]; te_bg = np.intersect1d(bg, te)
        noisy = {snr: np.stack([logmel(wav_mix(wav[i], wav[rng.choice(te_bg)], snr)) for i in te_pos]) for snr in SNRS}
        sv, st = dsp_baseline(X,y,tr,va,te); thr = best_threshold(y[va], sv)
        rows.append(dict(task=task,fold=fold,model="DSP-LogReg",**metrics(y[te],st,thr)))
        for kind, enc in [("cnn",None),("snn","direct"),("snn","rate"),("snn","delta")]:
            name = "CNN (DS-CNN)" if kind=="cnn" else f"SNN-{enc}"
            model, prep = train_model(kind, enc, X, y, tr, va, bg, seed=fold)
            sv = predict(model, kind, prep, va); st = predict(model, kind, prep, te); thr = best_threshold(y[va], sv)
            r = dict(task=task, fold=fold, model=name, **metrics(y[te], st, thr))
            if kind=="snn":
                model.eval()
                with torch.no_grad(): _, rec = model(prep(te, False), record=True)
                ops = snn_ops(model, rec, analog_input=(enc=="direct"))
                r.update(energy_pJ=ops["energy_pJ"].mean().item(), mac=ops["mac"].mean().item(), ac=ops["ac"].mean().item(),
                         rate_s1=ops["rate_s1"].mean().item(), rate_s2=ops["rate_s2"].mean().item(), in_density=ops["in_density"].mean().item())
            else:
                r.update(energy_pJ=CNN_MACS*E_MAC, mac=CNN_MACS, ac=0)
            rows.append(r)
            mu = X[tr].mean((0,1)); sd = X[tr].std((0,1))+1e-6
            encf = ENCODERS[enc][0] if kind=="snn" else None
            for snr, Xn in noisy.items():
                z = torch.tensor(standardise(Xn, mu, sd)); inp = encf(z, gen=torch.Generator().manual_seed(0)) if kind=="snn" else z
                model.eval()
                with torch.no_grad(): s = F.softmax(model(inp),1)[:,1].numpy()
                noise_rows.append(dict(task=task,fold=fold,model=name,snr_db=snr,recall=(s>=thr).mean()))
            torch.save({"state":model.state_dict(),"thr":thr,"mu":mu,"sd":sd}, f"{CACHE}/models/{task}_{name}_f{fold}.pt")
        pd.DataFrame(rows).to_csv("bass_cv_per_fold.csv", index=False); pd.DataFrame(noise_rows).to_csv("bass_noise_per_fold.csv", index=False)
        print(task, "fold", fold, "done %.0fs"%(time.time()-t0), flush=True)

# %% ---------------------------------------------
POST = r'''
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
'''
exec(POST); open("/home/claude/pack/bass/research/bass_lib.py","a").write(POST)
cv = pd.read_csv("bass_cv_per_fold.csv"); cv["energy_mem_pJ"] = cv.apply(mem_energy, axis=1)
cv.to_csv("bass_cv_per_fold.csv", index=False)
order = ["DSP-LogReg","CNN (DS-CNN)","SNN-direct","SNN-rate","SNN-delta"]
agg = cv.groupby(["task","model"]).agg(auroc=("auroc","mean"),auroc_sd=("auroc","std"),ap=("ap","mean"),ap_sd=("ap","std"),
        f1=("f1","mean"),f1_sd=("f1","std"),recall=("recall","mean"),fa_h=("fa_per_hour","mean"),
        energy_uJ=("energy_pJ",lambda s:s.mean()/1e6),energy_mem_uJ=("energy_mem_pJ",lambda s:s.mean()/1e6),
        mac=("mac","mean"),ac=("ac","mean"),rate_s1=("rate_s1","mean"),rate_s2=("rate_s2","mean"),in_density=("in_density","mean")).reset_index()
agg["model"]=pd.Categorical(agg.model,order); agg=agg.sort_values(["task","model"])
agg.to_csv("bass_summary.csv", index=False)
nz = pd.read_csv("bass_noise_per_fold.csv").groupby(["task","model","snr_db"]).recall.agg(["mean","std"]).reset_index()
nz.to_csv("bass_noise_summary.csv", index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(agg.round(3).to_string(index=False)); print(nz.pivot_table(index=["task","model"],columns="snr_db",values="mean").round(2))

# %% ---------------------------------------------
casc_rows=[]; wd_rows=[]
FAULTS=["healthy","dead_mic","attenuated_40dB","clipping","encoder_storm","encoder_frozen","dead_neurons_50pct","saturated_neurons_50pct"]
for task in THREATS:
    y, bg = make_task(meta, task)
    for fold in range(1,6):
        tr,va,te = split(meta, fold)
        s_m, s_enc, s_ck = load_model(task,"SNN-delta",fold); c_m,_,c_ck = load_model(task,"CNN (DS-CNN)",fold)
        sv, st = scores(s_m,s_enc,s_ck,X[va]), scores(s_m,s_enc,s_ck,X[te])
        cvv, ct = scores(c_m,None,c_ck,X[va]), scores(c_m,None,c_ck,X[te])
        # trigger threshold: highest SNN threshold keeping validation recall >= 0.95
        pos_v = np.sort(sv[y[va]==1]); t_trig = pos_v[int(np.floor(0.05*len(pos_v)))]
        trig = st>=t_trig; casc = trig & (ct>=c_ck["thr"])
        m = metrics(y[te], np.where(trig, ct, 0.0), c_ck["thr"])
        e_snn = cv[(cv.task==task)&(cv.fold==fold)&(cv.model=="SNN-delta")]
        e_cnn = cv[(cv.task==task)&(cv.fold==fold)&(cv.model=="CNN (DS-CNN)")]
        for col in ["energy_pJ","energy_mem_pJ"]:
            m[col] = e_snn[col].item() + trig.mean()*e_cnn[col].item()
        m.update(task=task, fold=fold, trigger_rate=trig.mean(), trigger_rate_neg=trig[y[te]==0].mean(), trig_recall=trig[y[te]==1].mean())
        casc_rows.append(m)
        # ---------- watchdog thresholds from TRAINING folds ----------
        rms_tr = np.sqrt((wav[tr].astype(np.float32)**2).mean(1)); rms_lo = np.percentile(rms_tr, 0.5)
        z_tr = torch.tensor(standardise(X[tr], s_ck["mu"], s_ck["sd"])); inp_tr = enc_delta(z_tr)
        with torch.no_grad(): _, rec_tr = s_m(inp_tr, record=True)
        dens_tr = inp_tr.mean((1,2)).numpy(); r1_tr = rec_tr["s1"].mean((1,2)).numpy()
        d_lo,d_hi = np.percentile(dens_tr,[0.5,99.5]); r_lo,r_hi = np.percentile(r1_tr,[0.5,99.5])
        for fault in FAULTS:
            W = wav[te].astype(np.float32).copy(); model = s_m; override=None
            if fault=="dead_mic": W = np.random.default_rng(fold).normal(0,1e-5,W.shape).astype(np.float32)
            if fault=="attenuated_40dB": W = W*0.01
            if fault=="clipping": W = np.clip(W*30,-1,1)
            Xf = np.stack([logmel(w) for w in W]); z = torch.tensor(standardise(Xf, s_ck["mu"], s_ck["sd"])); inp = enc_delta(z)
            if fault=="encoder_storm": inp = (torch.rand(inp.shape, generator=torch.Generator().manual_seed(fold))<0.5).float()
            if fault=="encoder_frozen": inp = torch.zeros_like(inp)
            if fault in ("dead_neurons_50pct","saturated_neurons_50pct"):
                import copy; model = copy.deepcopy(s_m); idx = torch.arange(0,128,2)
                with torch.no_grad():
                    if fault=="dead_neurons_50pct": model.fc1.weight[idx]=0; model.fc1.bias[idx]=-5
                    else: model.fc1.bias[idx]+=5
            with torch.no_grad(): _, rec = model(inp, record=True)
            rms = np.sqrt((W**2).mean(1)); clipf = (np.abs(W)>=0.999).mean(1)
            dens = inp.mean((1,2)).numpy(); r1 = rec["s1"].mean((1,2)).numpy()
            chk = {"frontend_level": rms<rms_lo, "frontend_clip": clipf>0.01,
                   "encoder_density": (dens<d_lo)|(dens>d_hi), "network_activity": (r1<r_lo)|(r1>r_hi)}
            anyf = np.any(np.stack(list(chk.values())),0)
            wd_rows.append(dict(task=task, fold=fold, fault=fault, flagged=anyf.mean(), **{k:v.mean() for k,v in chk.items()}))
    print(task,"done",flush=True)
casc=pd.DataFrame(casc_rows); casc.to_csv("bass_cascade_per_fold.csv",index=False)
wd=pd.DataFrame(wd_rows); wd.to_csv("bass_watchdog_per_fold.csv",index=False)
print(casc.groupby("task")[["auroc","ap","f1","recall","fa_per_hour","trigger_rate","trigger_rate_neg","trig_recall","energy_pJ","energy_mem_pJ"]].agg(["mean","std"]).round(3).T)
print(wd.groupby(["task","fault"])[["flagged","frontend_level","frontend_clip","encoder_density","network_activity"]].mean().round(3))

# %% ---------------------------------------------
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib.pyplot as plt, matplotlib.ticker as mt
apply_figure_style(sizes=(9,8,7))
cv = pd.read_csv("bass_cv_per_fold.csv"); casc = pd.read_csv("bass_cascade_per_fold.csv")
casc["model"]="Cascade"
d = pd.concat([cv[cv.model!="DSP-LogReg"][["task","fold","model","ap","energy_pJ","energy_mem_pJ"]], casc[["task","fold","model","ap","energy_pJ","energy_mem_pJ"]]])
s = d.groupby(["task","model"]).agg(ap=("ap","mean"),ap_sd=("ap","std"),e=("energy_pJ","mean"),em=("energy_mem_pJ","mean")).reset_index()
s["e"]/=1e6; s["em"]/=1e6
names = {"CNN (DS-CNN)":"CNN","SNN-direct":"SNN direct","SNN-rate":"SNN rate","SNN-delta":"SNN delta","Cascade":"Cascade\n(SNN delta → CNN)"}
cols = {"CNN (DS-CNN)":"#7f7f7f","SNN-direct":"#9ecae1","SNN-rate":"#6baed6","SNN-delta":"#2171b5","Cascade":"#d95f02"}
# Methods: bass_tradeoff.png
# 1. ESC-50 clips, 5-fold cross-validation; T1 = chainsaw vs 49 other classes, T2 = chainsaw, hand saw, engine, footsteps vs 46 others.
# 2. Each model trained identically per fold; average precision (AP) on the held-out test fold, mean and SD over 5 folds.
# 3. Energy per 5 s decision from per-layer operation counts with 45 nm constants (MAC 4.6 pJ, AC 0.9 pJ); filled = operations only, open = plus one 5 pJ SRAM read per operation and membrane read/write.
# 4. Cascade: SNN-delta screens every clip at a threshold keeping >=95% validation recall; the CNN scores only triggered clips; its energy uses the measured test trigger rate.
fig, axes = plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,(task,title) in zip(axes,[("T1_chainsaw","T1 chainsaw: cascade keeps CNN accuracy at ~1/3 the energy"),("T2_intrusion","T2 intrusion: savings shrink when most clips trigger")]):
    t = s[s.task==task]
    for _,r in t.iterrows():
        c=cols[r.model]
        ax.plot([r.e,r.em],[r.ap,r.ap],color=c,lw=0.8,alpha=0.6,zorder=1)
        ax.errorbar(r.e,r.ap,yerr=r.ap_sd,fmt="o",color=c,ms=6,capsize=2,lw=0.9,zorder=3)
        ax.plot(r.em,r.ap,"o",mfc="white",mec=c,ms=5,zorder=2)
        ax.annotate(names[r.model],(r.e,r.ap),xytext=(-6,6) if r.model!="Cascade" else (-6,-16),textcoords="offset points",ha="right",fontsize=7,color="#333333" if r.model!="Cascade" else c)
    ax.set_xscale("log"); ax.set_xlim(0.1,60); ax.set_ylim(0,0.85)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f"{v:g}"))
    ax.set_xlabel("Energy per 5 s decision (µJ, log)"); ax.set_title(title, fontsize=8)
axes[0].set_ylabel("Average precision (test folds)")
goodness_arrow(axes[0],"higher = better")
panel_letter(axes[0],"a"); panel_letter(axes[1],"b")
axes[1].text(0.98,0.04,"filled: operations only\nopen: + memory accesses\nbars: SD over 5 folds",transform=axes[1].transAxes,ha="right",va="bottom",fontsize=7,color="#555555")
fig.tight_layout()
fig.savefig("bass_tradeoff.png")
import os, pathlib
from PIL import Image
scratch = pathlib.Path(os.environ.get("CS_WORKDIR", ".")).absolute() / ".cache"; scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("bass_tradeoff.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("bass_tradeoff.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open("bass_tradeoff.png"); w = round(final_w * 100); im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
plt.close(fig)
print(s.round(3).to_string(index=False))

# %% ---------------------------------------------
apply_figure_style(sizes=(9,8,7))
offs = {"CNN (DS-CNN)":((0,9),"center","bottom"),"SNN-direct":((-7,5),"right","bottom"),"SNN-rate":((7,-10),"left","top"),
        "SNN-delta":((-7,5),"right","bottom"),"Cascade":((-9,0),"right","center")}
# Methods: bass_tradeoff.png
# 1. ESC-50 clips, 5-fold cross-validation; T1 = chainsaw vs 49 other classes, T2 = chainsaw, hand saw, engine, footsteps vs 46 others.
# 2. Each model trained identically per fold; average precision (AP) on the held-out test fold, mean and SD over 5 folds.
# 3. Energy per 5 s decision from per-layer operation counts with 45 nm constants (MAC 4.6 pJ, AC 0.9 pJ); filled = operations only, open = plus one 5 pJ SRAM read per operation and membrane read/write.
# 4. Cascade: SNN-delta screens every clip at a threshold keeping >=95% validation recall; the CNN scores only triggered clips; its energy uses the measured test trigger rate.
fig, axes = plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,(task,title) in zip(axes,[("T1_chainsaw","T1: chainsaw vs 49 other sounds"),("T2_intrusion","T2: human intrusion vs 46 other sounds")]):
    t = s[s.task==task]
    for _,r in t.iterrows():
        c=cols[r.model]
        ax.plot([r.e,r.em],[r.ap,r.ap],color=c,lw=0.8,alpha=0.6,zorder=1)
        ax.errorbar(r.e,r.ap,yerr=r.ap_sd,fmt="o",color=c,ms=6,capsize=2,lw=0.9,zorder=3)
        ax.plot(r.em,r.ap,"o",mfc="white",mec=c,ms=5,zorder=2)
        (dx,dy),ha,va = offs[r.model]
        ax.annotate(names[r.model].replace("\n"," ") if r.model!="Cascade" else "Cascade\nSNN delta → CNN",(r.e,r.ap),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=7,color="#333333" if r.model!="Cascade" else c)
    ax.set_xscale("log"); ax.set_xlim(0.03,60); ax.set_ylim(0,0.85)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f"{v:g}"))
    ax.set_xlabel("Energy per 5 s decision (µJ, log)"); ax.set_title(title)
axes[0].set_ylabel("Average precision (test folds)")
goodness_arrow(axes[0],"higher = better")
panel_letter(axes[0],"a"); panel_letter(axes[1],"b")
axes[1].text(0.98,0.97,"filled: operations only\nopen: + memory accesses\nbars: SD over 5 folds",transform=axes[1].transAxes,ha="right",va="top",fontsize=7,color="#555555")
fig.tight_layout(w_pad=1.5)
fig.savefig("bass_tradeoff.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_w = round(Image.open("bass_tradeoff.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open("bass_tradeoff.png"); w = round(final_w * 100); im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open("bass_tradeoff.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% ---------------------------------------------
apply_figure_style(sizes=(9,8,7))
offs["CNN (DS-CNN)"]=((7,7),"left","bottom"); offs["Cascade"]=((-8,8),"right","bottom")
# Methods: bass_tradeoff.png
# 1. ESC-50 clips, 5-fold cross-validation; T1 = chainsaw vs 49 other classes, T2 = chainsaw, hand saw, engine, footsteps vs 46 others.
# 2. Each model trained identically per fold; average precision (AP) on the held-out test fold, mean and SD over 5 folds.
# 3. Energy per 5 s decision from per-layer operation counts with 45 nm constants (MAC 4.6 pJ, AC 0.9 pJ); filled = operations only, open = plus one 5 pJ SRAM read per operation and membrane read/write.
# 4. Cascade: SNN-delta screens every clip at a threshold keeping >=95% validation recall; the CNN scores only triggered clips; its energy uses the measured test trigger rate.
fig, axes = plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,(task,title) in zip(axes,[("T1_chainsaw","T1: chainsaw vs 49 other sounds"),("T2_intrusion","T2: human intrusion vs 46 other sounds")]):
    t = s[s.task==task]
    for _,r in t.iterrows():
        c=cols[r.model]
        ax.plot([r.e,r.em],[r.ap,r.ap],color=c,lw=0.8,alpha=0.6,zorder=1)
        ax.errorbar(r.e,r.ap,yerr=r.ap_sd,fmt="o",color=c,ms=6,capsize=2,lw=0.9,zorder=3)
        ax.plot(r.em,r.ap,"o",mfc="white",mec=c,ms=5,zorder=2)
        (dx,dy),ha,va = offs[r.model]
        ax.annotate(names[r.model].replace("\n"," ") if r.model!="Cascade" else "Cascade\nSNN delta → CNN",(r.e,r.ap),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=7,color="#333333" if r.model!="Cascade" else c)
    ax.set_xscale("log"); ax.set_xlim(0.03,60); ax.set_ylim(0,0.85)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f"{v:g}"))
    ax.set_xlabel("Energy per 5 s decision (µJ, log)"); ax.set_title(title)
axes[0].set_ylabel("Average precision (test folds)")
goodness_arrow(axes[0],"higher = better")
panel_letter(axes[0],"a"); panel_letter(axes[1],"b")
axes[1].text(0.98,0.03,"filled: operations only\nopen: + memory accesses\nbars: SD over 5 folds",transform=axes[1].transAxes,ha="right",va="bottom",fontsize=7,color="#555555")
fig.tight_layout(w_pad=1.5)
fig.savefig("bass_tradeoff.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_w = round(Image.open("bass_tradeoff.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open("bass_tradeoff.png"); w = round(final_w * 100); im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
plt.close(fig)