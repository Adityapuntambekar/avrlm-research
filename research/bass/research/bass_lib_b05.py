# B0.5 architecture variants (needs bass_lib.py loaded first)

# ---------- B0.5: architecture variants (encoders give (B,T,ch,40)) ----------
def e2_direct(z, **k): return z.unsqueeze(2)
def e2_delta(z, **k): return enc_delta(z).reshape(z.shape[0], z.shape[1], 2, 40)
def e2_delta_level(z, gen=None, **k):
    d = enc_delta(z).reshape(z.shape[0], z.shape[1], 2, 40)
    lvl = (torch.rand(z.shape, generator=gen) < torch.sigmoid(z - 1.0)).float()
    lvl[:, torch.arange(z.shape[1]) % 4 != 0] = 0                       # slow level channel: every 4th frame
    return torch.cat([d, lvl.unsqueeze(2)], 2)
ENC2 = {"direct":(e2_direct,1,True), "delta":(e2_delta,2,False), "delta_level":(e2_delta_level,3,False)}

class SNNv2(nn.Module):
    def __init__(s, ch, conv=False, rec=False, h1=128, h2=64, beta=0.9, learn_beta=True):
        super().__init__(); sg = surrogate.fast_sigmoid(slope=25); s.conv, s.rec = conv, rec
        if conv:
            s.c0 = nn.Conv1d(ch, 16, 5, stride=2, padding=2); s.lif0 = snn.Leaky(beta=torch.full((16,1),beta), learn_beta=learn_beta, spike_grad=sg); feat = 16*20
        else: feat = ch*40
        s.fc1 = nn.Linear(feat, h1)
        s.lif1 = snn.RLeaky(beta=torch.full((h1,),beta), learn_beta=learn_beta, spike_grad=sg, all_to_all=True, linear_features=h1) if rec \
                 else snn.Leaky(beta=torch.full((h1,),beta), learn_beta=learn_beta, spike_grad=sg)
        s.fc2 = nn.Linear(h1, h2); s.lif2 = snn.Leaky(beta=torch.full((h2,),beta), learn_beta=learn_beta, spike_grad=sg)
        s.fc3 = nn.Linear(h2, 2); s.beta_out = beta; s.h1, s.h2, s.feat = h1, h2, feat
    def forward(s, x, record=False):                                  # x (B,T,ch,40)
        B,T = x.shape[:2]; m3 = torch.zeros(B,2); outs=[]; rec={"in":[],"s0":[],"s1":[],"s2":[]}
        m0 = s.lif0.init_leaky() if s.conv else None
        if s.rec: sp1, m1 = s.lif1.init_rleaky()
        else: m1 = s.lif1.init_leaky()
        m2 = s.lif2.init_leaky()
        for t in range(T):
            xt = x[:,t]
            if s.conv: s0, m0 = s.lif0(s.c0(xt), m0); h = s0.flatten(1)
            else: s0 = None; h = xt.flatten(1)
            if s.rec: sp1, m1 = s.lif1(s.fc1(h), sp1, m1); s1 = sp1
            else: s1, m1 = s.lif1(s.fc1(h), m1)
            s2, m2 = s.lif2(s.fc2(s1), m2); m3 = s.beta_out*m3 + s.fc3(s2); outs.append(m3)
            if record:
                rec["in"].append(xt.flatten(1)); rec["s1"].append(s1); rec["s2"].append(s2)
                if s.conv: rec["s0"].append(s0.flatten(1))
        logits = torch.stack(outs,1).mean(1)
        return (logits, {k:torch.stack(v,1) for k,v in rec.items() if v}) if record else logits

def ops_v2(m, rec, analog):
    T = rec["s1"].shape[1]; nin = (rec["in"]!=0).float().sum((1,2)); ch = rec["in"].shape[2]//40
    if m.conv:
        l0 = (torch.full_like(nin, T*20*16*ch*5) if analog else nin*16*5/2)           # conv fan-out per input spike ~ out_ch*k/stride
        l1 = rec["s0"].sum((1,2))*m.h1
    else:
        l0 = torch.zeros_like(nin); l1 = (torch.full_like(nin, T*m.feat*m.h1) if analog else nin*m.h1)
    lrec = rec["s1"].sum((1,2))*m.h1 if m.rec else torch.zeros_like(nin)
    l2 = rec["s1"].sum((1,2))*m.h2; l3 = rec["s2"].sum((1,2))*2
    n_neu = (320 if m.conv else 0) + m.h1 + m.h2 + 2
    neur = torch.full_like(nin, n_neu*T)
    first_analog = (l0 if m.conv else l1) if analog else torch.zeros_like(nin)
    syn_ac = (l0 + l1 + lrec + l2 + l3) - first_analog
    mac = first_analog + neur
    e_ops = mac*E_MAC + syn_ac*E_AC
    e_mem = e_ops + 5.0*((mac - neur) + syn_ac + 2*neur)
    return {"mac":mac.mean().item(),"ac":syn_ac.mean().item(),"energy_pJ":e_ops.mean().item(),"energy_mem_pJ":e_mem.mean().item(),
            "rate_s1":rec["s1"].mean().item(),"in_density":(rec["in"]!=0).float().mean().item()}

def train_v2(cfg, X, y, tr, va, bg_idx, seed=0, epochs=60, bs=64, lr=2e-3):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    mu = X[tr].mean((0,1)); sd = X[tr].std((0,1))+1e-6
    encf, ch, analog = ENC2[cfg["enc"]]
    model = SNNv2(ch, conv=cfg["conv"], rec=cfg["rec"])
    opt = torch.optim.Adam(model.parameters(), lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = torch.tensor([1.0, (y[tr]==0).sum()/max((y[tr]==1).sum(),1)], dtype=torch.float32).sqrt()
    pos, neg = tr[y[tr]==1], tr[y[tr]==0]
    def prep(idx, aug, Xsrc=None):
        Xb = (X if Xsrc is None else Xsrc)[idx]
        if aug: Xb = augment_batch(Xb, y[idx], X, np.intersect1d(bg_idx, tr), rng)
        return encf(torch.tensor(standardise(Xb, mu, sd)), gen=gen if aug else torch.Generator().manual_seed(0))
    best=(-1,None)
    for ep in range(epochs):
        model.train(); idx = np.concatenate([neg, np.repeat(pos, 4)]); rng.shuffle(idx)
        for b in range(0, len(idx), bs):
            bi = idx[b:b+bs]; loss = F.cross_entropy(model(prep(bi, True)), torch.tensor(y[bi]), weight=w)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if ep>=epochs//2 and (ep%4==3 or ep==epochs-1):
            s = predict(model, "snn", prep, va); ap = average_precision_score(y[va], s)
            if ap>best[0]: best=(ap, {k:v.clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[1]); return model, prep, best[0], (mu, sd)

VARIANTS = {
  "A_fc_direct":        dict(enc="direct",      conv=False, rec=False),
  "B_fc_delta_level":   dict(enc="delta_level", conv=False, rec=False),
  "C_rec_direct":       dict(enc="direct",      conv=False, rec=True),
  "D_conv_direct":      dict(enc="direct",      conv=True,  rec=False),
  "E_conv_delta_level": dict(enc="delta_level", conv=True,  rec=False),
  "F_conv_rec_delta_level": dict(enc="delta_level", conv=True, rec=True),
}
