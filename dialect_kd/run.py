"""Adapter phương ngữ cho ViSoBERT: TADA (viết lại) vs L2 vs L2 + KL. Xem plan.

  python run.py --audit   chỉ tải data và kiểm bảng 2.4 (không cần GPU)
  python run.py --smoke   chạy trọn pipeline trên data thật, model thật, cắt nhỏ, CPU được
  python run.py           chạy đầy đủ, bắt buộc có GPU
"""
import argparse
import copy
import difflib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")

OUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parent / "outputs"

VIDIA = "https://huggingface.co/datasets/Biu3010/ViDia2Std/resolve/main/"
VSMEC = "https://huggingface.co/datasets/clapAI/UIT-VSMEC/resolve/main/"
FILES = {
    "vidia_train.csv": VIDIA + "train.csv",
    "vidia_dev.csv": VIDIA + "dev.csv",
    "vidia_test.csv": VIDIA + "test.csv",
    "vsmec_train.csv": VSMEC + "train.csv",
    "vsmec_val.csv": VSMEC + "val.csv",
    "vsmec_test.csv": VSMEC + "test.csv",
}
EMO = ["Other", "Disgust", "Enjoyment", "Anger", "Surprise", "Sadness", "Fear"]  # id 0..6
SEN = ["negative", "neutral", "positive"]  # id 0..2, dùng thống nhất toàn code
TRUNK, CLF5CD = "uitnlp/visobert", "5CD-AI/Vietnamese-Sentiment-visobert"
TRANSFORMERS = "4.57.1"
METHODS = ("TADA", "L2", "OURS")


@dataclass
class Cfg:
    mode: str = "full"
    ep_task: int = 10
    ep_tune: int = 3
    ep_final: int = 10
    bs: int = 32
    maxlen: int = 64
    seeds: tuple = (0, 1, 2)
    task_lr: float = 5e-4
    grid: dict = field(default_factory=lambda: {
        "TADA": [(lr, w) for lr in (5e-4, 2e-3) for w in (0.1, 1.0)],
        "L2": [(lr, 0.0) for lr in (2e-4, 5e-4, 1e-3, 2e-3)],
        "OURS": [(lr, w) for lr in (5e-4, 2e-3) for w in (0.3, 1.0)]})
    time_steps: int = 40
    max_minutes: float = 180.0
    boot: int = 4000


def smoke_cfg():
    c = Cfg(mode="smoke", ep_task=1, ep_tune=1, ep_final=1, bs=8, seeds=(0,), time_steps=3)
    c.grid = {m: g[:1] for m, g in c.grid.items()}
    return c


T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- data (mục 2)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(out):
    """Tải thẳng từ URL (thử 3 lần, có thời gian chờ), ghi bản sao và sha256 vào out/data."""
    import requests
    ddir = out / "data"
    ddir.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, url in FILES.items():
        path = ddir / name
        if not path.is_file():
            def get(url=url):
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                return r
            r = retry(get, f"tải {name}")
            tmp = path.with_name(name + ".part")      # ghi xong mới đổi tên, tránh file dở
            tmp.write_bytes(r.content)
            tmp.replace(path)
        shas[name] = sha256(path)
    (ddir / "sha256.txt").write_text("".join(f"{h}  {n}\n" for n, h in shas.items()), encoding="utf-8")
    return ddir, shas


def norm(s):
    return " ".join(re.findall(r"\w+", str(s).lower()))


def emo_ids(labels):
    """Nhãn VSMEC dạng CHỮ -> id. Nhãn lạ thì báo lỗi, không âm thầm bỏ dòng."""
    ids = [EMO.index(v) if (v := str(x).strip()) in EMO else -1 for x in labels]
    bad = sorted({str(x) for x, i in zip(labels, ids) if i < 0})
    if bad:
        raise ValueError(f"nhãn VSMEC lạ: {bad[:10]}")
    return np.array(ids, dtype=np.int64)


def clean_pairs(train, dev, test):
    """Mục 2.3, đúng thứ tự. Trả về train, dev, test, số câu test bị bỏ vì trùng train."""
    train = train.dropna(subset=["dialect", "standard"])
    dev = dev.dropna(subset=["dialect", "standard"])
    test = test.dropna(subset=["dialect", "standard", "sentiment"])
    n0 = len(test)
    test = test[~test["dialect"].map(norm).isin(set(train["dialect"].map(norm)))]
    ktest = set(test["dialect"].map(norm))
    train = train[~train["dialect"].map(norm).isin(ktest)]
    dev = dev[~dev["dialect"].map(norm).isin(ktest | set(train["dialect"].map(norm)))]
    train, dev, test = (d.reset_index(drop=True) for d in (train, dev, test))
    test["sentiment"] = test["sentiment"].str.lower().str.strip()
    bad = set(test["sentiment"]) - set(SEN)
    if bad:
        raise ValueError(f"nhãn sentiment lạ: {bad}")
    return train, dev, test, n0 - len(test)


def tok(s):
    return re.findall(r"\w+|[^\w\s]", str(s).lower())


def opcodes(a, b):
    """[(được ghép 1-1?, op, i1, i2, j1, j2)]"""
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [(op == "equal" or (op == "replace" and i2 - i1 == j2 - j1), op, i1, i2, j1, j2)
            for op, i1, i2, j1, j2 in ops]


def align(a, b):
    """Các cặp (từ dialect, từ chuẩn), số từ dialect không ghép được, có chỗ không 1-1 (tính từ chữ/số)?"""
    pairs, missed, non11 = [], 0, False
    for ok, _, i1, i2, j1, j2 in opcodes(a, b):
        if ok:
            pairs += list(zip(a[i1:i2], b[j1:j2]))
        else:
            missed += i2 - i1
            non11 |= any(w.isalnum() for w in a[i1:i2] + b[j1:j2])
    return pairs, missed, non11


def build_lexicon(train):
    """Chỉ học từ train. Trả về từ điển, tập từ nhiều nghĩa, tỉ lệ từ bị đổi ghép được 1-1."""
    counts, changed, missed_total = defaultdict(Counter), 0, 0
    for d, s in zip(train["dialect"], train["standard"]):
        pairs, missed, _ = align(tok(d), tok(s))
        missed_total += missed
        for x, y in pairs:
            counts[x][y] += 1
            changed += x != y
    lexicon, homo = {}, set()
    for x, c in counts.items():
        y, n = c.most_common(1)[0]
        if x != y and n >= 3 and x.isalpha():
            lexicon[x] = y
        keep = c[x]
        chg = sum(c.values()) - keep
        if x.isalpha() and keep >= 5 and chg >= 5 and min(keep, chg) / (keep + chg) >= 0.1:
            homo.add(x)
    return lexicon, homo, changed / max(changed + missed_total, 1)


def apply_lexicon(text, lexicon):
    return re.sub(r"\w+", lambda m: lexicon.get(m.group().lower(), m.group()), str(text))


def sentence_groups(test, lexicon, homo):
    rows = []
    for d, s in zip(test["dialect"], test["standard"]):
        a, b = tok(d), tok(s)
        pairs, _, non11 = align(a, b)
        oov = any(x != y and x.isalpha() and x not in lexicon for x, y in pairs)
        rows.append((a != b, any(w in homo for w in a), non11, oov))
    ch, ho, no, oo = np.array(rows, dtype=bool).reshape(-1, 4).T
    return {
        "tất cả": np.ones(len(test), bool),
        "câu dễ": ch & ~ho & ~no & ~oo,
        "CÂU KHÓ": ch & (ho | no | oo),
        "nhiều nghĩa": ch & ho,
        "không 1-1": ch & no,
        "ngoài từ điển": ch & oo,
    }


def load_data(out):
    ddir, shas = download(out)
    raw = {n: pd.read_csv(ddir / n, encoding="utf-8") for n in FILES}
    train, dev, test, dropped = clean_pairs(*(raw[f"vidia_{s}.csv"] for s in ("train", "dev", "test")))
    vs = {}
    for s in ("train", "val", "test"):
        d = raw[f"vsmec_{s}.csv"].dropna(subset=["text", "label"]).reset_index(drop=True)
        vs[s] = (d["text"].astype(str).tolist(), emo_ids(d["label"]))
    lexicon, homo, r11 = build_lexicon(train)
    test["dict"] = [apply_lexicon(d, lexicon) for d in test["dialect"]]
    return dict(raw=raw, sha=shas, train=train, dev=dev, test=test, dropped=dropped, vsmec=vs,
                lexicon=lexicon, homo=homo, r11=r11, groups=sentence_groups(test, lexicon, homo))


def audit_table(D):
    """Bảng 2.4: [(tên, mong đợi, đo được)]"""
    sen, reg = D["test"]["sentiment"].value_counts(), D["test"]["region"].str.lower().str.strip().value_counts()
    rows = [("cặp train", 10859, len(D["train"])), ("cặp dev", 1157, len(D["dev"])),
            ("câu test", 1581, len(D["test"])), ("câu test bị bỏ", 22, D["dropped"])]
    rows += [(f"nhãn {k}", v, int(sen.get(k, 0))) for k, v in
             (("negative", 895), ("neutral", 345), ("positive", 341))]
    rows += [(f"vùng {k}", v, int(reg.get(k, 0))) for k, v in
             (("central", 1056), ("southern", 325), ("northern", 200))]
    rows += [(f"VSMEC {k}", v, len(D["vsmec"][k][1])) for k, v in (("train", 5548), ("val", 686), ("test", 693))]
    rows.append(("số từ trong từ điển", 341, len(D["lexicon"])))
    rows += [(f"từ điển[{k}]", v, D["lexicon"].get(k)) for k, v in
             (("mô", "đâu"), ("ni", "này"), ("rứa", "vậy"), ("răng", "sao"), ("chi", "gì"), ("mi", "mày"))]
    rows.append(("từ bị đổi ghép 1-1 (%)", 68.9, round(100 * D["r11"], 1)))
    rows.append(("số từ nhiều nghĩa", 117, len(D["homo"])))
    rows += [(f"nhóm {k}", v, int(D["groups"][k].sum())) for k, v in
             (("câu dễ", 405), ("nhiều nghĩa", 904), ("không 1-1", 546), ("ngoài từ điển", 322))]
    return rows


def check_audit(D):
    rows = audit_table(D)
    log("Bảng kiểm 2.4:")
    for name, want, got in rows:
        print(f"  {'OK  ' if want == got else 'LỆCH'} {name:26s} mong đợi {want!s:>8s} | đo được {got!s:>8s}")
    bad = [r for r in rows if r[1] != r[2]]
    if bad:
        raise SystemExit(f"DỪNG: {len(bad)} mục lệch bảng 2.4: {bad}")
    log(f"khớp toàn bộ {len(rows)} mục")


def audit(D):
    for n, df in D["raw"].items():
        print(f"\n=== {n} | {len(df)} dòng | sha256 {D['sha'][n]}")
        print(df.head(5).to_string(max_colwidth=60))
        print("kiểu:", {c: str(t) for c, t in df.dtypes.items()}, "| null:", df.isna().sum().to_dict())
        for c in ("label", "sentiment", "region"):
            if c in df:
                print(f"tập {c}:", df[c].value_counts(dropna=False).to_dict())
    print(flush=True)
    check_audit(D)


# ---------------------------------------------------------------- model (mục 3)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # gồm cả CUDA


class Adapters(nn.Module):
    """Houlsby /16, một cái sau mỗi lớp. up = 0 nên lúc mới tạo không đổi gì."""

    def __init__(self, hidden, layers, red=16):
        super().__init__()
        self.down = nn.ModuleList(nn.Linear(hidden, hidden // red) for _ in range(layers))
        self.up = nn.ModuleList(nn.Linear(hidden // red, hidden) for _ in range(layers))
        for d, u in zip(self.down, self.up):
            nn.init.normal_(d.weight, std=0.01)
            nn.init.zeros_(d.bias)
            nn.init.zeros_(u.weight)
            nn.init.zeros_(u.bias)

    def forward(self, i, h):
        return h + self.up[i](F.gelu(self.down[i](h)))


class Lab:
    """Thân đóng băng + hook gắn adapter + gom batch + suy luận."""

    def __init__(self, trunk, pad, device, infer_bs=256):
        self.trunk = trunk.to(device).eval()
        self.trunk.requires_grad_(False)
        self.pad, self.dev, self.infer_bs = pad, torch.device(device), infer_bs
        self.amp = self.dev.type == "cuda"
        self.hidden, self.layers = trunk.config.hidden_size, trunk.config.num_hidden_layers
        self.active = []             # adapter đang gắn, theo thứ tự: dialect trước, task sau
        for i, layer in enumerate(self.trunk.encoder.layer):
            layer.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            for a in self.active:
                h = a(i, h)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    def adapters(self):
        return Adapters(self.hidden, self.layers).to(self.dev)

    def scaler(self):
        return torch.amp.GradScaler(self.dev.type, enabled=self.amp)

    def collate(self, seqs):
        ids = torch.full((len(seqs), max(map(len, seqs))), self.pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        ids = ids.to(self.dev)
        return ids, (ids != self.pad).long()

    def fwd(self, ids, mask, dial=None, task_ad=None):
        """Hidden state lớp cuối, float32."""
        if self.active:
            raise RuntimeError("adapter của lần forward trước còn dính lại")
        self.active[:] = [a for a in (dial, task_ad) if a is not None]
        try:
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp):
                h = self.trunk(input_ids=ids, attention_mask=mask).last_hidden_state
        finally:
            self.active.clear()
        return h.float()

    @torch.no_grad()
    def map_batches(self, seqs, fn):
        """fn(ids, mask) -> tensor (n, k). Gom theo độ dài, trả về ĐÚNG thứ tự ban đầu."""
        while True:
            try:
                res = None
                for b in batches(seqs, self.infer_bs):
                    o = fn(*self.collate([seqs[j] for j in b]))
                    if res is None:
                        res = torch.zeros(len(seqs), o.shape[1], device=self.dev, dtype=torch.float32)
                    res[torch.as_tensor(b, device=self.dev)] = o.float()
                return res
            except torch.cuda.OutOfMemoryError:
                if self.infer_bs <= 8:
                    raise
            # ra khỏi except rồi mới dọn, để traceback không giữ tensor
            self.infer_bs //= 2
            torch.cuda.empty_cache()
            log(f"hết bộ nhớ khi suy luận, giảm batch suy luận còn {self.infer_bs}")

    def infer(self, seqs, dial=None, task=None):
        """[CLS] (không có task) hoặc logits (có task)."""
        def fn(ids, mask):
            h = self.fwd(ids, mask, dial, task.ad if task else None)[:, 0]
            return task.head(h) if task else h
        if task is not None and task.training:
            raise RuntimeError("bộ task đang ở train(), dropout còn bật")
        return self.map_batches(seqs, fn)


def batches(seqs, bs, rng=None):
    """Gom câu dài gần nhau để đỡ padding; có rng thì xáo trộn."""
    n = np.array([len(s) for s in seqs])
    if rng is None:
        idx = np.argsort(n, kind="stable")
    else:
        idx, big = rng.permutation(len(seqs)), bs * 50
        idx = np.concatenate([b[np.argsort(n[b], kind="stable")] for b in
                              (idx[i:i + big] for i in range(0, len(idx), big))])
    out = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if rng is not None:
        rng.shuffle(out)
    return out


class Task(nn.Module):
    def __init__(self, hidden, layers, k):
        super().__init__()
        self.ad = Adapters(hidden, layers)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Dropout(0.1), nn.Linear(hidden, k))


def lock(module):
    module.eval()
    module.requires_grad_(False)
    return module


def macro(y, p):
    """Macro-F1 (%), nhãn = hợp của y và p, giống mặc định của sklearn."""
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0:
        return float("nan")
    f = [2 * np.sum((y == c) & (p == c)) / (np.sum(y == c) + np.sum(p == c)) for c in np.union1d(y, p)]
    return 100 * float(np.mean(f))


def map_5cd(id2label):
    """id của 5CD -> id trong SEN, đổi qua TÊN nhãn."""
    names = {"NEG": "negative", "NEU": "neutral", "POS": "positive"}
    lab = {int(i): str(v).strip().upper()[:3] for i, v in id2label.items()}
    if sorted(lab) != [0, 1, 2] or set(lab.values()) != set(names):
        raise ValueError(f"id2label của 5CD lạ: {id2label}")
    return np.array([SEN.index(names[lab[i]]) for i in range(3)])


def label_5cd(lab, model, seqs):
    mp = map_5cd(model.config.id2label)
    model = model.to(lab.dev).eval()
    logits = lab.map_batches(seqs, lambda ids, mask: model(input_ids=ids, attention_mask=mask).logits)
    return mp[logits.argmax(-1).cpu().numpy()]


def check_finite(loss, what):
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss = {loss.item()} ở {what}")


def step_opt(sc, opt, loss, params):
    """Trả về 1 nếu GradScaler bỏ qua bước này vì gradient fp16 tràn, 0 nếu cập nhật thật."""
    opt.zero_grad(set_to_none=True)
    sc.scale(loss).backward()
    sc.unscale_(opt)
    nn.utils.clip_grad_norm_(params, 1.0)
    sc.step(opt)
    old = sc.get_scale()
    sc.update()
    if sc.is_enabled() and sc.get_scale() < 1:
        raise FloatingPointError("GradScaler tụt dưới 1: gradient tràn liên tục, adapter không còn được cập nhật")
    return int(sc.get_scale() < old)


def train_task(lab, cfg, name, xtr, ytr, xdv, ydv, k):
    set_seed(0)
    rng = np.random.default_rng(0)
    t = Task(lab.hidden, lab.layers, k).to(lab.dev)
    params = list(t.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.task_lr, weight_decay=0.01)
    sc = lab.scaler()
    y = torch.as_tensor(np.asarray(ytr), device=lab.dev)
    best, keep, hist = -1.0, None, []
    for ep in range(cfg.ep_task):
        t.train()
        for n, b in enumerate(batches(xtr, cfg.bs, rng)):
            ids, mask = lab.collate([xtr[j] for j in b])
            logits = t.head(lab.fwd(ids, mask, None, t.ad)[:, 0])
            loss = F.cross_entropy(logits, y[torch.as_tensor(b, device=lab.dev)])
            check_finite(loss, f"bộ {name}, epoch {ep}, batch {n}")
            step_opt(sc, opt, loss, params)
        t.eval()
        f = macro(ydv, lab.infer(xdv, task=t).argmax(-1).cpu().numpy())
        hist.append(round(f, 2))
        if f > best:
            best, keep = f, copy.deepcopy(t.state_dict())
    t.load_state_dict(keep)
    log(f"bộ {name}: macro-F1 dev theo epoch {hist}, giữ {best:.2f}")
    return lock(t), best


# ---------------------------------------------------------------- train adapter dialect (mục 4)

class Critic(nn.Module):
    """1 lớp transformer gộp cả câu + MLP 2 lớp chấm điểm (theo mô tả TADA).
    Spectral norm là lựa chọn của mình, paper không ghi."""

    def __init__(self, hidden, heads=12):
        super().__init__()

        def sn(a, b):
            return spectral_norm(nn.Linear(a, b))
        self.heads = heads
        self.pool = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.q, self.k, self.v, self.o = (sn(hidden, hidden) for _ in range(4))
        self.f1, self.f2 = sn(hidden, hidden), sn(hidden, hidden)
        self.n1, self.n2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.s1, self.s2 = sn(hidden, hidden), sn(hidden, 1)

    def forward(self, h, mask):
        x = torch.cat([self.pool.expand(len(h), -1, -1), h], 1)
        m = torch.cat([mask.new_ones(len(h), 1), mask], 1).bool()[:, None, None]
        z = self.n1(x)
        q, k, v = (f(z).view(*x.shape[:2], self.heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.o(a.transpose(1, 2).reshape(x.shape))
        x = x + self.f2(F.gelu(self.f1(self.n2(x))))
        return self.s2(F.gelu(self.s1(x[:, 0]))).squeeze(-1)


def l2_loss(cls, t_cls):
    return (cls - t_cls).norm(dim=-1).mean()          # KHÔNG bình phương


def kl_loss(student_logits, teacher_prob):
    """KL(teacher || student)"""
    return F.kl_div(student_logits.log_softmax(-1), teacher_prob, reduction="batchmean")


def critic_loss(critic, h, m, h_std, m_std):
    """Cực tiểu hóa cái này -> câu chuẩn điểm cao, dialect điểm thấp."""
    return critic(h.detach(), m).mean() - critic(h_std.detach(), m_std).mean()


def retrieval(q, gold, keys):
    """Câu dialect -> tìm câu chuẩn cùng nghĩa, top-1 theo cosine. Trả về mảng đúng/sai."""
    top = (F.normalize(q, dim=-1) @ F.normalize(gold, dim=-1).T).argmax(-1).cpu().numpy()
    return np.array([keys[i] == keys[j] for i, j in enumerate(top)], dtype=bool)


def same(logits, teacher_logits):
    return (logits.argmax(-1) == teacher_logits.argmax(-1)).cpu().numpy()


@dataclass
class World:
    """Mọi thứ cố định, dùng chung cho cả ba bản."""
    lab: Lab
    cfg: Cfg
    x: dict                 # x[split][dialect|standard|dict] = list token id
    keys: dict              # keys[dev|test] = norm(câu chuẩn)
    emo: Task
    sen: Task
    tc: dict = None         # tc[split][cls|emo|sen] của teacher
    lam0: float = None


def teacher_cache(lab, x, emo, sen):
    return {s: {"cls": lab.infer(x[s]["standard"]), "emo": lab.infer(x[s]["standard"], task=emo),
                "sen": lab.infer(x[s]["standard"], task=sen)} for s in x}


def compute_lam0(W):
    """L2 ban đầu / KL ban đầu, đo trên dev lúc chưa gắn adapter dialect."""
    q = W.x["dev"]["dialect"]
    l0 = l2_loss(W.lab.infer(q), W.tc["dev"]["cls"]).item()
    k0 = kl_loss(W.lab.infer(q, None, W.emo), W.tc["dev"]["emo"].softmax(-1)).item()
    return l0 / k0, l0, k0


def dev_score(W, d):
    """Dùng chung cho MỌI bản. KHÔNG dùng sentiment, vì đó là task giấu."""
    q, t = W.x["dev"]["dialect"], W.tc["dev"]
    cls = W.lab.infer(q, d)
    ag = 100 * same(W.lab.infer(q, d, W.emo), t["emo"]).mean()
    rt = 100 * retrieval(cls, t["cls"], W.keys["dev"]).mean()
    return dict(score=float((ag + rt) / 2), l2=l2_loss(cls, t["cls"]).item(), emo_same=float(ag), ret=float(rt))


def train_dial(W, method, lr, w, seed, epochs, max_steps=None):
    """TADA: L2 - w*critic | L2 | OURS: L2 + w*LAM0*KL(cảm xúc)"""
    if method not in METHODS:
        raise ValueError(method)
    lab, bs = W.lab, W.cfg.bs
    set_seed(seed)
    rng = np.random.default_rng(seed)
    d = lab.adapters()
    params = list(d.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sc = lab.scaler()
    if method == "TADA":
        cr = Critic(lab.hidden).to(lab.dev)
        # Critic: lr cố định, không warmup, không clip, theo notebook tham chiếu. Plan mục 4 chưa nói rõ.
        copt = torch.optim.Adam(cr.parameters(), lr=lr, betas=(0.5, 0.9))
    xd, xs = W.x["train"]["dialect"], W.x["train"]["standard"]
    t_cls, t_prob = W.tc["train"]["cls"], W.tc["train"]["emo"].softmax(-1)
    total, step = epochs * math.ceil(len(xd) / bs), 0
    best, keep, hist, skipped = -1.0, None, [], 0
    for ep in range(epochs):
        for b in batches(xd, bs, rng):
            at = f"{method} seed={seed} lr={lr:g} w={w:g}, epoch {ep}, bước {step}"
            bi = torch.as_tensor(b, device=lab.dev)
            ids, m = lab.collate([xd[j] for j in b])
            for g in opt.param_groups:                # warmup 6% rồi giảm tuyến tính
                g["lr"] = lr * min(1.0, (step + 1) / (0.06 * total)) * (1 - step / total)
            h = lab.fwd(ids, m, d)
            loss = l2_loss(h[:, 0], t_cls[bi])
            if method == "TADA":
                ids_s, m_s = lab.collate([xs[j] for j in b])
                with torch.no_grad():
                    h_std = lab.fwd(ids_s, m_s)
                c_loss = critic_loss(cr, h, m, h_std, m_s)
                check_finite(c_loss, "critic của " + at)
                copt.zero_grad(set_to_none=True)
                c_loss.backward()                     # critic chạy float32, không cần scaler
                copt.step()
                cr.requires_grad_(False)
                loss = loss - w * cr(h, m).mean()     # đánh lừa critic
                cr.requires_grad_(True)
            elif method == "OURS":
                h_emo = lab.fwd(ids, m, d, W.emo.ad)
                loss = loss + w * W.lam0 * kl_loss(W.emo.head(h_emo[:, 0]), t_prob[bi])
            check_finite(loss, at)
            skipped += step_opt(sc, opt, loss, params)
            step += 1
            if max_steps and step >= max_steps:
                return d, None, hist
        s = dev_score(W, d)
        hist.append({k: round(v, 3) for k, v in s.items()} | {"amp_skip": skipped})   # số bước bị bỏ, cộng dồn
        if s["score"] > best:
            best, keep = s["score"], copy.deepcopy(d.state_dict())
    d.load_state_dict(keep)
    return lock(d), best, hist


# ---------------------------------------------------------------- đo (mục 5)

def evaluate(W, seqs, d, y):
    lab, t = W.lab, W.tc["test"]
    ls = lab.infer(seqs, d, W.sen)
    pred, cls = ls.argmax(-1).cpu().numpy(), lab.infer(seqs, d)
    r = {"pred": pred.tolist(), "agree": same(ls, t["sen"]).astype(int).tolist(),
         "emo": same(lab.infer(seqs, d, W.emo), t["emo"]).astype(int).tolist(),
         "ret": retrieval(cls, t["cls"], W.keys["test"]).astype(int).tolist(),
         "pred_dist": np.bincount(pred, minlength=3).tolist()}
    if d is not None:                                 # đọc câu CHUẨN khi gắn adapter dialect
        ps = lab.infer(W.x["test"]["standard"], d, W.sen)
        r["std_f1"] = macro(y, ps.argmax(-1).cpu().numpy())
        r["std_same"] = 100 * float(same(ps, t["sen"]).mean())
    return r


def fmt(v):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return "-"
    return f"{np.mean(v):.1f}" + (f"±{np.std(v, ddof=1):.1f}" if len(v) > 1 else "")


def mean_or_nan(a):
    return float(np.mean(a)) if len(a) else float("nan")


def report(R, groups, y, std_pred, boot):
    """R[bản] = list kết quả evaluate theo seed. Trả về (chữ, dict tóm tắt)."""
    L, names = [], list(groups)

    def table(title, value):
        L.append(f"\n## {title}")
        L.append(f"{'':14s}" + "".join(f"{g:>15s}" for g in names))
        for m, rs in R.items():
            per = [[value(r, groups[g]) for g in names] for r in rs]
            L.append(f"{m:14s}" + "".join(f"{fmt([p[i] for p in per]):>15s}" for i in range(len(names))))
            if len(rs) > 1:
                L.extend(f"  {'seed ' + str(r['seed']):12s}" + "".join(f"{fmt([v]):>15s}" for v in p)
                         for r, p in zip(rs, per))

    def share(key):
        return lambda r, g: 100 * mean_or_nan(np.asarray(r[key])[g])

    L.append("Số câu: " + ", ".join(f"{g} {int(groups[g].sum())}" for g in names))
    L.append("(nhiều nghĩa / không 1-1 / ngoài từ điển là các nhóm nhỏ trong CÂU KHÓ, có thể CHỒNG nhau)")
    L.append("Mức trần, câu chuẩn: macro-F1 sentiment " +
             ", ".join(f"{g} {fmt([macro(y[groups[g]], std_pred[groups[g]])])}" for g in names))
    table("CHÍNH: sentiment (task giấu) giống câu chuẩn, %", share("agree"))
    table("Phụ: macro-F1 sentiment theo nhãn file (nhãn do LLM gán)",
          lambda r, g: macro(y[g], np.asarray(r["pred"])[g]))
    table("Tìm đúng câu chuẩn cùng nghĩa, top-1, %", share("ret"))
    table("Xem thêm: cảm xúc giống câu chuẩn, % (OURS đã học theo cái này)", share("emo"))
    L.append("\n## Đọc CÂU CHUẨN khi gắn adapter dialect")
    for m, rs in R.items():
        if "std_f1" in rs[0]:
            L.append(f"{m:14s} macro-F1 {fmt([r['std_f1'] for r in rs])} | giữ nguyên dự đoán "
                     f"{fmt([r['std_same'] for r in rs])}% | từng seed: "
                     + ", ".join(f"{r['std_f1']:.1f}/{r['std_same']:.1f}%" for r in rs))
    L.append(f"\n## Phân bố nhãn đoán {SEN}")
    L.append(f"{'nhãn file':14s} {np.bincount(y, minlength=3).tolist()}")
    L.append(f"{'câu chuẩn':14s} {np.bincount(std_pred, minlength=3).tolist()}")
    for m, rs in R.items():
        L.append(f"{m:14s} " + " ".join(str(r["pred_dist"]) for r in rs))

    L.append(f"\n## OURS hơn bao nhiêu điểm, khoảng tin cậy 95% (bootstrap theo câu {boot} lần, trung bình các seed)")
    rng, S = np.random.default_rng(0), {}
    for key, nm in (("agree", "sentiment giống câu chuẩn"), ("ret", "tìm câu")):
        A = {m: np.array([r[key] for r in rs], dtype=float) for m, rs in R.items()}
        for g in ("tất cả", "CÂU KHÓ"):
            i = np.flatnonzero(groups[g])
            for o in ("DICT", "TADA", "L2"):
                if len(i) == 0:
                    continue
                df = 100 * (A["OURS"].mean(0)[i] - A[o].mean(0)[i])
                bs = df[rng.integers(0, len(i), (boot, len(i)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                seeds = 100 * (A["OURS"][:, i].mean(1) - A[o][:, i].mean(1))   # DICT chỉ có 1 lần đo
                S[f"{key}|{g}|OURS-{o}"] = dict(diff=float(df.mean()), lo=float(lo), hi=float(hi),
                                                 seeds=seeds.tolist())
                L.append(f"{nm:26s} {g:8s} OURS - {o:5s} {df.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]"
                         f" | từng seed {', '.join(f'{v:+.2f}' for v in seeds)}")
    crit = {}
    for o in ("TADA", "DICT", "L2"):
        c = S.get(f"agree|CÂU KHÓ|OURS-{o}")
        crit[o] = bool(c and min(c["seeds"]) > 0 and c["lo"] > 0)
    S["ours_hon"] = crit
    L.append("\n## Dữ kiện cho tiêu chí mục 1 (thước đo chính, CÂU KHÓ)")
    L += [f"OURS hơn {o} ở mọi seed VÀ khoảng tin cậy nằm trên 0: {'CÓ' if v else 'KHÔNG'}" for o, v in crit.items()]
    return "\n".join(L), S


# ---------------------------------------------------------------- lưu / chạy tiếp (mục 7.4)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def state_digest(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode("utf-8"))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def write_atomic(path, fn):
    tmp = path.with_name(path.name + ".part")
    fn(tmp)
    tmp.replace(path)


class Store:
    """results.jsonl: mỗi lần chạy xong một dòng, khóa = vân tay (bản, seed, cấu hình, data, teacher)."""

    def __init__(self, out):
        self.out, self.path = out, out / "results.jsonl"
        (out / "adapters").mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.is_file():
            text = self.path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            good = []
            for ln in lines:
                try:
                    r = json.loads(ln)
                    self.rows[r["key"]] = r
                    good.append(ln)
                except (json.JSONDecodeError, KeyError, TypeError):
                    log("results.jsonl có dòng hỏng (bị ngắt giữa chừng?), bỏ dòng đó")
            if len(good) != len(lines) or (text and not text.endswith("\n")):
                write_atomic(self.path, lambda p: p.write_text("".join(x + "\n" for x in good), encoding="utf-8"))

    def get(self, key):
        r = self.rows.get(key)
        if r and r.get("adapter") and not (self.out / r["adapter"]).is_file():
            return None                               # mất file adapter thì coi như chưa xong
        return r

    def add(self, key, row):
        row = {"key": key, **row}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[key] = row
        return row


def free(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def estimate_minutes(W, todo):
    """todo[bản] = số epoch còn phải train. Đo thật cfg.time_steps bước mỗi bản."""
    cfg, dev, n = W.cfg, W.lab.dev, math.ceil(len(W.x["train"]["dialect"]) / W.cfg.bs)
    sync(dev)
    t = time.time()
    dev_score(W, None)
    sync(dev)
    t_dev, sec, sps = time.time() - t, 0.0, {}
    for m, eps in todo.items():
        if eps:
            train_dial(W, m, 5e-4, 1.0, 0, 1, max_steps=min(5, cfg.time_steps))       # khởi động
            sync(dev)
            t = time.time()
            train_dial(W, m, 5e-4, 1.0, 0, 1, max_steps=cfg.time_steps)
            sync(dev)
            sps[m] = (time.time() - t) / min(cfg.time_steps, n)
            sec += eps * (n * sps[m] + t_dev)
    free(dev)
    log("giây/bước:", {k: round(v, 3) for k, v in sps.items()}, f"| chấm dev {t_dev:.1f}s/epoch")
    return sec / 60


def run_experiment(W, out, y, groups, base):
    """Thử tham số -> train chính -> đo -> báo cáo. base: phần vân tay chung (cấu hình, data, teacher)."""
    cfg, store = W.cfg, Store(out)

    def key(kind, m, seed, lr, w, ep):
        return digest([base, kind, m, seed, lr, w, ep])

    tune = {(m, lr, w): key("tune", m, 0, lr, w, cfg.ep_tune) for m in METHODS for lr, w in cfg.grid[m]}
    left = {m: cfg.ep_tune * sum(store.get(k) is None for (mm, *_), k in tune.items() if mm == m)
            + cfg.ep_final * sum(all(store.get(key("main", m, s, lr, w, cfg.ep_final)) is None
                                     for lr, w in cfg.grid[m]) for s in cfg.seeds) for m in METHODS}
    if any(left.values()):
        est, used = estimate_minutes(W, left), (time.time() - T0) / 60
        log(f"đã chạy {used:.1f} phút, ước lượng còn {est:.1f} phút, tổng {used + est:.1f} phút")
        if used + est > cfg.max_minutes:
            raise SystemExit(f"DỪNG: ước lượng tổng {used + est:.0f} phút > {cfg.max_minutes:.0f} phút, cần hỏi người dùng")

    best = {}
    for m in METHODS:                                 # cả ba bản được thử số lần như nhau
        rs = []
        for lr, w in cfg.grid[m]:
            k = tune[m, lr, w]
            r, tag = store.get(k), "bỏ qua, đã xong"
            if r is None:
                d, score, hist = train_dial(W, m, lr, w, 0, cfg.ep_tune)
                r = store.add(k, dict(kind="tune", method=m, seed=0, lr=lr, w=w, epochs=cfg.ep_tune,
                                      dev=score, dev_hist=hist))
                tag = "xong"
                del d
                free(W.lab.dev)
            log(f"thử {m:5s} lr={lr:g} w={w:g} -> dev {r['dev']:.2f} ({tag})")
            rs.append((r["dev"], lr, w))
        best[m] = max(rs)[1:]
    log("cấu hình được chọn:", best)

    R = {"NONE": [evaluate(W, W.x["test"]["dialect"], None, y)], "DICT": [evaluate(W, W.x["test"]["dict"], None, y)]}
    hard = groups["CÂU KHÓ"]
    for m, rs in R.items():
        rs[0]["seed"] = "-"
        k = key("baseline", m, 0, 0, 0, 0)
        if store.get(k) is None:
            store.add(k, dict(kind="baseline", method=m, **rs[0]))
    for m in METHODS:
        R[m] = []
        lr, w = best[m]
        for s in cfg.seeds:
            k = key("main", m, s, lr, w, cfg.ep_final)
            r, tag = store.get(k), "bỏ qua, đã xong"
            if r is None:
                d, score, hist = train_dial(W, m, lr, w, s, cfg.ep_final)
                sd = {n: v.detach().cpu().clone() for n, v in d.state_dict().items()}
                rel = f"adapters/{m}_seed{s}_{k[:8]}.pt"     # kèm vân tay, cấu hình khác không ghi đè
                write_atomic(out / rel, lambda p: torch.save(sd, p))
                r = store.add(k, dict(kind="main", method=m, seed=s, lr=lr, w=w, epochs=cfg.ep_final, dev=score,
                                      dev_hist=hist, adapter=rel, adapter_sha=state_digest(sd),
                                      **evaluate(W, W.x["test"]["dialect"], d, y)))
                tag = "xong"
                del d
                free(W.lab.dev)
            R[m].append(r)
            log(f"{m} seed {s}: dev {r['dev']:.2f} | sentiment giống câu chuẩn {100 * np.mean(r['agree']):.1f}"
                f" | câu khó {100 * mean_or_nan(np.asarray(r['agree'])[hard]):.1f} ({tag})")
            for ep, hh in enumerate(r["dev_hist"]):
                print(f"      epoch {ep}: {hh}", flush=True)
    std_pred = W.tc["test"]["sen"].argmax(-1).cpu().numpy()
    text, summary = report(R, groups, y, std_pred, cfg.boot)
    print(text, flush=True)
    write_atomic(out / "tables.txt", lambda p: p.write_text(text + "\n", encoding="utf-8"))
    write_atomic(out / "summary.json", lambda p: p.write_text(
        json.dumps({"best": best, "compare": summary}, ensure_ascii=False, indent=1), encoding="utf-8"))
    shas = [(r["adapter_sha"], f"{m} seed {r['seed']}") for m in METHODS for r in R[m]]
    if len({a for a, _ in shas}) != len(shas):       # kiểm sau khi đã ghi hết kết quả
        raise RuntimeError(f"có hai lần train ra adapter giống hệt nhau, nghi có bug: {shas}")
    return R, summary


# ---------------------------------------------------------------- môi trường

def ensure_deps():
    """Cài trước khi import transformers. Không đụng tới torch."""
    def ver(p):
        try:
            return importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            return None
    if ver("transformers") != TRANSFORMERS or ver("sentencepiece") is None:
        if "transformers" in sys.modules:
            raise RuntimeError("transformers đã được import trước khi cài đúng phiên bản")
        retry(lambda: subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS}",
                                      "sentencepiece"], check=True), "pip install")
        importlib.invalidate_caches()
    import transformers
    if transformers.__version__ != TRANSFORMERS:
        raise RuntimeError(f"cần transformers {TRANSFORMERS}, đang có {transformers.__version__}")


def pick_device(need_gpu):
    if torch.cuda.is_available():
        a = torch.randn(512, 512, device="cuda:0")
        if not torch.isfinite((a @ a).sum()).item():  # phép tính thật mới lộ ra GPU không được hỗ trợ
            raise RuntimeError("GPU tính ra số không hợp lệ")
        log("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
        return "cuda:0"
    if need_gpu:
        raise SystemExit("DỪNG: bản đầy đủ bắt buộc có GPU, torch.cuda không thấy GPU nào")
    log("không có GPU, chạy CPU | torch", torch.__version__)
    return "cpu"


def retry(fn, what):
    for k in range(3):
        try:
            return fn()
        except Exception as e:
            log(f"{what} lỗi lần {k + 1}/3: {type(e).__name__}: {str(e)[:200]}")
            if k == 2:
                raise
            time.sleep((30, 120)[k])                  # đủ lâu để qua giới hạn tần suất (429)


def hf_commits():
    from huggingface_hub import HfApi
    api = HfApi()
    c = {r: retry(lambda r=r: api.model_info(r).sha, r) for r in (TRUNK, CLF5CD)}
    c.update({r: retry(lambda r=r: api.dataset_info(r).sha, r) for r in ("Biu3010/ViDia2Std", "clapAI/UIT-VSMEC")})
    return c


def load_tokenizer(rev):
    from transformers import AutoTokenizer
    tk = retry(lambda: AutoTokenizer.from_pretrained(TRUNK, use_fast=False, revision=rev), "tokenizer")
    want = ["▁Răng", "▁mi", "▁làm", "▁rứa", "?"]
    if isinstance(tk, bool) or tk is None or (got := tk.tokenize("Răng mi làm rứa?")) != want:
        raise RuntimeError(f"tokenizer hỏng: {type(tk)}, {None if isinstance(tk, bool) or tk is None else got}")
    return tk


class Tee:
    def __init__(self, stream, path):
        self.stream, self.file = stream, path.open("a", encoding="utf-8")

    def write(self, s):
        self.file.write(s)
        self.file.flush()
        return self.stream.write(s)

    def flush(self):
        self.file.flush()
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


def cut(D, smoke):
    """Smoke: 256 cặp train, 64 dev, 64 test, 200 câu VSMEC (val/test 64). Từ điển vẫn học từ cả train."""
    if not smoke:
        return D
    D = dict(D, train=D["train"].head(256), dev=D["dev"].head(64), test=D["test"].head(64))
    D["groups"] = {k: v[:64] for k, v in D["groups"].items()}
    D["vsmec"] = {s: (t[:n], y[:n]) for s, n in (("train", 200), ("val", 64), ("test", 64))
                  for t, y in [D["vsmec"][s]]}
    return D


def pipeline(cfg, out, data_dir):
    smoke = cfg.mode == "smoke"
    ensure_deps()
    device = pick_device(need_gpu=not smoke)
    D = load_data(data_dir)
    if not smoke:
        check_audit(D)
    D = cut(D, smoke)
    commits = hf_commits()
    env = dict(python=platform.python_version(), platform=platform.platform(),
               gpu=torch.cuda.get_device_name(0) if device != "cpu" else None, cuda=torch.version.cuda,
               libs={p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "sentencepiece", "numpy", "pandas", "huggingface_hub", "tokenizers")},
               data_sha256=D["sha"], hf_commits=commits, config=asdict(cfg))

    def save_env():
        write_atomic(out / "env.json", lambda p: p.write_text(
            json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8"))
    save_env()

    from transformers import AutoModel, AutoModelForSequenceClassification
    tk = load_tokenizer(commits[TRUNK])
    trunk = retry(lambda: AutoModel.from_pretrained(TRUNK, add_pooling_layer=False, revision=commits[TRUNK]), "ViSoBERT")
    lab = Lab(trunk.float(), tk.pad_token_id, device)

    def enc(texts):
        return [tk(str(t), truncation=True, max_length=cfg.maxlen)["input_ids"] for t in texts]

    x = {s: {c: enc(D[s][c]) for c in ("dialect", "standard")} for s in ("train", "dev", "test")}
    x["test"]["dict"] = enc(D["test"]["dict"])
    keys = {s: [norm(t) for t in D[s]["standard"]] for s in ("dev", "test")}
    vs = {s: (enc(t), y) for s, (t, y) in D["vsmec"].items()}
    log("cặp:", {s: len(D[s]) for s in ("train", "dev", "test")}, "| VSMEC:", {s: len(v[1]) for s, v in vs.items()})

    # Bộ task: lưu lại để khi chạy tiếp, các lần train mới và cũ có CÙNG teacher
    base = dict(config={k: v for k, v in asdict(cfg).items() if k not in ("time_steps", "max_minutes", "boot")},
                code=sha256(__file__) if "__file__" in globals() else None, data=D["sha"], commits={k: commits[k] for k in (TRUNK, CLF5CD)})
    tpath, want = out / "teacher.pt", digest(base)
    saved = None
    if tpath.is_file():
        try:
            saved = torch.load(tpath, map_location="cpu", weights_only=True)
        except Exception as e:                        # file hỏng thì train lại bộ task
            log(f"teacher.pt không đọc được ({type(e).__name__}), train lại")
    if saved and saved["key"] == want:
        emo, sen = (Task(lab.hidden, lab.layers, k).to(lab.dev) for k in (7, 3))
        emo.load_state_dict(saved["emo"])
        sen.load_state_dict(saved["sen"])
        lock(emo), lock(sen)
        info = saved["info"]
        log("dùng lại bộ task đã lưu")
    else:
        clf = retry(lambda: AutoModelForSequenceClassification.from_pretrained(CLF5CD, revision=commits[CLF5CD]), "5CD")
        clf = clf.float()
        ys = {s: label_5cd(lab, clf, x[s]["standard"]) for s in ("train", "dev")}
        del clf
        free(lab.dev)
        log("nhãn 5CD cho câu chuẩn:", {s: np.bincount(v, minlength=3).tolist() for s, v in ys.items()}, SEN)
        emo, f_emo = train_task(lab, cfg, "cảm xúc", *vs["train"], *vs["val"], 7)
        sen, f_sen = train_task(lab, cfg, "sentiment", x["train"]["standard"], ys["train"],
                                x["dev"]["standard"], ys["dev"], 3)
        info = dict(emo_val_f1=f_emo, sen_dev_f1=f_sen,
                    emo_test_f1=macro(vs["test"][1], lab.infer(vs["test"][0], task=emo).argmax(-1).cpu().numpy()))
        cpu = {n: {k: v.detach().cpu() for k, v in t.state_dict().items()} for n, t in (("emo", emo), ("sen", sen))}
        write_atomic(tpath, lambda p: torch.save(dict(key=want, info=info, **cpu), p))
    log("bộ task:", {k: round(v, 2) for k, v in info.items()})
    base["teacher"] = [state_digest(emo.state_dict()), state_digest(sen.state_dict())]

    W = World(lab, cfg, x, keys, emo, sen, teacher_cache(lab, x, emo, sen))
    W.lam0, l0, k0 = compute_lam0(W)
    log(f"ban đầu trên dev: L2 = {l0:.4f}, KL = {k0:.4f}, LAM0 = {W.lam0:.3f} |", dev_score(W, None))
    env.update(teacher=info, lam0=W.lam0, l2_0=l0, kl_0=k0)
    save_env()
    y = np.array([SEN.index(s) for s in D["test"]["sentiment"]])
    run_experiment(W, out, y, D["groups"], base)
    log("XONG. Kết quả ở", out)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--audit", action="store_true")
    g.add_argument("--smoke", action="store_true")
    args, extra = ap.parse_known_args(argv)
    if extra and not Path("/kaggle/working").is_dir():      # Kaggle có thể tự thêm tham số
        ap.error(f"cờ lạ: {extra}")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.audit:
        audit(load_data(OUT))
        return
    cfg = smoke_cfg() if args.smoke else Cfg()
    out = OUT / "smoke" if args.smoke else OUT              # smoke không lẫn với kết quả thật
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout, sys.stderr = Tee(sys.stdout, out / "run.log"), Tee(sys.stderr, out / "run.log")
    log("bắt đầu, chế độ", cfg.mode)
    pipeline(cfg, out, OUT)


if __name__ == "__main__":
    main()
