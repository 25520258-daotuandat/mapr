"""Test trên XLM-R tí hon khởi tạo ngẫu nhiên, CPU."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score
from transformers import XLMRobertaConfig, XLMRobertaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402

PAD = 1


def tiny_lab(infer_bs=5):
    torch.manual_seed(0)
    c = XLMRobertaConfig(vocab_size=60, hidden_size=48, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=64, max_position_embeddings=40, pad_token_id=PAD)
    return run.Lab(XLMRobertaModel(c, add_pooling_layer=False), PAD, "cpu", infer_bs)


def seqs(n, seed, lo=3, hi=12):
    r = np.random.default_rng(seed)
    return [[0, *r.integers(5, 60, r.integers(lo, hi)).tolist(), 2] for _ in range(n)]


def task(lab, k, seed=0):
    torch.manual_seed(seed)
    t = run.Task(lab.hidden, lab.layers, k)
    for u in t.ad.up:                        # adapter task có tác dụng thật
        torch.nn.init.normal_(u.weight, std=0.05)
    return run.lock(t)


def noisy(lab, seed=0):
    torch.manual_seed(seed)
    d = lab.adapters()
    for u in d.up:
        torch.nn.init.normal_(u.weight, std=0.5)
    return d


@pytest.fixture
def W():
    lab = tiny_lab()
    cfg = run.smoke_cfg()
    cfg.bs, cfg.seeds, cfg.boot = 4, (0, 1), 50
    x = {s: {"dialect": seqs(n, i), "standard": seqs(n, i + 10)}
         for i, (s, n) in enumerate([("train", 18), ("dev", 11), ("test", 13)])}
    x["test"]["dict"] = seqs(13, 99)
    keys = {s: [f"{s}{i}" for i in range(len(x[s]["dialect"]))] for s in ("dev", "test")}
    emo, sen = task(lab, 7, 1), task(lab, 3, 2)
    w = run.World(lab, cfg, x, keys, emo, sen, run.teacher_cache(lab, x, emo, sen))
    w.lam0 = run.compute_lam0(w)[0]
    return w


def snap(m):
    return copy.deepcopy(m.state_dict())


def equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# 1
def test_new_adapter_is_identity():
    lab, s = tiny_lab(), seqs(9, 0)
    assert torch.equal(lab.infer(s), lab.infer(s, lab.adapters()))
    assert not torch.allclose(lab.infer(s), lab.infer(s, noisy(lab)))


# 2
def test_param_count():
    assert sum(p.numel() for p in run.Adapters(768, 12).parameters()) == 894528


# 3
def test_teacher_unchanged_after_adapter(W):
    lab, s = W.lab, seqs(9, 0)
    a, b = lab.infer(s), lab.infer(s, task=W.emo)
    lab.infer(s, noisy(lab), W.sen)
    assert lab.active == []
    assert torch.equal(a, lab.infer(s)) and torch.equal(b, lab.infer(s, task=W.emo))
    assert all(len(layer._forward_hooks) == 1 for layer in lab.trunk.encoder.layer)


# 4
def test_active_cleared_on_error():
    lab = tiny_lab()

    class Boom(torch.nn.Module):
        def forward(self, i, h):
            if i == 1:
                raise ValueError("boom")
            return h
    ids, m = lab.collate(seqs(2, 0))
    with pytest.raises(ValueError):
        lab.fwd(ids, m, Boom())
    assert lab.active == []
    lab.fwd(ids, m)


def test_adapter_order_dialect_then_task():
    lab, order = tiny_lab(), []

    class Rec(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, i, h):
            order.append((i, self.n))
            return h
    lab.fwd(*lab.collate(seqs(2, 0)), Rec("dialect"), Rec("task"))
    assert order == [(0, "dialect"), (0, "task"), (1, "dialect"), (1, "task")]


# 5
@pytest.mark.parametrize("m", run.METHODS)
def test_only_dialect_adapter_changes(W, m):
    before = [snap(x) for x in (W.lab.trunk, W.emo, W.sen)]
    tc = copy.deepcopy(W.tc)
    torch.manual_seed(3)
    init = W.lab.adapters().state_dict()
    d, _, _ = run.train_dial(W, m, 2e-3, 1.0, 3, 2)
    assert all(equal(a, snap(x)) for a, x in zip(before, (W.lab.trunk, W.emo, W.sen)))
    assert all(torch.equal(tc[s][k], W.tc[s][k]) for s in tc for k in tc[s])
    assert all(not torch.equal(init[k], v) for k, v in d.state_dict().items())
    assert all(p.grad is None for x in (W.lab.trunk, W.emo, W.sen) for p in x.parameters())


def test_train_reproducible_and_methods_differ(W):
    out = {m: run.train_dial(W, m, 2e-3, 1.0, 0, 1)[0].state_dict() for m in run.METHODS}
    assert equal(out["OURS"], run.train_dial(W, "OURS", 2e-3, 1.0, 0, 1)[0].state_dict())
    assert not equal(out["TADA"], out["L2"]) and not equal(out["OURS"], out["L2"])
    assert not equal(out["L2"], run.train_dial(W, "L2", 2e-3, 1.0, 1, 1)[0].state_dict())


def test_l2_training_reduces_l2(W):
    for k in W.tc:                            # đích lệch hẳn, học được
        W.tc[k]["cls"] += torch.linspace(-1, 1, 48)
    before = run.dev_score(W, None)["l2"]
    _, _, hist = run.train_dial(W, "L2", 5e-3, 0, 0, 15)    # xem lịch sử, vì checkpoint giữ theo điểm dev
    assert hist[-1]["l2"] < 0.1 * before


def test_best_checkpoint_is_kept(W, monkeypatch):
    scores, states = iter([1.0, 9.0, 3.0]), []

    def fake(_, d):
        states.append(snap(d))
        return dict(score=next(scores), l2=0.0)
    monkeypatch.setattr(run, "dev_score", fake)
    d, best, _ = run.train_dial(W, "L2", 2e-3, 0, 0, 3)
    assert best == 9.0 and equal(snap(d), states[1]) and not equal(states[1], states[2])


# 6
def test_critic_sign():
    torch.manual_seed(0)
    cr = run.Critic(48)
    opt = torch.optim.Adam(cr.parameters(), lr=1e-3, betas=(0.5, 0.9))
    h, hs, m = torch.randn(8, 6, 48) - 0.5, torch.randn(8, 6, 48) + 0.5, torch.ones(8, 6, dtype=torch.long)
    for _ in range(30):
        opt.zero_grad()
        run.critic_loss(cr, h, m, hs, m).backward()
        opt.step()
    assert cr(hs, m).mean() > cr(h, m).mean() + 0.1
    # bước adapter: giảm -critic(h) phải làm điểm dialect TĂNG. eval() để spectral norm đứng yên khi so
    cr.eval()
    g = h.clone().requires_grad_(True)
    (-cr(g, m).mean()).backward()
    assert cr(h - 0.1 * g.grad / g.grad.norm(), m).mean() > cr(h, m).mean()


def test_critic_ignores_padding():
    torch.manual_seed(0)
    cr = run.Critic(48).eval()
    h, m = torch.randn(2, 6, 48), torch.tensor([[1, 1, 1, 0, 0, 0]] * 2)
    h2 = h.clone()
    h2[:, 3:] = 100
    assert torch.allclose(cr(h, m), cr(h2, m), atol=1e-5)


# 7
def test_kl_zero_and_direction():
    a, b = torch.randn(5, 7), torch.randn(5, 7)
    assert abs(run.kl_loss(a, a.softmax(-1)).item()) < 1e-6
    p, q = b.softmax(-1), a.softmax(-1)      # teacher b, student a
    want = (p * (p.log() - q.log())).sum(-1).mean()
    rev = (q * (q.log() - p.log())).sum(-1).mean()
    got = run.kl_loss(a, p)
    assert torch.allclose(got, want, atol=1e-6) and not torch.allclose(got, rev, atol=1e-3)


def test_l2_not_squared():
    assert run.l2_loss(torch.tensor([[3.0, 4.0], [0, 0]]), torch.zeros(2, 2)).item() == 2.5


# 8
def test_infer_keeps_order(W):
    s = seqs(23, 5, 2, 20)
    d = noisy(W.lab)
    one = torch.cat([W.lab.infer([x], d, W.emo) for x in s])
    assert torch.allclose(W.lab.infer(s, d, W.emo), one, atol=1e-5)


def test_batches_cover_everything_once():
    s = seqs(37, 1)
    for rng in (None, np.random.default_rng(0)):
        assert sorted(np.concatenate(run.batches(s, 4, rng)).tolist()) == list(range(37))


# 9
def test_padding_does_not_change_cls():
    lab = tiny_lab()
    a, b = seqs(1, 0, 3, 4)[0], seqs(1, 1, 25, 26)[0]
    x = lab.fwd(*lab.collate([a]))[0, 0]
    y = lab.fwd(*lab.collate([a, b]))[0, 0]
    assert torch.allclose(x, y, atol=1e-5)


# 10
def test_labels():
    assert run.emo_ids(["Other", " Fear ", "Disgust"]).tolist() == [0, 6, 1]
    with pytest.raises(ValueError):
        run.emo_ids(["Other", "3"])
    assert run.map_5cd({0: "NEG", 1: "POS", 2: "NEU"}).tolist() == [0, 2, 1]
    assert run.map_5cd({"2": "NEG", "0": "POS", "1": "NEU"}).tolist() == [2, 1, 0]
    with pytest.raises(ValueError):
        run.map_5cd({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


# 11
def test_retrieval():
    g = torch.randn(6, 16)
    assert run.retrieval(g, g, list("abcdef")).all()
    g[3] = g[1]                              # câu chuẩn lặp: argmax trả về câu nào cũng phải tính đúng
    assert run.retrieval(g, g, list("abcbef")).all()
    assert run.retrieval(g.roll(1, 0), g, list("abcbef")).sum() == 0


# 12
def test_macro_matches_sklearn():
    r = np.random.default_rng(0)
    for y, p in [(r.integers(0, 3, 50), r.integers(0, 3, 50)), (np.array([0, 0, 1]), np.array([0, 2, 1]))]:
        assert run.macro(y, p) == pytest.approx(100 * f1_score(y, p, average="macro"))
    assert math.isnan(run.macro([], []))


# 13
def test_dev_score_and_training_blind_to_sentiment(W):
    d = noisy(W.lab)
    s = run.dev_score(W, d)
    ref = {m: run.train_dial(W, m, 2e-3, 1.0, 0, 1)[0].state_dict() for m in run.METHODS}
    W.sen = None
    for k in W.tc:
        W.tc[k]["sen"] = None
    assert run.dev_score(W, d) == s
    assert all(equal(v, run.train_dial(W, m, 2e-3, 1.0, 0, 1)[0].state_dict()) for m, v in ref.items())


# 14
def test_resume(W, tmp_path, monkeypatch):
    y = np.arange(13) % 3
    g = {k: np.ones(13, bool) for k in ("tất cả", "CÂU KHÓ")} | {"câu dễ": np.zeros(13, bool)}
    calls, real = [], run.train_dial

    def spy(W, m, lr, w, seed, ep, max_steps=None):
        if max_steps is None:
            calls.append((m, seed))
        return real(W, m, lr, w, seed, ep, max_steps)
    monkeypatch.setattr(run, "train_dial", spy)
    R1, S1 = run.run_experiment(W, tmp_path, y, g, {"data": 1})
    assert len(calls) == 3 + 6                # 3 lần thử + 3 bản x 2 seed
    calls.clear()
    R2, S2 = run.run_experiment(W, tmp_path, y, g, {"data": 1})
    assert calls == [] and S1 == S2

    p = tmp_path / "results.jsonl"            # bị ngắt giữa lúc ghi dòng cuối, và mất 1 file adapter
    p.write_text(p.read_text(encoding="utf-8")[:-20], encoding="utf-8")
    next(tmp_path.glob("adapters/TADA_seed0_*.pt")).unlink()
    _, S3 = run.run_experiment(W, tmp_path, y, g, {"data": 1})
    assert calls == [("TADA", 0), ("OURS", 1)] and S3 == S1
    calls.clear()
    run.run_experiment(W, tmp_path, y, g, {"data": 2})      # data khác thì phải chạy lại hết
    assert len(calls) == 9


def test_time_limit_stops(W, tmp_path):
    W.cfg.max_minutes = 0.0
    with pytest.raises(SystemExit):
        run.run_experiment(W, tmp_path, np.zeros(13, int), {}, {})


def test_nan_stops(W):
    W.tc["train"]["cls"][:] = float("nan")
    with pytest.raises(FloatingPointError, match="L2 seed=0"):
        run.train_dial(W, "L2", 1e-3, 0, 0, 1)


def test_clean_pairs_and_lexicon():
    tr = pd.DataFrame({"dialect": ["mi đi", "A b", None, "x"], "standard": ["mày đi", "a b", "c", None], "region": "c"})
    dv = pd.DataFrame({"dialect": ["MI  đi!", "mới", "t"], "standard": ["1", "2", "3"], "region": "c"})
    te = pd.DataFrame({"dialect": ["mi, đi", "t"], "standard": ["mày", "t"], "sentiment": ["Neutral ", "positive"], "region": "c"})
    a, b, c, n = run.clean_pairs(tr, dv, te)
    assert (len(a), b["dialect"].tolist(), c["dialect"].tolist(), n) == (2, ["mới"], ["t"], 1)
    assert list(b.index) == [0] and list(c.index) == [0]
    lx, homo, _ = run.build_lexicon(pd.DataFrame({"dialect": ["mi đi"] * 3, "standard": ["mày đi"] * 3}))
    assert lx == {"mi": "mày"} and run.apply_lexicon("Mi đi mô?", lx) == "mày đi mô?"


def test_store_survives_broken_file(tmp_path):
    s = run.Store(tmp_path)
    s.add("a", {"v": 1})
    s.add("b", {"v": 2})
    p = tmp_path / "results.jsonl"
    p.write_bytes(p.read_bytes()[:-1])        # mất đúng dấu xuống dòng cuối
    run.Store(tmp_path).add("c", {"v": 3})
    assert list(run.Store(tmp_path).rows) == ["a", "b", "c"]
    p.write_bytes(p.read_bytes() + b"\xff\xfe rac")
    assert list(run.Store(tmp_path).rows) == ["a", "b", "c"]


def test_adapter_file_not_overwritten_by_other_config(W, tmp_path):
    y, g = np.arange(13) % 3, {k: np.ones(13, bool) for k in ("tất cả", "CÂU KHÓ")}
    W.cfg.seeds = (0,)
    for data in (1, 2):
        run.run_experiment(W, tmp_path, y, g, {"data": data})
        W.tc["train"]["cls"] += 0.1
    rows = [r for r in run.Store(tmp_path).rows.values() if r["kind"] == "main"]
    assert len(rows) == 6
    for r in rows:
        assert run.state_digest(torch.load(tmp_path / r["adapter"], weights_only=True)) == r["adapter_sha"]


def test_retry_waits_then_gives_up(monkeypatch):
    naps, n = [], []
    monkeypatch.setattr(run.time, "sleep", naps.append)

    def bad():
        n.append(1)
        raise OSError("429")
    with pytest.raises(OSError):
        run.retry(bad, "x")
    assert len(n) == 3 and naps == [30, 120]
