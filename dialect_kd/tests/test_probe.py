import numpy as np
import pytest
import torch
from test_run import noisy, seqs, tiny_lab

import probe
import run


def test_tap_sees_output_after_adapter_and_cleans_up():
    lab, s = tiny_lab(), seqs(9, 0)
    d, ref = noisy(lab), lab.infer(s, noisy(lab))
    tap = probe.Tap(lab)
    a, b = tap.states(s)["CLS"], tap.states(s, d)["CLS"]
    tap.close()
    assert a.shape == (9, 2, 48)
    assert torch.allclose(b[:, -1], ref) and torch.allclose(a[:, -1], lab.infer(s))   # đúng thứ tự câu
    assert not torch.allclose(a[:, 0], b[:, 0])                                       # lớp 1 cũng đã qua adapter
    assert all(len(m._forward_hooks) == 1 for m in lab.trunk.encoder.layer)


def test_mean_pool_ignores_padding():
    lab, s = tiny_lab(), seqs(5, 0, 2, 20)
    tap = probe.Tap(lab)
    al = tap.states(s)["trung bình từ"]
    one = torch.cat([tap.states([x])["trung bình từ"] for x in s])
    assert torch.allclose(al, one, atol=1e-5)


def test_layer_table_values():
    t = torch.tensor([[[3.0, 0]], [[0, 4.0]]])                 # 2 câu, 1 lớp: cách nhau 5
    r = probe.layer_table(t, t + torch.tensor([2.0, 0]), t + torch.tensor([1.0, 0])).iloc[0]
    assert (r["2_câu_khác_nhau"], r["L2_chưa_adapter"], r["L2_có_adapter"]) == (5, 2, 1)
    assert r["lệch_chưa"] == pytest.approx(0.4) and r["giảm_%"] == pytest.approx(50)


def test_confidence_tables():
    t = torch.log(torch.tensor([[0.95, 0.03, 0.02], [0.4, 0.35, 0.25], [1.0, 1e-9, 1e-9]]))
    flip = t.clone()
    flip[1] = t[1].flip(0)
    rows = probe.teacher_rows(t, flip, t)
    conf, label = probe.confidence_tables(rows)
    assert conf["số_câu"].tolist() == [1, 0, 0, 1, 1] and label["số_câu"].tolist() == [3]
    assert conf["giống_chưa"].iloc[0] == 0 and conf["giống_có"].iloc[0] == 100
    assert np.allclose(rows["KL_có"], 0, atol=1e-6) and rows["KL_chưa"][1] > 0


def test_config_is_the_one_chosen_before():
    assert (probe.LR, probe.SEED, run.Cfg().ep_final) == (2e-3, 0, 10)
