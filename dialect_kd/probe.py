"""Train lại bộ cảm xúc + adapter L2 seed 0, rồi đo 2 thứ trên dev. Cần run.py nằm cùng thư mục.

  python probe.py           bắt buộc có GPU, train đúng như lần chạy đầy đủ
  python probe.py --smoke   cắt nhỏ, CPU được, chỉ để bắt lỗi

Không TADA, không KL trong loss, không dò tham số. test chỉ được đọc để LỌC TRÙNG (cho train/dev giống hệt
lần chạy cũ), không đưa vào model, không chấm điểm.

Phép đo 1, độ lệch từng lớp: sau mỗi lớp encoder, vector của câu dialect cách câu chuẩn bao xa,
           khi chưa gắn adapter và khi gắn adapter L2.
Phép đo 2, độ chắc của teacher: xác suất cảm xúc cao nhất teacher đưa ra trên câu chuẩn, và student có đoán
           giống teacher không ở từng mức chắc.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import run

LR, SEED = 2e-3, 0                      # cấu hình L2 được chọn trong log cũ: {'L2': (0.002, 0.0)}
BINS = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0]


class Tap:
    """Ghi vector sau từng lớp. Phải tạo SAU Lab: hook chạy theo thứ tự gắn, nên thấy output đã qua adapter."""

    def __init__(self, lab):
        self.lab, self.rec = lab, []
        self.handles = [m.register_forward_hook(self._hook) for m in lab.trunk.encoder.layer]

    def _hook(self, mod, inp, out):
        self.rec.append((out[0] if isinstance(out, tuple) else out).float())

    def close(self):
        for h in self.handles:
            h.remove()

    def states(self, seqs, dial=None):
        """{'CLS': (n, số lớp, H), 'trung bình từ': (n, số lớp, H)}"""
        def fn(ids, mask):
            self.rec.clear()
            self.lab.fwd(ids, mask, dial)
            h = torch.stack(self.rec, 1)                       # (n, lớp, từ, H)
            m = mask[:, None, :, None].float()
            self.rec.clear()
            return torch.cat([h[:, :, 0], (h * m).sum(2) / m.sum(2)], -1).flatten(1)
        r = self.lab.map_batches(seqs, fn).view(len(seqs), self.lab.layers, 2, self.lab.hidden)
        return {"CLS": r[:, :, 0], "trung bình từ": r[:, :, 1]}


def layer_table(t, none, l2):
    """Mỗi tham số (n, lớp, H). lệch = L2 chia cho khoảng cách giữa hai câu chuẩn KHÁC nhau ở cùng lớp."""
    def dist(a, b):
        return (a - b).norm(dim=-1).mean(0)

    def cos(a):
        return F.cosine_similarity(a, t, dim=-1).mean(0)
    base, d0, d1 = dist(t, t.roll(1, 0)), dist(none, t), dist(l2, t)
    return pd.DataFrame({
        "lớp": np.arange(1, t.shape[1] + 1), "chuẩn_teacher": t.norm(dim=-1).mean(0).cpu(),
        "2_câu_khác_nhau": base.cpu(), "L2_chưa_adapter": d0.cpu(), "L2_có_adapter": d1.cpu(),
        "lệch_chưa": (d0 / base).cpu(), "lệch_có": (d1 / base).cpu(), "giảm_%": (100 * (1 - d1 / d0)).cpu(),
        "cos_chưa": cos(none).cpu(), "cos_có": cos(l2).cpu()})


def teacher_rows(t_logits, none_logits, l2_logits):
    """Một dòng mỗi câu dev, không kèm nội dung câu."""
    p = t_logits.softmax(-1)
    top = p.topk(2, -1).values

    def kl(s):
        return F.kl_div(s.log_softmax(-1), p, reduction="none").sum(-1).cpu()
    return pd.DataFrame({
        "teacher": [run.EMO[i] for i in p.argmax(-1).tolist()], "chắc": top[:, 0].cpu(),
        "cách_nhãn_nhì": (top[:, 0] - top[:, 1]).cpu(), "entropy": torch.special.entr(p).sum(-1).cpu(),
        "giống_chưa": run.same(none_logits, t_logits), "giống_có": run.same(l2_logits, t_logits),
        "KL_chưa": kl(none_logits), "KL_có": kl(l2_logits)})


def summarize(g):
    r = g.agg(số_câu=("chắc", "size"), chắc_tb=("chắc", "mean"), entropy_tb=("entropy", "mean"),
              giống_chưa=("giống_chưa", "mean"), giống_có=("giống_có", "mean"),
              KL_chưa=("KL_chưa", "mean"), KL_có=("KL_có", "mean")).reset_index()
    r.insert(2, "%_câu", 100 * r["số_câu"] / r["số_câu"].sum())
    r[["giống_chưa", "giống_có"]] *= 100
    return r


def confidence_tables(rows):
    lab = [f"{a:g}-{b:g}" for a, b in zip(BINS, BINS[1:])]
    rows = rows.assign(mức_chắc=pd.cut(rows["chắc"].clip(upper=1), BINS, labels=lab, include_lowest=True))
    return summarize(rows.groupby("mức_chắc", observed=False)), summarize(rows.groupby("teacher"))


def save_text(path, text):
    run.write_atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def save_csv(path, df):
    save_text(path, df.to_csv(index=False))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--smoke"]):
        raise SystemExit(f"cờ lạ: {argv}")
    smoke = bool(argv)
    cfg = run.smoke_cfg() if smoke else run.Cfg()
    out = run.OUT / ("probe_smoke" if smoke else "probe")
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout, sys.stderr = run.Tee(sys.stdout, out / "run.log"), run.Tee(sys.stderr, out / "run.log")
    run.log("bắt đầu probe, chế độ", cfg.mode)

    run.ensure_deps()
    device = run.pick_device(need_gpu=not smoke)
    D = run.load_data(run.OUT)
    run.check_audit(D)                                 # train/dev phải giống hệt lần chạy cũ
    D = run.cut(D, smoke)
    del D["test"], D["groups"], D["raw"], D["vsmec"]["test"]      # từ đây không còn test
    commits = run.hf_commits()
    from transformers import AutoModel
    tk = run.load_tokenizer(commits[run.TRUNK])
    trunk = run.retry(lambda: AutoModel.from_pretrained(run.TRUNK, add_pooling_layer=False,
                                                        revision=commits[run.TRUNK]), "ViSoBERT")
    lab = run.Lab(trunk.float(), tk.pad_token_id, device)

    def enc(texts):
        return [tk(str(t), truncation=True, max_length=cfg.maxlen)["input_ids"] for t in texts]
    x = {s: {c: enc(D[s][c]) for c in ("dialect", "standard")} for s in ("train", "dev")}
    vs = {s: (enc(t), y) for s, (t, y) in D["vsmec"].items()}

    emo, f_emo = run.train_task(lab, cfg, "cảm xúc", *vs["train"], *vs["val"], 7)
    run.write_atomic(out / "emo.pt", lambda p: torch.save({k: v.cpu() for k, v in emo.state_dict().items()}, p))
    tc = {s: {"cls": lab.infer(x[s]["standard"]), "emo": lab.infer(x[s]["standard"], task=emo)} for s in x}
    W = run.World(lab, cfg, x, {"dev": [run.norm(t) for t in D["dev"]["standard"]]}, emo, None, tc)
    before = run.dev_score(W, None)
    run.log("dev chưa gắn adapter:", before)

    d, best, hist = run.train_dial(W, "L2", LR, 0.0, SEED, cfg.ep_final)
    run.write_atomic(out / "L2_seed0.pt", lambda p: torch.save({k: v.cpu() for k, v in d.state_dict().items()}, p))
    run.log(f"L2 seed {SEED} lr={LR:g}: dev {best:.2f}")
    for ep, h in enumerate(hist):
        print(f"      epoch {ep}: {h}", flush=True)
    save_text(out / "info.json", json.dumps(dict(
        mode=cfg.mode, lr=LR, seed=SEED, epochs=cfg.ep_final, emo_val_f1=f_emo, dev_before=before, dev_best=best,
        dev_hist=hist, data_sha256=D["sha"], hf_commits=commits, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if lab.amp else None), ensure_ascii=False, indent=1))

    # ---------------- đo trên dev
    q, s = x["dev"]["dialect"], x["dev"]["standard"]
    tap = Tap(lab)
    ht, h0, h1 = tap.states(s), tap.states(q), tap.states(q, d)
    tap.close()
    after = run.dev_score(W, d)
    last = run.l2_loss(h1["CLS"][:, -1], ht["CLS"][:, -1]).item()
    if abs(last - after["l2"]) > 0.01 * after["l2"]:   # lớp cuối phải khớp L2 lúc train
        raise RuntimeError(f"đo từng lớp sai: lớp cuối {last}, dev_score {after['l2']}")
    text = [f"Dev: {len(q)} cặp câu | L2 seed {SEED}, lr {LR:g}, {cfg.ep_final} epoch | điểm dev {best:.2f}"]
    for i, name in enumerate(ht):
        t = layer_table(ht[name], h0[name], h1[name])
        save_csv(out / f"layers_{('cls', 'mean')[i]}.csv", t)
        text.append(f"\n## 1. Độ lệch từng lớp, vector {name}\n" + t.to_string(index=False, float_format="%.3f"))
    text.append("lệch = L2 dialect-chuẩn / khoảng cách giữa 2 câu chuẩn khác nhau. 0 là trùng, 1 là như hai câu khác hẳn.")

    rows = teacher_rows(tc["dev"]["emo"], lab.infer(q, None, emo), lab.infer(q, d, emo))
    by_conf, by_label = confidence_tables(rows)
    save_csv(out / "teacher_dev_rows.csv", rows)
    save_csv(out / "teacher_by_conf.csv", by_conf)
    save_csv(out / "teacher_by_label.csv", by_label)
    qs = rows["chắc"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    text += ["\n## 2. Độ chắc của teacher cảm xúc trên câu chuẩn (xác suất cao nhất)",
             "phân vị: " + ", ".join(f"{int(100 * k)}% = {v:.3f}" for k, v in qs.items()),
             by_conf.to_string(index=False, float_format="%.3f"),
             "\nTheo nhãn teacher đoán:", by_label.to_string(index=False, float_format="%.3f"),
             "giống_* = % student đoán giống teacher; KL_* = KL(teacher || student). chưa/có = chưa/có adapter L2.",
             "Dev không có nhãn cảm xúc thật, nên bảng này cho biết teacher CHẮC tới đâu, không cho biết nó ĐÚNG tới đâu."]
    save_text(out / "tables.txt", "\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    run.log("XONG. Kết quả ở", out)


if __name__ == "__main__":
    main()
