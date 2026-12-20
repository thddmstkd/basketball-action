"""
p3_train.py : 모델 학습

  ActionMLP : 교수님 베이스라인 그대로 (Flatten -> 128 -> 64 -> 클래스 수). num_classes 를 4로 맞춤
  ActionCNN : 시간축 1D CNN. MLP는 30프레임을 한 줄로 펴서 '시간 순서'를 따로 보지 않음
              -> 인접 프레임 5개씩 보는 필터로 '팔이 올라가는 중', '무릎이 펴지는 중' 같은 움직임을 잡게 함
              입력 (B, 30, F) -> Conv1d(F,64,k=5) -> ReLU -> Conv1d(64,64,k=5) -> ReLU
                              -> 시간축 평균 -> Dropout 0.3 -> Linear(64, 4)

  학습 : Adam(lr 1e-3), CrossEntropy, batch 16, 최대 60 epoch
  순서 : 1) 사람 단위 K-fold 교차검증 -> fold마다 검증 F1이 가장 좋은 epoch, 클립 단위 검증 예측을 모음
         2) 교차검증 점수(평균 ± 표준편차)와 혼동 행렬 = 실험 비교 기준 (테스트로 고르지 않기 위해)
         3) 학습 사람 전부로 다시 학습 (epoch 수 = fold들의 best epoch 중앙값) -> 최종 checkpoint

실행 : python scripts/p3_train.py --config E7_extra
       -> checkpoints/<config>.pth, results/<config>/cv_confusion.png, curve.png, model.txt
"""
import sys, argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, SEQ_LEN, CKPT_DIR, RESULT_DIR, confusion, prf, plot_confusion
from configs import CONFIGS, FINAL


class ActionMLP(nn.Module):
    def __init__(self, input_size=SEQ_LEN * 99, num_classes=len(CLASSES)):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    def __init__(self, n_feat, num_classes=len(CLASSES), hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hidden, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))  # (B, hidden, T)
        return self.head(h.mean(dim=2))


def make_model(cfg, n_feat):
    if cfg["model"] == "cnn":
        return ActionCNN(n_feat)
    return ActionMLP(input_size=SEQ_LEN * n_feat)


def train(cfg, data, seed=0, verbose=True):
    """data = (Xtr, ytr, Xva, yva). return model(best), history, best"""
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ytr, Xva, yva = data
    model = make_model(cfg, Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    has_val = Xva is not None and len(Xva) > 0
    Xva_t = torch.tensor(Xva) if has_val else None
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state = [], None, None
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tl, tc = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            out = model(Xtr_t[idx]); loss = lossf(out, ytr_t[idx])
            loss.backward(); opt.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == ytr_t[idx]).sum().item()
        model.eval()
        if has_val:
            with torch.no_grad():
                vo = model(Xva_t)
                vl = lossf(vo, torch.tensor(yva)).item()
                vp = vo.argmax(1).numpy()
            vacc = float((vp == yva).mean()); vf1 = prf(confusion(yva, vp))[3]
        else:                                   # 최종 학습: 검증 없이 정해진 epoch까지
            vl, vacc, vf1 = 0.0, float("nan"), float(ep)
        h = {"epoch": ep + 1, "train_loss": tl / len(Xtr), "train_acc": tc / len(Xtr),
             "val_loss": vl, "val_acc": vacc, "val_f1": vf1}
        hist.append(h)
        if best is None or (vf1, -vl) > (best["val_f1"], -best["val_loss"]):
            best = h; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and has_val and (ep + 1) % 10 == 0:
            print(f"  ep {ep + 1:3d} | train loss {h['train_loss']:.3f} acc {h['train_acc']:.2f} "
                  f"| val loss {vl:.3f} acc {vacc:.2f} F1 {vf1:.2f}")
    model.load_state_dict(best_state)
    model.eval()
    return model, hist, best


def predict_clip(model, cfg, path):
    """클립 하나 -> 클래스 확률. 클립에서 나온 입력(window 여러 개 또는 1개)의 softmax 평균 (교수님 p4_predict 방식)"""
    from common import load_clip, clip_to_samples
    d = load_clip(path)
    X = clip_to_samples(d["world"], d["image"], cfg)
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), dim=1).mean(0).numpy()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def run_config(name, cfg, verbose=True):
    """교차검증 -> 최종 학습 -> 저장. return 요약 dict"""
    from p2_create_dataset import build, gather, person_folds
    folds = person_folds(gather(cfg["sources"]))
    if len(folds) < 2:
        raise RuntimeError("교차검증하려면 학습용 사람이 2명 이상 필요합니다.")
    out = RESULT_DIR / name; out.mkdir(parents=True, exist_ok=True)
    yt, yp, fold_f1, epochs, hist0, rows = [], [], [], [], None, []
    for f in range(len(folds)):
        Xtr, ytr, Xva, yva, info = build(cfg, fold=f)
        model, hist, best = train(cfg, (Xtr, ytr, Xva, yva), seed=f, verbose=False)
        epochs.append(best["epoch"]); hist0 = hist0 or hist
        ft, fp = [], []
        for path, label in info["val_clips"]:              # 클립 단위 검증 (테스트와 같은 방식)
            pr = predict_clip(model, cfg, Path(path))
            ft.append(label); fp.append(int(pr.argmax()))
            rows.append({"fold": f, "clip": Path(path).parent.name + "/" + Path(path).stem,
                         "true": CLASSES[label], "pred": CLASSES[int(pr.argmax())], "conf": float(pr.max())})
        yt += ft; yp += fp
        fold_f1.append(prf(confusion(ft, fp))[3])
        if verbose:
            print(f"  fold {f} (검증 {', '.join(p.split(':')[1] for p in info['val_people'])}): "
                  f"클립 {len(ft)}개 F1 {fold_f1[-1]:.2f}, best epoch {best['epoch']}, train acc {hist[best['epoch'] - 1]['train_acc']:.2f}")
    cm = confusion(yt, yp)
    plot_confusion(cm, out / "cv_confusion.png", f"{name} (CV)")
    plot_curve(hist0, out / "curve.png")
    # 최종 모델: 학습 사람 전부, epoch = 중앙값
    final_cfg = {**cfg, "epochs": int(np.median(epochs))}
    Xtr, ytr, _, _, info = build(cfg, fold=None)
    model, hist, best = train(final_cfg, (Xtr, ytr, None, None), seed=0, verbose=False)
    save_checkpoint(model, cfg, name, Xtr.shape[2], {"epochs": final_cfg["epochs"]})
    (out / "model.txt").write_text(
        f"{model}\n\n입력 텐서: (batch, {SEQ_LEN}, {Xtr.shape[2]})\n파라미터 수: {n_params(model):,}\n"
        f"최종 학습 epoch: {final_cfg['epochs']} (fold best epoch {epochs})\n"
        f"학습 샘플 {len(Xtr)}개 / 클립 {info['n_train_clips']}개 {info['train_clips_per_class']}\n", encoding="utf-8")
    import csv
    with open(out / "cv_predictions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    _, _, f1c, mf1 = prf(cm)
    return {"cv_acc": float(np.trace(cm) / cm.sum()), "cv_f1": float(mf1), "cv_f1_std": float(np.std(fold_f1)),
            "cv_f1_folds": fold_f1, "epochs": final_cfg["epochs"], "n_train": len(Xtr),
            "train_acc": hist[-1]["train_acc"], "input": f"{SEQ_LEN}x{Xtr.shape[2]}", "params": n_params(model),
            **{f"cv_f1_{c}": float(f1c[i]) for i, c in enumerate(CLASSES)}}


def save_checkpoint(model, cfg, name, n_feat, best):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    path = CKPT_DIR / f"{name}.pth"
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "n_feat": n_feat,
                "classes": CLASSES, "best": best}, path)
    return path


def load_checkpoint(name):
    ck = torch.load(CKPT_DIR / f"{name}.pth", map_location="cpu", weights_only=False)
    model = make_model(ck["cfg"], ck["n_feat"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck["cfg"]


def plot_curve(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train"); ax[1].plot(ep, [h["val_acc"] for h in hist], label="val")
    ax[1].set_title("accuracy"); ax[1].set_ylim(0, 1.05); ax[1].legend()
    for a in ax: a.set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=FINAL)
    a = ap.parse_args()
    r = run_config(a.config, CONFIGS[a.config])
    print(f"[{a.config}] 입력 {r['input']}, 파라미터 {r['params']:,}개 | 교차검증 acc {r['cv_acc']:.3f}, "
          f"macro F1 {r['cv_f1']:.3f} (fold 표준편차 {r['cv_f1_std']:.3f}) | 최종 학습 {r['epochs']} epoch")
    print(f"-> checkpoints/{a.config}.pth, results/{a.config}/")


if __name__ == "__main__":
    main()
