"""
p7_analysis.py : 보고서용 데이터 분석과 실패 분석 그림

  results/analysis/
    dataset_stats.md      : 출처 x 클래스 클립 수, 각도별 수, 사람 수, 평균 길이, 검출률·사람 크기  (데이터셋 25점)
    hip_world_vs_image.png: 클래스별 골반 높이 변화. world 좌표 vs 영상 좌표                    (실험 4 진단)
    jitter_by_source.png  : 출처별 키포인트 떨림(과제3 지표)                                   (실험 1 진단)
  results/<config>/failures/<클립>.png : 틀린 테스트 클립의 스켈레톤 6장면 + 확률 막대,
                                         옆에 '예측한 클래스'의 정상 학습 클립 6장면 (왜 헷갈렸는지 비교)
  results/<config>/angle_person.png    : 각도별·사람별 테스트 정확도

실행 : python scripts/p7_analysis.py --config E6_mirror   (p4 또는 p5 를 먼저 실행)
"""
import sys, csv, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, ANGLES, KP_DIR, DATA, RESULT_DIR, list_clips, parse_name, load_clip, resample)
from configs import FINAL
from p1_2_post_processing import jitter

EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
SOURCES = ["train", "extra", "test", "youtube", "ai"]


def dataset_stats(out):
    L = ["## 클립 수 (출처 x 클래스)", "", "| 출처 | " + " | ".join(CLASSES) + " | 합계 | 사람 수 | 평균 길이(프레임) |",
         "|---" * (len(CLASSES) + 4) + "|"]
    for s in SOURCES:
        clips = list_clips(s)
        if not clips:
            continue
        cnt = [sum(1 for _, y in clips if y == i) for i in range(len(CLASSES))]
        people = {parse_name(p)["person"] for p, _ in clips}
        lens = [len(load_clip(p)["world"]) for p, _ in clips]
        L.append(f"| {s} | " + " | ".join(map(str, cnt)) + f" | {sum(cnt)} | {len(people)} | {np.mean(lens):.0f} |")
    L += ["", "## 각도별 클립 수 (train / test)", "", "| 각도 | train | test |", "|---|---|---|"]
    for a in ANGLES + ["unk"]:
        n = [sum(1 for p, _ in list_clips(s) if parse_name(p)["angle"] == a) for s in ("train", "test")]
        if sum(n):
            L.append(f"| {a} | {n[0]} | {n[1]} |")
    q = DATA / "quality_report.csv"
    if q.exists():
        rows = list(csv.DictReader(open(q, encoding="utf-8-sig")))
        L += ["", "## 촬영 품질 (p1 품질 리포트)", "", "| 출처 | 클립 | 검출률 평균 | 사람 크기 평균 | 다시 찍을 기준 미달 |",
              "|---|---|---|---|---|"]
        for s in SOURCES:
            r = [x for x in rows if x["source"] == s]
            if r:
                det = np.array([float(x["det_ratio"]) for x in r]); size = np.array([float(x["body_height"]) for x in r])
                L.append(f"| {s} | {len(r)} | {det.mean():.0%} | {size.mean():.0%} | {int(((det < .8) | (size < .3)).sum())} |")
    (out / "dataset_stats.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def hip_plot(out):
    """world 좌표의 골반 높이는 항상 0 근처 (골반이 원점) -> 점프가 안 보임. 영상 좌표로 보면 보임"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    for ci, c in enumerate(CLASSES):
        W, I = [], []
        for p, y in list_clips("train"):
            if y != ci:
                continue
            d = load_clip(p)
            hip_w = (d["world"][:, 23, 1] + d["world"][:, 24, 1]) / 2
            W.append(resample(hip_w - hip_w[0]))
            if d["image"] is not None:
                im = d["image"]
                hip = (im[:, 23, 1] + im[:, 24, 1]) / 2
                size = np.median(np.abs(((im[:, 11, 1] + im[:, 12, 1]) / 2) - ((im[:, 27, 1] + im[:, 28, 1]) / 2))) + 1e-6
                I.append(resample(-(hip - hip[0]) / size))
        if W:
            ax[0].plot(np.mean(W, 0), label=c)
        if I:
            ax[1].plot(np.mean(I, 0), label=c)
    ax[0].set_title("world coords: hip height (m)"); ax[1].set_title("image coords: hip rise / body size")
    for a in ax:
        a.set_xlabel("time (resampled to 30)"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "hip_world_vs_image.png", dpi=140); plt.close(fig)


def jitter_plot(out):
    data, names = [], []
    for s in SOURCES:
        j = [jitter(load_clip(p)["world"]) for p, _ in list_clips(s)]
        if j:
            data.append(j); names.append(f"{s}\n(n={len(j)})")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.boxplot(data); ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names)
    ax.set_ylabel("jitter (mm/frame^2)"); ax.set_title("keypoint jitter by source")
    fig.tight_layout(); fig.savefig(out / "jitter_by_source.png", dpi=140); plt.close(fig)


def draw_strip(axs, npz, title):
    d = load_clip(npz)
    im = d["image"] if d["image"] is not None else None
    T = len(d["world"])
    if im is not None:                       # 클립 전체에서 사람이 움직인 범위로 확대
        body = im[:, 11:29, :2].reshape(-1, 2)
        lo, hi = body.min(0), body.max(0); pad = (hi - lo).max() * 0.15 + 1e-3
        half = (hi - lo).max() / 2 + pad; ctr = (lo + hi) / 2
    for k, t in enumerate(np.linspace(0, T - 1, len(axs)).astype(int)):
        a = axs[k]; a.set_xticks([]); a.set_yticks([])
        if im is None:
            continue
        p = im[t]
        for u, v in EDGES:
            a.plot([p[u, 0], p[v, 0]], [p[u, 1], p[v, 1]], "k-", lw=2)
        a.plot(p[[15, 16], 0], p[[15, 16], 1], "ro", ms=4)            # 손목 빨강
        a.plot(p[[27, 28], 0], p[[27, 28], 1], "bo", ms=4)            # 발목 파랑
        a.set_xlim(ctr[0] - half, ctr[0] + half); a.set_ylim(ctr[1] + half, ctr[1] - half); a.set_aspect("equal")
        a.set_title(f"t={t}", fontsize=7)
    axs[0].set_ylabel(title, fontsize=8)


def failures(config):
    pred_csv = RESULT_DIR / config / "predictions_test.csv"
    if not pred_csv.exists():
        print("predictions_test.csv 가 없습니다. p4_evaluate.py 를 먼저 실행하세요."); return
    rows = list(csv.DictReader(open(pred_csv, encoding="utf-8-sig")))
    out = RESULT_DIR / config / "failures"; out.mkdir(parents=True, exist_ok=True)
    train = list_clips("train")
    for r in rows:
        if r["true"] == r["pred"]:
            continue
        cls, stem = r["clip"].split("/")
        npz = KP_DIR / "test" / cls / f"{stem}.npz"
        ref = next((p for p, y in train if CLASSES[y] == r["pred"]), None)
        fig = plt.figure(figsize=(13, 4.6 if ref else 2.6))
        gs = fig.add_gridspec(2 if ref else 1, 7)
        axs = [fig.add_subplot(gs[0, i]) for i in range(6)]
        draw_strip(axs, npz, f"TEST {stem}\ntrue={r['true']}")
        if ref:
            axs2 = [fig.add_subplot(gs[1, i]) for i in range(6)]
            draw_strip(axs2, ref, f"TRAIN {ref.stem}\n= {r['pred']}")
        ab = fig.add_subplot(gs[:, 6])
        probs = [float(r[f"p_{c}"]) for c in CLASSES]
        ab.barh(CLASSES, probs, color=["#E45756" if c == r["pred"] else "#9ecae1" for c in CLASSES])
        ab.set_xlim(0, 1); ab.invert_yaxis(); ab.set_title("prob", fontsize=8); ab.tick_params(labelsize=7)
        fig.suptitle(f"wrong: {r['true']} -> {r['pred']} ({float(r['conf']):.0%})  angle={r['angle']}", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"{stem}.png", dpi=120); plt.close(fig)
        print("실패 그림:", out / f"{stem}.png")
    # 각도별 / 사람별 정확도
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, key in zip(ax, ["angle", "person"]):
        ks = sorted({x[key] for x in rows})
        acc = [np.mean([x["true"] == x["pred"] for x in rows if x[key] == k]) for k in ks]
        a.bar(ks, acc, color="#4C78A8"); a.set_ylim(0, 1.05); a.set_title(f"test accuracy by {key}")
        for i, v in enumerate(acc):
            a.text(i, v + .02, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(RESULT_DIR / config / "angle_person.png", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=FINAL)
    a = ap.parse_args()
    out = RESULT_DIR / "analysis"; out.mkdir(parents=True, exist_ok=True)
    dataset_stats(out); hip_plot(out); jitter_plot(out)
    failures(a.config)
    print(f"\n그림 저장: {out}, {RESULT_DIR / a.config}")


if __name__ == "__main__":
    main()
