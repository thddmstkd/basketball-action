"""
p4_evaluate.py : 테스트 영상(data/keypoints/test)으로 평가 -> 혼동 행렬, 클래스별 P/R/F1, 틀린 클립 목록

  클립 하나의 예측 = 그 클립에서 나온 입력(window 여러 개 또는 1개)의 softmax 평균 (교수님 p4_predict 와 같은 방식)
  결과 : results/<config>/confusion_test.png, report_test.txt, predictions_test.csv
         report 에는 각도별 정확도, hard(틀리기 쉬운) 클립 정확도도 같이 나옴 -> 실패 분석에 사용

실행 : python scripts/p4_evaluate.py --config E7_extra
       python scripts/p4_evaluate.py --config E7_extra --file data/keypoints/test/layup/t01_side_1.npz   (클립 하나만)
"""
import sys, csv, argparse
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, CLASS_KO, RESULT_DIR, ANGLES, list_clips, parse_name, load_clip,
                    clip_to_samples, confusion, prf, plot_confusion)
from configs import FINAL
from p3_train import load_checkpoint, predict_clip


def window_agreement(model, cfg, path, true_idx):
    """window 방식일 때: 클립 안의 window 중 정답으로 예측한 비율 (동작이 잘린 window가 틀리는지 진단, 실험 3)"""
    d = load_clip(path)
    X = clip_to_samples(d["world"], d["image"], cfg)
    with torch.no_grad():
        p = model(torch.tensor(X)).argmax(1).numpy()
    return float((p == true_idx).mean()), len(p)


def evaluate(model, cfg, source="test"):
    rows = []
    for p, y in list_clips(source):
        prob = predict_clip(model, cfg, p)
        info = parse_name(p)
        agree, n_win = window_agreement(model, cfg, p, y)
        rows.append({"clip": f"{CLASSES[y]}/{p.stem}", "true": CLASSES[y], "pred": CLASSES[int(prob.argmax())],
                     "conf": float(prob.max()), "angle": info["angle"], "person": info["person"],
                     "hard": info["hard"], "n_windows": n_win, "window_agree": agree, **{f"p_{c}": float(prob[i]) for i, c in enumerate(CLASSES)}})
    if not rows:
        return None, rows
    yt = [CLASSES.index(r["true"]) for r in rows]; yp = [CLASSES.index(r["pred"]) for r in rows]
    return confusion(yt, yp), rows


def write_report(cm, rows, out, name):
    out.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, out / "confusion_test.png", name)
    prec, rec, f1, mf1 = prf(cm)
    acc = np.trace(cm) / cm.sum()
    L = [f"[{name}] 테스트 클립 {cm.sum()}개 | 정확도 {acc:.3f} | macro F1 {mf1:.3f}", "",
         f"{'class':12s} precision recall  f1   (n)"]
    for i, c in enumerate(CLASSES):
        L.append(f"{c:12s} {prec[i]:9.2f} {rec[i]:6.2f} {f1[i]:5.2f}  ({cm[i].sum()})")
    L += ["", "각도별 정확도:"]
    for a in ANGLES + ["unk"]:
        r = [x for x in rows if x["angle"] == a]
        if r:
            L.append(f"  {a:6s} {np.mean([x['true'] == x['pred'] for x in r]):.2f}  ({len(r)}개)")
    L += ["", "사람별 정확도 (다른 사람에게서 어디서 틀리는지):"]
    for person in sorted({x["person"] for x in rows}):
        r = [x for x in rows if x["person"] == person]
        L.append(f"  {person:6s} {np.mean([x['true'] == x['pred'] for x in r]):.2f}  ({len(r)}개)")
    if any(x["n_windows"] > 1 for x in rows):
        L.append(f"\nwindow 단위로 정답을 맞힌 비율 평균: {np.mean([x['window_agree'] for x in rows]):.2f} "
                 f"(클립 단위 정확도 {acc:.2f}) -> 낮으면 동작이 잘린 window가 틀린다는 뜻")
    for flag, label in [(False, "일반"), (True, "hard")]:
        r = [x for x in rows if x["hard"] == flag]
        if r:
            L.append(f"{label} 클립 정확도 {np.mean([x['true'] == x['pred'] for x in r]):.2f} ({len(r)}개)")
    # 가장 많이 헷갈린 쌍
    off = cm.copy(); np.fill_diagonal(off, 0)
    if off.sum():
        i, j = np.unravel_index(off.argmax(), off.shape)
        L.append(f"\n가장 많이 헷갈린 쌍: {CLASS_KO[CLASSES[i]]} -> {CLASS_KO[CLASSES[j]]} ({off[i, j]}개), "
                 f"반대 방향 {off[j, i]}개")
    L += ["", "틀린 클립 (다시 보고 원인 적기):"]
    for x in rows:
        if x["true"] != x["pred"]:
            L.append(f"  {x['clip']:30s} 정답 {x['true']:10s} 예측 {x['pred']:10s} 확신도 {x['conf']:.2f}")
    txt = "\n".join(L)
    (out / "report_test.txt").write_text(txt, encoding="utf-8")
    with open(out / "predictions_test.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=FINAL)
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    model, cfg = load_checkpoint(a.config)
    if a.file:
        prob = predict_clip(model, cfg, Path(a.file))
        for c, p in zip(CLASSES, prob):
            print(f"  {c:12s} {p:.3f}")
        print("예측:", CLASSES[int(prob.argmax())])
        return
    cm, rows = evaluate(model, cfg)
    if cm is None:
        print("data/keypoints/test 에 클립이 없습니다."); return
    print(write_report(cm, rows, RESULT_DIR / a.config, a.config))


if __name__ == "__main__":
    main()
