"""
p5_experiments.py : configs.py 의 실험 E0~E8 을 차례로 돌려서 표/그래프로 정리

  실험마다 : p3 run_config (사람 단위 교차검증 -> 최종 학습) -> p4 테스트 평가
  비교·선택 기준 = 교차검증 macro F1 (테스트 점수로 모델을 고르면 테스트가 '검증'이 되어버림)
  테스트 점수는 마지막에 확인용으로 같이 적음

  결과
    results/experiments.md  : 보고서 실험 표 (입력, 파라미터, train acc, CV F1 평균±표준편차, test acc/F1)
    results/experiments.csv : 같은 내용 + 클래스별 F1
    results/experiments.png : 실험별 CV F1 / test F1 막대그래프
    results/<실험>/         : cv_confusion.png, confusion_test.png, report_test.txt, curve.png, model.txt
  유튜브·AI 데이터가 아직 없으면 E7, E8 은 건너뜀

실행 : python scripts/p5_experiments.py
       python scripts/p5_experiments.py --only E0_baseline,E5_cnn
"""
import sys, csv, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULT_DIR, CLASSES, list_clips, prf
from configs import chain
from p3_train import run_config, load_checkpoint
from p4_evaluate import evaluate, write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = [s for s in a.only.split(",") if s]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg, desc in chain():
        if only and name not in only:
            continue
        if any(not list_clips(s) for s in cfg["sources"]):
            print(f"[{name}] 건너뜀: {cfg['sources']} 중 데이터가 없는 출처가 있음")
            continue
        print(f"\n===== {name} : {desc}")
        r = {"exp": name, "change": desc, **run_config(name, cfg)}
        model, _ = load_checkpoint(name)
        cm, preds = evaluate(model, cfg)
        if cm is not None:
            write_report(cm, preds, RESULT_DIR / name, name)
            _, _, f1, mf1 = prf(cm)
            r.update({"test_acc": float(np.trace(cm) / cm.sum()), "test_f1": float(mf1),
                      **{f"test_f1_{c}": float(f1[i]) for i, c in enumerate(CLASSES)}})
        rows.append(r)
        print(f"  => CV F1 {r['cv_f1']:.2f} ± {r['cv_f1_std']:.2f} | test acc {r.get('test_acc', float('nan')):.2f} "
              f"F1 {r.get('test_f1', float('nan')):.2f}")
    if not rows:
        return

    keys = [k for k in rows[0] if k != "cv_f1_folds"]
    with open(RESULT_DIR / "experiments.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    def g(r, k, fmt="{:.2f}"):
        return fmt.format(r[k]) if k in r else "-"
    md = ["| 실험 | 바꾼 것 | 입력 | 파라미터 | train acc | CV macro F1 | test acc | test macro F1 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['exp']} | {r['change']} | {r['input']} | {r['params']:,} | {g(r, 'train_acc')} | "
                  f"{r['cv_f1']:.2f} ± {r['cv_f1_std']:.2f} | {g(r, 'test_acc')} | {g(r, 'test_f1')} |")
    md += ["", "클래스별 F1 (CV / test)", "", "| 실험 | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for r in rows:
        md.append(f"| {r['exp']} | " + " | ".join(f"{r[f'cv_f1_{c}']:.2f} / {g(r, f'test_f1_{c}')}" for c in CLASSES) + " |")
    best = max(rows, key=lambda r: r["cv_f1"])
    md += ["", f"분할 1개 기준 CV 최고: {best['exp']} (CV F1 {best['cv_f1']:.2f}). "
               f"데이터가 적어 분할에 따라 흔들리므로 최종 선택은 p8_robust_cv.py (분할 3가지 반복) 결과로 한다 "
               f"-> results/robust_cv.md"]
    (RESULT_DIR / "experiments.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(1.2 * len(rows) + 2, 3.8))
    ax.bar(x - 0.2, [r["cv_f1"] for r in rows], 0.4, yerr=[r["cv_f1_std"] for r in rows], capsize=3,
           label="CV macro F1 (person K-fold)", color="#4C78A8")
    ax.bar(x + 0.2, [r.get("test_f1", 0) for r in rows], 0.4, label="test macro F1", color="#F58518")
    ax.set_xticks(x); ax.set_xticklabels([r["exp"].replace("_", "\n", 1) for r in rows], fontsize=8)
    ax.set_ylim(0, 1.1); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(RESULT_DIR / "experiments.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
