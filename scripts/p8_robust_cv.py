"""데이터가 적어 fold 분할에 따라 CV 점수가 흔들리므로,
서로 다른 사람 fold 분할 3가지로 교차검증을 반복해 평균 ± 표준편차를 구한다.
결과: results/robust_cv.md  (최종 모델 선택 기준)

python scripts/p8_robust_cv.py                      # 기본: E0, E5, E6, E7, E8
python scripts/p8_robust_cv.py E4_traj E7_extra     # 원하는 실험만
"""
import sys
from pathlib import Path
import numpy as np
import p2_create_dataset as p2
from configs import CONFIGS
from p3_train import train, predict_clip
from common import confusion, prf, CLASSES

ROOT = Path(__file__).resolve().parents[1]
N_SPLITS = 3


def robust_cv(name, n_splits=N_SPLITS):
    cfg = CONFIGS[name]
    orig = p2.person_folds
    scores = []
    try:
        for s in range(n_splits):
            p2.person_folds = lambda clips, k=5, seed=0, s=s: orig(clips, k, s)
            folds = p2.person_folds(p2.gather(cfg["sources"]))
            yt, yp = [], []
            for f in range(len(folds)):
                Xtr, ytr, Xva, yva, info = p2.build(cfg, fold=f)
                m, _, _ = train(cfg, (Xtr, ytr, Xva, yva), seed=f + 10 * s, verbose=False)
                for path, lab in info["val_clips"]:
                    yt.append(lab); yp.append(int(predict_clip(m, cfg, Path(path)).argmax()))
            scores.append(prf(confusion(yt, yp))[3])
            print(f"  {name} split {s}: macro F1 {scores[-1]:.2f}", flush=True)
    finally:
        p2.person_folds = orig
    return scores


if __name__ == "__main__":
    names = sys.argv[1:] or ["E0_baseline", "E5_cnn", "E6_mirror", "E7_extra", "E8_arm"]
    md = ["| 실험 | 분할별 CV macro F1 | 평균 ± 표준편차 |", "|---|---|---|"]
    for n in names:
        sc = robust_cv(n)
        md.append(f"| {n} | {' / '.join(f'{x:.2f}' for x in sc)} | **{np.mean(sc):.2f} ± {np.std(sc):.2f}** |")
    md += ["", "최종 모델 = 평균이 가장 높고 흔들림이 작은 실험. 차이가 표준편차 안이면 '확실한 개선'으로 보지 않음."]
    out = ROOT / "results" / "robust_cv.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
