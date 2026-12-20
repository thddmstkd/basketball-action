"""
p1_2_post_processing.py : 과제3에서 실험으로 정한 키포인트 보정을 그대로 가져옴

  1) Hampel filter (k=5, n=8, 최소 5cm) : 크게 튀는 값(glitch)만 주변 median으로 교체
  2) Savitzky-Golay (window 7, order 2)   : 프레임 간 떨림(jitter) 제거
  (높이 보정·뼈 길이 고정은 분류에 필요 없어서 뺌. world 좌표는 이미 골반 기준이라 바닥 높이가 의미 없음)

이 파일은 p2_create_dataset.py 에서 cfg["smooth"]=True 일 때 불려서 클립마다 적용됨 (실험 3)
따로 실행하면 data/keypoints 안의 클립 하나에 보정 전/후 떨림을 출력해서 확인 가능
  python scripts/p1_2_post_processing.py
"""
import sys
from pathlib import Path
import numpy as np

HAMPEL_K, HAMPEL_N, HAMPEL_MIN = 5, 8, 0.05
SG_WINDOW, SG_ORDER = 7, 2


def savgol(x, window, polyorder):
    """scipy savgol_filter(mode='interp', axis=0)와 같은 결과 (이 PC는 scipy.signal DLL이 막혀서 numpy로 구현)"""
    x = np.asarray(x, dtype=np.float64); T = x.shape[0]; h = window // 2
    t = np.arange(-h, h + 1)
    pinv = np.linalg.pinv(np.vander(t, polyorder + 1, increasing=True))
    out = np.empty_like(x)
    win = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)
    out[h:T - h] = np.tensordot(win, pinv[0], axes=([-1], [0]))
    for sl, idx in ((slice(0, window), np.arange(0, h)), (slice(T - window, T), np.arange(T - h, T))):
        c = np.tensordot(pinv, x[sl], axes=([1], [0]))
        V = np.vander(idx - (sl.start + h), polyorder + 1, increasing=True)
        out[idx] = np.tensordot(V, c, axes=([1], [0]))
    return out


def median_time(x, k):
    h = k // 2
    pad = np.concatenate([np.repeat(x[:1], h, 0), x, np.repeat(x[-1:], h, 0)], 0)
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=0), axis=-1)


def remove_outliers(seq, k=HAMPEL_K, n_sigma=HAMPEL_N, min_dev=HAMPEL_MIN):
    med = median_time(seq, k)
    dev = np.linalg.norm(seq - med, axis=-1)
    thr = np.maximum(n_sigma * 1.4826 * np.median(dev, axis=0, keepdims=True), min_dev)
    out = seq.copy()
    out[dev > thr] = med[dev > thr]
    return out


def refine(world):
    """(T,33,3) -> Hampel -> Savitzky-Golay"""
    seq = remove_outliers(world)
    if len(seq) >= SG_WINDOW:
        seq = savgol(seq, SG_WINDOW, SG_ORDER)
    return seq


def jitter(seq):
    """관절 가속도 평균 (mm/frame^2) : 과제3과 같은 지표"""
    return float(np.linalg.norm(np.diff(seq, 2, axis=0), axis=-1).mean() * 1000)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import KP_DIR, load_clip
    for p in sorted(KP_DIR.rglob("*.npz"))[:10]:
        w = load_clip(p)["world"]
        print(f"{p.parent.parent.name}/{p.parent.name}/{p.stem}: jitter {jitter(w):.1f} -> {jitter(refine(w)):.1f}")
