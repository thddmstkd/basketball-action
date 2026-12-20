"""
p2_create_dataset.py : 키포인트 클립 -> 학습/검증 데이터

교수님 p2_create_dataset.py 와 같은 점 : 영상(클립) 단위로 나눔, 30프레임 입력
바꾼 점
  - 검증은 '사람' 단위로 나눔. 같은 사람의 다른 클립이 학습에 있으면 그 사람의 습관을 외워서 점수가 부풀려짐
  - 사람 단위 K-fold 교차검증 : 동아리 학습용 사람들을 K묶음으로 나눠서 한 묶음씩 돌아가며 검증
    (검증 사람이 1명뿐이면 점수가 그 사람에 따라 크게 흔들림 -> 실험 비교는 K개 평균으로)
  - 테스트(data/keypoints/test)는 여기서 아예 안 읽음 -> 학습·검증·모델 선택에 절대 안 들어감
  - 유튜브/AI 클립은 항상 학습 쪽 (검증은 직접 찍은 영상으로만)

실행 : python scripts/p2_create_dataset.py --config E6_mirror     (fold 0 을 저장해서 모양 확인용)
"""
import sys, json, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, DATASET_DIR, list_clips, parse_name, load_clip, mirror, clip_to_samples
from configs import CONFIGS, FINAL

K_FOLDS = 5


def gather(sources):
    clips = []
    for s in sources:
        for p, y in list_clips(s):
            info = parse_name(p)
            info["person"] = f"{s}:{info['person']}"    # 출처가 다르면 다른 사람
            clips.append((p, y, info))
    return clips


def person_folds(clips, k=K_FOLDS, seed=0):
    """
    동아리(train) 사람들을 k묶음으로 (클래스 비율을 맞춘 사람 단위 K-fold)
    사람을 '주로 찍은 클래스'별로 줄 세운 뒤 0,1,2,..,k-1 순서로 돌려 담음
    -> 레이업처럼 개수가 적은 클래스가 한 묶음에 몰려서 학습에서 통째로 빠지는 일을 막음
    """
    rng = np.random.default_rng(seed)
    by_person = {}
    for p, y, info in clips:
        if info["person"].startswith(("train:", "extra:")):
            by_person.setdefault(info["person"], []).append(y)
    people = list(by_person)
    rng.shuffle(people)
    people.sort(key=lambda q: np.bincount(by_person[q]).argmax())
    k = min(k, len(people))
    folds = [[] for _ in range(k)]
    for i, q in enumerate(people):
        folds[i % k].append(q)
    return folds


def check_test_people(clips):
    """테스트 사람 이름이 학습 사람 이름과 같으면 경고 (같은 사람이면 독립성이 깨짐)"""
    train_p = {c[2]["person"].split(":")[1] for c in clips}
    test_p = {parse_name(p)["person"] for p, _ in list_clips("test")}
    same = train_p & test_p
    if same:
        print(f"[경고] 테스트와 학습에 같은 사람 이름이 있습니다: {sorted(same)}  (테스트는 다른 사람이어야 함)")


def to_arrays(clips, cfg, rng, train):
    X, y = [], []
    for p, label, _ in clips:
        d = load_clip(p)
        versions = [(d["world"], d["image"])]
        if train and cfg["mirror"]:
            versions.append(mirror(d["world"], d["image"]))
        for w, im in versions:
            s = clip_to_samples(w, im, cfg, rng, n_aug=cfg["n_aug"] if train else 0)
            X.append(s); y += [label] * len(s)
    return np.concatenate(X).astype(np.float32), np.array(y, dtype=np.int64)


def build(cfg, fold=0, k=K_FOLDS, seed=0):
    """
    fold = 정수 : 그 묶음 사람들을 검증으로 / fold = None : 검증 없이 전부 학습 (최종 모델)
    return Xtr, ytr, Xva, yva, info   (검증이 없으면 Xva, yva = None)
    """
    clips = gather(cfg["sources"])
    if not clips:
        raise RuntimeError("학습 클립이 없습니다. p1_extract_keypoints.py 를 먼저 실행하세요.")
    check_test_people(clips)
    val_people = set(person_folds(clips, k)[fold]) if fold is not None else set()
    tr = [c for c in clips if c[2]["person"] not in val_people]
    va = [c for c in clips if c[2]["person"] in val_people]
    rng = np.random.default_rng(seed)
    Xtr, ytr = to_arrays(tr, cfg, rng, train=True)
    Xva, yva = to_arrays(va, cfg, rng, train=False) if va else (None, None)
    info = {"val_people": sorted(val_people), "val_clips": [(str(c[0]), c[1]) for c in va],
            "n_train_clips": len(tr),
            "train_clips_per_class": {c: sum(1 for x in tr if x[1] == i) for i, c in enumerate(CLASSES)}}
    return Xtr, ytr, Xva, yva, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=FINAL)
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    Xtr, ytr, Xva, yva, info = build(cfg, fold=0)
    out = DATASET_DIR / a.config
    out.mkdir(parents=True, exist_ok=True)
    for k_, v in {"X_train": Xtr, "y_train": ytr, "X_val": Xva, "y_val": yva}.items():
        np.save(out / f"{k_}.npy", v)
    json.dump({c: i for i, c in enumerate(CLASSES)}, open(out / "labels.json", "w"), indent=2)
    clips = gather(cfg["sources"])
    print(f"[{a.config}] X_train {Xtr.shape}  X_val {Xva.shape}  (fold 0)")
    print("사람 묶음(fold):", person_folds(clips))
    print("학습 클립/클래스:", info["train_clips_per_class"])


if __name__ == "__main__":
    main()
