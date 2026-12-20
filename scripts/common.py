"""
common.py : 모든 스크립트가 같이 쓰는 설정과 함수

폴더 규칙 (README 참고)
  data/raw_videos/<source>/<class>/<파일>.mp4   원본 영상 (GitHub에 안 올림)
  data/keypoints/<source>/<class>/<파일>.npz    BlazePose 3D 키포인트 (GitHub에 올림)

  source
    train   : 동아리에서 찍은 학습용 사람들
    test    : 동아리에서 찍은 테스트용 사람들 (학습/검증에 절대 안 씀)
    youtube : 유튜브에서 잘라 온 영상 (학습용, 출처는 data/youtube_list.csv)
    ai      : AI로 생성한 영상 (학습 보조, 실험용)

파일 이름 규칙 : <사람>_<각도>_<번호>.mp4   예) p03_side_2.mp4, t01_diag_1.mp4
  각도 : front / side / diag / back
  틀리기 쉬운 테스트 영상은 이름에 hard 를 넣기  예) t01_side_hard1.mp4
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEO_DIR = DATA / "raw_videos"
KP_DIR = DATA / "keypoints"
DATASET_DIR = DATA / "dataset"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

# 클래스 (폴더 이름 = 라벨). 순서가 곧 라벨 번호
CLASSES = ["jump_shot", "layup", "dribble", "chest_pass"]
CLASS_KO = {"jump_shot": "점프슛", "layup": "레이업", "dribble": "드리블", "chest_pass": "체스트 패스"}
ANGLES = ["front", "side", "diag", "back"]

SEQ_LEN = 30        # 모델 입력 프레임 수 (교수님 베이스라인과 같음)
STRIDE = 15         # window 방식일 때 간격 (교수님 베이스라인과 같음)
VAL_RATIO = 0.2     # 학습 데이터 중 검증으로 뺄 사람 비율

# 몸통 위주 13개 관절 (얼굴 점 10개, 손가락·발가락 끝은 작게 찍히면 흔들려서 뺌)
BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# 좌우 바꾸기용 짝 (33개 관절 기준)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


# ------------------------------------------------------------------
# 파일 이름 -> 정보
# ------------------------------------------------------------------
def parse_name(path):
    stem = Path(path).stem
    tokens = stem.lower().split("_")
    angle = next((t for t in tokens if t in ANGLES), "unk")
    return {"name": stem, "person": tokens[0], "angle": angle, "hard": "hard" in stem.lower()}


def list_clips(source):
    """keypoints/<source>/<class>/*.npz 목록 -> [(path, class_index), ...]"""
    out = []
    for ci, c in enumerate(CLASSES):
        for p in sorted((KP_DIR / source / c).glob("*.npz")):
            out.append((p, ci))
    return out


# ------------------------------------------------------------------
# 키포인트 읽기 : 사람을 못 잡은 프레임은 앞뒤로 선형 보간
# ------------------------------------------------------------------
def _rows_to_seq(rows):
    """(N*33, 6) [frame, landmark, x, y, z, vis] -> frames, (T,33,3), (T,33)"""
    rows = np.asarray(rows, dtype=np.float64)
    frames = np.unique(rows[:, 0]).astype(int)
    T = len(frames)
    xyz = np.zeros((T, 33, 3)); vis = np.zeros((T, 33))
    idx = {f: i for i, f in enumerate(frames)}
    for r in rows:
        i = idx[int(r[0])]; j = int(r[1])
        xyz[i, j] = r[2:5]; vis[i, j] = r[5]
    return frames, xyz, vis


def _fill_gaps(frames, arr):
    """비어 있는 프레임 번호를 선형 보간으로 채움 (처음~마지막 검출 프레임 사이만)"""
    full = np.arange(frames[0], frames[-1] + 1)
    flat = arr.reshape(len(frames), -1)
    out = np.empty((len(full), flat.shape[1]))
    for k in range(flat.shape[1]):
        out[:, k] = np.interp(full, frames, flat[:, k])
    return out.reshape((len(full),) + arr.shape[1:])


def load_clip(path):
    """
    return dict
      world : (T,33,3) BlazePose world 좌표 (m, 골반 중심이 원점, y 위쪽)
      image : (T,33,3) 영상 좌표 (0~1, y 아래쪽) / 없으면 None
      det_ratio : 사람을 잡은 프레임 비율
    """
    d = np.load(path, allow_pickle=True)
    frames, world, _ = _rows_to_seq(d["data"])
    out = {"world": _fill_gaps(frames, world), "image": None}
    if "image" in d.files and len(d["image"]):
        f2, img, _ = _rows_to_seq(d["image"])
        out["image"] = _fill_gaps(f2, img)
    n_total = int(d["n_frames"]) if "n_frames" in d.files else frames[-1] + 1
    out["det_ratio"] = len(frames) / max(n_total, 1)
    out["frames"] = (frames[0], frames[-1])
    return out


# ------------------------------------------------------------------
# 특징 만들기
# ------------------------------------------------------------------
def normalize_pose(world):
    """
    카메라 각도와 체격 차이를 없애는 정규화 (실험 2)
      1) 골반 중심을 원점으로
      2) 어깨중심~골반중심 길이(몸통 길이)로 나눠서 키 차이 제거
      3) 위에서 봤을 때 골반 방향(왼골반->오른골반)이 x축이 되도록 y축 기준 회전
         -> 정면/측면/대각선에서 찍어도 '몸 기준' 좌표가 같아짐
    """
    p = world.copy()
    hip = (p[:, 23] + p[:, 24]) / 2
    p = p - hip[:, None, :]
    sh = (p[:, 11] + p[:, 12]) / 2
    torso = np.median(np.linalg.norm(sh, axis=1)) + 1e-6
    p = p / torso
    v = (p[:, 24] - p[:, 23]).mean(axis=0)          # 클립 평균 골반 방향
    ang = np.arctan2(v[2], v[0])
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])   # y축 회전 (x-z 평면)
    return p @ R.T


def arm_features(world):
    """
    실험 8 : 남은 오류(체스트 패스 <-> 점프슛) 대응
    두 동작 모두 두 팔을 뻗는데 차이는 방향(슛 = 위, 패스 = 앞)
    -> 몸 기준 좌표에서 손목-어깨 벡터의 '위' 성분과 '앞' 성분, 손목이 코보다 위인지 (좌/우 각각 3개 = 6)
    MediaPipe y는 아래가 +라서 부호를 뒤집음
    """
    p = normalize_pose(world)
    out = []
    for sh, wr in ((11, 15), (12, 16)):
        v = p[:, wr] - p[:, sh]
        out += [-v[:, 1], v[:, 2], p[:, 0, 1] - p[:, wr, 1]]
    return np.stack(out, axis=1)


def global_traj(image):
    """
    영상 속 골반의 위아래/앞뒤 이동 (실험 4)
    world 좌표는 매 프레임 골반이 원점이라 '몸 전체가 뜨는 점프'와 '앞으로 달려가는 것'이 사라짐
    -> 영상 좌표에서 골반 위치 변화를 몸 크기(어깨~발목)로 나눠서 2개 값 추가
    """
    hip = (image[:, 23, :2] + image[:, 24, :2]) / 2
    ank = (image[:, 27, :2] + image[:, 28, :2]) / 2
    sh = (image[:, 11, :2] + image[:, 12, :2]) / 2
    size = np.median(np.linalg.norm(sh - ank, axis=1)) + 1e-6
    d = (hip - hip[0]) / size
    up = -d[:, 1]                     # 영상 y는 아래쪽이 +, 위로 뜨면 + 가 되게
    side = np.abs(d[:, 0])            # 좌우 방향은 찍는 위치에 따라 바뀌니까 크기만
    return np.stack([up, side], axis=1)


def mirror(world, image=None):
    """좌우 반전 (왼손/오른손잡이, 왼쪽/오른쪽에서 찍은 차이를 데이터로 채우기)"""
    w = world.copy(); w[..., 0] *= -1
    for a, b in LR_PAIRS:
        w[:, [a, b]] = w[:, [b, a]]
    im = None
    if image is not None:
        im = image.copy(); im[..., 0] = 1 - im[..., 0]
        for a, b in LR_PAIRS:
            im[:, [a, b]] = im[:, [b, a]]
    return w, im


def resample(x, n=SEQ_LEN):
    """(T, ...) -> (n, ...) 시간축 선형 보간. 클립 전체를 n프레임으로 늘리거나 줄임"""
    T = len(x)
    src = np.linspace(0, T - 1, n)
    flat = x.reshape(T, -1)
    out = np.stack([np.interp(src, np.arange(T), flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((n,) + x.shape[1:])


def make_features(world, image, cfg):
    """(T,33,3) -> (T, F)  cfg['feature'] : raw / norm,  cfg['traj'] : True/False"""
    if cfg["feature"] == "raw":                     # 교수님 베이스라인: 33관절 xyz 그대로 (99)
        f = world.reshape(len(world), -1)
    else:                                           # 정규화 + 몸통 13관절 (39)
        f = normalize_pose(world)[:, BODY].reshape(len(world), -1)
    parts = [f]
    if cfg.get("arm"):                              # 실험 8: 팔 방향 (슛=위, 패스=앞)
        parts.append(arm_features(world))
    if cfg.get("traj"):
        if image is None:
            parts.append(np.zeros((len(world), 2)))
        else:
            parts.append(global_traj(image))
    return np.concatenate(parts, axis=1).astype(np.float32)


def clip_to_samples(world, image, cfg, rng=None, n_aug=0):
    """
    한 클립 -> 모델 입력 여러 개 (N, SEQ_LEN, F)
      length = 'window'   : 교수님 방식. 30프레임씩 15칸 간격으로 자름
      length = 'resample' : 클립 전체를 30프레임으로 맞춤 (동작 전체가 한 입력에 들어감)
                            학습 때는 앞뒤를 조금씩 잘라서(85~100%) n_aug개 더 만듦
    """
    if cfg.get("smooth"):
        from p1_2_post_processing import refine
        world = refine(world)
    feats = make_features(world, image, cfg)
    T = len(feats)
    if cfg["length"] == "window":
        if T < SEQ_LEN:                               # 짧은 클립은 30프레임으로 늘려서 1개
            return resample(feats)[None].astype(np.float32)
        return np.stack([feats[s:s + SEQ_LEN] for s in range(0, T - SEQ_LEN + 1, STRIDE)]).astype(np.float32)
    outs = [resample(feats)]
    for _ in range(n_aug):
        keep = rng.uniform(0.85, 1.0)
        L = max(int(T * keep), 8)
        s = rng.integers(0, T - L + 1)
        outs.append(resample(feats[s:s + L]))
    return np.stack(outs).astype(np.float32)


# ------------------------------------------------------------------
# 평가 지표 (sklearn 없이 numpy로. 이 PC 보안 정책이 scipy 계열 DLL을 막아서)
# ------------------------------------------------------------------
def confusion(y_true, y_pred, n=len(CLASSES)):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def prf(cm):
    """클래스별 precision, recall, f1 과 macro F1"""
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1, f1.mean()


def plot_confusion(cm, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [c.replace("_", "\n") for c in CLASSES]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}  acc={acc:.2f}  macroF1={prf(cm)[3]:.2f}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
