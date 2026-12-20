"""
p6_demo_video.py : 테스트 영상 위에 예측 결과를 그려서 데모 영상(MP4) 만들기

  - 처음 3초 : 클래스 이름 자막 (최종 안내: 처음에 클래스 이름 자막 정도는 가능)
  - 클립마다 : 원본 영상 + BlazePose 스켈레톤 + 위쪽에 '예측: 점프슛 87%' (맞으면 초록, 틀리면 빨강)
              오른쪽에 4개 클래스 확률 막대 (확신도)
  - 순서 : 클래스마다 맞힌 클립 1개 -> 마지막에 틀린 클립 (모델이 틀리는 장면 최소 1개)
  - 원본 영상(data/raw_videos/test/...)이 있어야 함. 데모 영상은 GitHub에 올리지 않고 E-class에만 제출

  --stream : 여러 동작을 이어서 한 긴 영상(예: 드리블 -> 점프슛 -> 드리블 -> 패스)에
             각 순간의 앞뒤 구간(학습 클립 길이만큼)을 잘라서 5프레임마다 예측 -> 아래쪽에 시간별 예측 타임라인
             (경기 영상에서 동작을 자동으로 찾는다는 목적에 맞는 보여주기. 확신도 50% 미만은 '?')

실행 : python scripts/p6_demo_video.py --config E6_mirror            -> results/demo.mp4
       python scripts/p6_demo_video.py --config E6_mirror --all      (테스트 클립 전부)
       python scripts/p6_demo_video.py --config E6_mirror --stream data/raw_videos/stream/t01_long.mp4
"""
import sys, argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, CLASS_KO, VIDEO_DIR, RESULT_DIR, list_clips, parse_name
from configs import FINAL
from p1_extract_keypoints import open_video, upright   # 폰 원본 영상 회전 보정 (p1과 같은 방식)
from p3_train import load_checkpoint, predict_clip
from common import clip_to_samples
import torch

CLASS_COLOR = {"jump_shot": (230, 120, 40), "layup": (60, 140, 230), "dribble": (60, 180, 90), "chest_pass": (200, 80, 200)}

W, H, FPS = 1280, 720, 30
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]
GREEN, RED, GRAY = (40, 170, 80), (220, 50, 50), (120, 120, 120)


def font(size):
    for f in ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_BIG, F_MID, F_SMALL = font(40), font(28), font(22)


def find_video(cls, stem):
    for v in (VIDEO_DIR / "test" / cls).glob(stem + ".*"):
        return v
    return None


def image_landmarks(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    lm = {}
    for r in d["image"]:
        lm.setdefault(int(r[0]), np.zeros((33, 2)))[int(r[1])] = r[2:4]
    return lm


def intro_frames(sec=3):
    img = Image.new("RGB", (W, H), (20, 24, 32)); d = ImageDraw.Draw(img)
    d.text((80, 140), "농구 동작 분류  Basketball Action Recognition", font=F_BIG, fill=(255, 255, 255))
    d.text((80, 230), "클래스:", font=F_MID, fill=(180, 200, 230))
    for i, c in enumerate(CLASSES):
        d.text((120, 290 + i * 60), f"{i + 1}. {CLASS_KO[c]}  ({c})", font=F_MID, fill=(255, 255, 255))
    d.text((80, 560), "학습에 쓰지 않은 테스트 영상 (다른 사람·다른 촬영)", font=F_SMALL, fill=(170, 170, 170))
    f = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return [f] * (FPS * sec)


def render_clip(video, lm, true_c, prob):
    pred_c = CLASSES[int(prob.argmax())]; ok = pred_c == true_c
    cap, rot = open_video(video); frames = []; t = 0
    vw = W - 360                                     # 왼쪽 영상 영역, 오른쪽 360px 확률 막대
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        fr = upright(fr, rot)
        h0, w0 = fr.shape[:2]
        s = min(vw / w0, (H - 90) / h0)
        fr = cv2.resize(fr, (int(w0 * s), int(h0 * s)))
        ox, oy = (vw - fr.shape[1]) // 2, 90 + (H - 90 - fr.shape[0]) // 2
        if t in lm:                                  # 스켈레톤
            pts = (lm[t] * [fr.shape[1], fr.shape[0]]).astype(int)
            for a, b in EDGES:
                cv2.line(fr, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 3)
            for j in range(11, 29):
                cv2.circle(fr, tuple(pts[j]), 4, (0, 200, 255), -1)
        canvas = np.full((H, W, 3), 25, np.uint8)
        canvas[oy:oy + fr.shape[0], ox:ox + fr.shape[1]] = fr
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
        col = GREEN if ok else RED
        d.rectangle([0, 0, W, 80], fill=col)
        d.text((24, 16), f"예측: {CLASS_KO[pred_c]}  {prob.max() * 100:.0f}%", font=F_BIG, fill=(255, 255, 255))
        d.text((W - 340, 24), f"정답: {CLASS_KO[true_c]}  {'O' if ok else 'X 틀림'}", font=F_MID, fill=(255, 255, 255))
        for i, c in enumerate(CLASSES):                # 확률 막대
            y = 150 + i * 120
            d.text((vw + 20, y), CLASS_KO[c], font=F_SMALL, fill=(230, 230, 230))
            d.rectangle([vw + 20, y + 36, vw + 340, y + 66], outline=GRAY)
            d.rectangle([vw + 20, y + 36, vw + 20 + int(320 * prob[i]), y + 66],
                        fill=col if c == pred_c else (90, 120, 160))
            d.text((vw + 280, y), f"{prob[i] * 100:.0f}%", font=F_SMALL, fill=(230, 230, 230))
        frames.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)); t += 1
    cap.release()
    hold = frames[-1:] * (FPS // 2)                  # 마지막 장면 0.5초 멈춤
    return frames + hold


def run_stream(model, cfg, video, out_path, step=5, conf_min=0.5):
    import mediapipe as mp
    from p1_extract_keypoints import MODEL_COMPLEXITY
    lens = [len(np.load(p, allow_pickle=True)["image"]) // 33 for p, _ in list_clips("train")]
    win = int(np.median(lens)) if lens else 45            # 학습 클립 길이 중앙값만큼 보고 판단
    win = max(win - win % 2, 30)
    pose = mp.solutions.pose.Pose(model_complexity=MODEL_COMPLEXITY, smooth_landmarks=True)
    cap, rot = open_video(video); frames, world, image = [], [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = upright(fr, rot)
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            world.append([[l.x, -l.y, l.z] for l in res.pose_world_landmarks.landmark])
            image.append([[l.x, l.y, l.z] for l in res.pose_landmarks.landmark])
        else:                                             # 못 잡으면 직전 값 유지
            world.append(world[-1] if world else [[0, 0, 0]] * 33)
            image.append(image[-1] if image else [[0.5, 0.5, 0]] * 33)
        frames.append(fr)
    cap.release(); pose.close()
    world, image = np.array(world), np.array(image)
    T = len(frames); probs = np.full((T, len(CLASSES)), np.nan)
    h = win // 2
    for c in range(h, T - h + 1, step):                   # 이 프레임 앞뒤 win/2씩 보고 예측 (녹화 영상이라 뒤도 볼 수 있음)
        X = clip_to_samples(world[c - h:c + h], image[c - h:c + h], cfg)
        with torch.no_grad():
            probs[max(c - step // 2, 0):c + step // 2 + 1] = torch.softmax(model(torch.tensor(X)), 1).mean(0).numpy()
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    tl_y = H - 60
    for t, fr in enumerate(frames):
        h0, w0 = fr.shape[:2]; s_ = min((W - 360) / w0, (tl_y - 100) / h0)
        fr = cv2.resize(fr, (int(w0 * s_), int(h0 * s_)))
        pts = (image[t, :, :2] * [fr.shape[1], fr.shape[0]]).astype(int)
        for a, b in EDGES:
            cv2.line(fr, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 3)
        canvas = np.full((H, W, 3), 25, np.uint8)
        ox, oy = (W - 360 - fr.shape[1]) // 2, 90
        canvas[oy:oy + fr.shape[0], ox:ox + fr.shape[1]] = fr
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
        p = probs[t]
        if np.isnan(p).any():
            label, col = "판단 중...", GRAY
        else:
            c = CLASSES[int(p.argmax())]
            label = f"{CLASS_KO[c]}  {p.max() * 100:.0f}%" if p.max() >= conf_min else f"?  ({CLASS_KO[c]} {p.max() * 100:.0f}%)"
            col = CLASS_COLOR[c] if p.max() >= conf_min else GRAY
            for i, cc in enumerate(CLASSES):
                y = 150 + i * 120
                d.text((W - 340, y), CLASS_KO[cc], font=F_SMALL, fill=(230, 230, 230))
                d.rectangle([W - 340, y + 36, W - 20, y + 66], outline=GRAY)
                d.rectangle([W - 340, y + 36, W - 340 + int(320 * p[i]), y + 66], fill=CLASS_COLOR[cc])
        d.rectangle([0, 0, W, 80], fill=col)
        d.text((24, 16), f"예측: {label}", font=F_BIG, fill=(255, 255, 255))
        for k in range(T):                                # 타임라인 (아래쪽)
            x0 = int(20 + (W - 40) * k / T); x1 = int(20 + (W - 40) * (k + 1) / T) + 1
            pk = probs[k]
            cc = GRAY if np.isnan(pk).any() or pk.max() < conf_min else CLASS_COLOR[CLASSES[int(pk.argmax())]]
            d.rectangle([x0, tl_y, x1, tl_y + 30], fill=cc)
        cx = int(20 + (W - 40) * t / T); d.rectangle([cx - 2, tl_y - 8, cx + 2, tl_y + 38], fill=(255, 255, 255))
        vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    vw.release()
    print(f"스트림 데모 {T / FPS:.0f}초 (판단 구간 {win}프레임, {step}프레임마다) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=FINAL)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stream", default=None)
    a = ap.parse_args()
    model, cfg = load_checkpoint(a.config)
    if a.stream:
        RESULT_DIR.mkdir(exist_ok=True)
        run_stream(model, cfg, Path(a.stream), RESULT_DIR / f"stream_{Path(a.stream).stem}.mp4")
        return
    items = []
    for p, y in list_clips("test"):
        v = find_video(CLASSES[y], p.stem)
        if v is None:
            continue
        prob = predict_clip(model, cfg, p)
        items.append({"npz": p, "video": v, "true": CLASSES[y], "prob": prob,
                      "ok": CLASSES[int(prob.argmax())] == CLASSES[y], "hard": parse_name(p)["hard"]})
    if not items:
        print("data/raw_videos/test 에 원본 테스트 영상이 없습니다."); return
    if a.all:
        chosen = sorted(items, key=lambda x: (not x["ok"], CLASSES.index(x["true"])))
    else:
        chosen = []
        for c in CLASSES:                              # 클래스마다 맞힌 것 1개 (없으면 아무거나)
            cand = [x for x in items if x["true"] == c]
            cand.sort(key=lambda x: (not x["ok"], x["hard"]))
            if cand:
                chosen.append(cand[0])
        wrong = [x for x in items if not x["ok"] and x not in chosen]
        chosen += wrong[:2]
        if not any(not x["ok"] for x in chosen):
            print("주의: 틀린 테스트 클립이 없습니다. 데모에는 틀리는 장면이 최소 1개 필요 (hard 클립을 더 찍기)")
    out = RESULT_DIR / "demo.mp4"; RESULT_DIR.mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n = 0
    for f in intro_frames():
        vw.write(f); n += 1
    for x in chosen:
        for f in render_clip(x["video"], image_landmarks(x["npz"]), x["true"], x["prob"]):
            vw.write(f); n += 1
        print(f"  {x['true']}/{x['npz'].stem}: 예측 {CLASSES[int(x['prob'].argmax())]} ({'O' if x['ok'] else 'X'})")
    vw.release()
    print(f"\n데모 영상 {n / FPS:.0f}초 -> {out}")
    if n / FPS < 60:
        print("1분보다 짧습니다. --all 로 클립을 더 넣으세요 (최종 안내: 1~3분)")


if __name__ == "__main__":
    main()
