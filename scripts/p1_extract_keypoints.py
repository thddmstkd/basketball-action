"""
p1_extract_keypoints.py : 영상 -> BlazePose 3D 키포인트(npz) + 품질 리포트

교수님 p1_create_raw_keypoints.py 를 바탕으로 바꾼 점
  1) 폴더 단위로 처리 : data/raw_videos/<source>/<class>/*.mp4 -> data/keypoints/<source>/<class>/*.npz
  2) 영상마다 Pose를 새로 만듦 (이전 영상의 추적 상태가 다음 영상으로 넘어가지 않게)
  3) world 좌표(data) 말고 영상 좌표(image)와 전체 프레임 수(n_frames)도 같이 저장
     -> 실험 4(점프/전진 이동 특징)와 데모 영상에 씀. 'data' 키는 교수님 형식 그대로라 교수님 코드로도 읽힘
  4) 유튜브 영상은 data/youtube_list.csv 에 (class, url, start, end) 를 적으면 그 구간만 추출
  5) 끝나면 data/quality_report.csv : 사람 검출 비율, 화면 속 사람 크기 -> 다시 찍을 영상 확인

실행 : python scripts/p1_extract_keypoints.py            (이미 만든 npz는 건너뜀)
       python scripts/p1_extract_keypoints.py --redo     (전부 다시)
"""
import sys, re, csv, argparse
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VIDEO_DIR, KP_DIR, DATA, CLASSES

VIDEO_EXT = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}
SOURCES = ["train", "extra", "test", "youtube", "ai"]
MODEL_COMPLEXITY = 1   # full 모델. heavy(2)는 첫 실행 때 인터넷에서 모델을 받아야 하고 느림. 사람이 화면의 35~50%로 커서 full로 충분 (검출률 97%)


def upright(frame, rot):
    """폰 영상의 회전 정보(메타데이터)대로 프레임을 세움. OpenCV 버전에 따라 자동으로 안 돌려줘서
    사람이 옆으로 누운 채 BlazePose에 들어가는 문제가 있었음 (갤럭시 원본 영상)"""
    if rot == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)          # 자동 회전 끄고 직접 돌림 (버전마다 동작이 달라서)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    return cap, rot


def extract(video_path, out_path, start=None, end=None):
    """영상 하나 -> npz. start/end(초)가 있으면 그 구간만"""
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=MODEL_COMPLEXITY, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap, rot = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    f0 = int(start * fps) if start not in (None, "") else 0
    f1 = int(end * fps) if end not in (None, "") else 10 ** 9
    world_rows, image_rows = [], []
    idx = -1; n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx < f0:
            continue
        if idx > f1:
            break
        t = idx - f0; n += 1
        frame = upright(frame, rot)
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                world_rows.append([t, i, lm.x, -lm.y, lm.z, lm.visibility])   # y 뒤집기 (교수님 코드와 같음)
            for i, lm in enumerate(res.pose_landmarks.landmark):
                image_rows.append([t, i, lm.x, lm.y, lm.z, lm.visibility])
    cap.release(); pose.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=np.array(world_rows), image=np.array(image_rows), n_frames=n, fps=fps)
    return quality(np.array(image_rows), n)


def quality(image_rows, n_frames):
    """사람 검출 비율, 화면 세로 대비 사람 키(중앙값), 손목 visibility 평균"""
    if len(image_rows) == 0:
        return {"frames": n_frames, "det_ratio": 0.0, "body_height": 0.0, "wrist_vis": 0.0}
    frames = np.unique(image_rows[:, 0])
    hs, wv = [], []
    for f in frames:
        r = image_rows[image_rows[:, 0] == f]
        hs.append(r[:, 3].max() - r[:, 3].min())
        wv.append(r[np.isin(r[:, 1], [15, 16]), 5].mean())
    return {"frames": n_frames, "det_ratio": len(frames) / max(n_frames, 1),
            "body_height": float(np.median(hs)), "wrist_vis": float(np.mean(wv))}


def download_youtube(url, out_dir):
    from pytubefix import YouTube
    yt = YouTube(url)
    name = re.sub(r'[\\/:*?"<>|#\s]+', "_", yt.title)[:60]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.mp4"
    if not path.exists():
        yt.streams.filter(file_extension="mp4", progressive=True).order_by("resolution").last() \
            .download(output_path=str(out_dir), filename=path.name)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    report = []

    # 1) 직접 찍은 영상 / AI 영상 : 폴더 그대로
    for src in SOURCES:
        for c in CLASSES:
            for v in sorted((VIDEO_DIR / src / c).glob("*")):
                if v.suffix.lower() not in VIDEO_EXT:
                    continue
                out = KP_DIR / src / c / f"{v.stem}.npz"
                if out.exists() and not args.redo:
                    continue
                q = extract(v, out)
                report.append({"source": src, "class": c, "name": v.stem, **q})
                print(f"[{src}/{c}] {v.name}: 검출 {q['det_ratio']:.0%}, 사람 크기 {q['body_height']:.0%}")

    # 2) 유튜브 : data/youtube_list.csv (class,url,start,end,name)
    yl = DATA / "youtube_list.csv"
    if yl.exists():
        with open(yl, encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if not row.get("url"):
                    continue
                c = row["class"].strip()
                name = (row.get("name") or f"yt{i + 1:02d}").strip()
                out = KP_DIR / "youtube" / c / f"{name}.npz"
                if out.exists() and not args.redo:
                    continue
                try:
                    v = download_youtube(row["url"].strip(), VIDEO_DIR / "youtube_full")
                except Exception as e:
                    print("유튜브 다운로드 실패:", row["url"], e)
                    continue
                s = float(row["start"]) if row.get("start") else None
                e = float(row["end"]) if row.get("end") else None
                q = extract(v, out, s, e)
                report.append({"source": "youtube", "class": c, "name": name, **q})
                print(f"[youtube/{c}] {name}: 검출 {q['det_ratio']:.0%}, 사람 크기 {q['body_height']:.0%}")

    if report:
        path = DATA / "quality_report.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
            if new:
                w.writeheader()
            w.writerows(report)
        bad = [r for r in report if r["det_ratio"] < 0.8 or r["body_height"] < 0.3]
        print(f"\n{len(report)}개 처리, 품질 리포트: {path}")
        if bad:
            print("다시 찍는 걸 추천 (검출 80% 미만 또는 사람 크기 30% 미만):")
            for r in bad:
                print(f"  {r['source']}/{r['class']}/{r['name']}  검출 {r['det_ratio']:.0%}  크기 {r['body_height']:.0%}")
    else:
        print("새로 처리할 영상이 없습니다.")


if __name__ == "__main__":
    main()
