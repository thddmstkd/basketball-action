# 농구 동작 분류 (Basketball Action Recognition)

BlazePose(MediaPipe) 3D 키포인트로 농구 기본 동작 4개를 분류합니다.
AI&ML 기말 프로젝트 · 20225388 송은상

| 라벨 | 클래스 | 정답 기준 |
|---|---|---|
| 0 | `jump_shot` 점프슛 | 공을 **머리 위로 올려** 던지는 슛, 착지까지. 점프 높이는 상관없음 (세트슛도 점프슛) |
| 1 | `layup` 레이업 | 마지막 드리블 → 원투 스텝 → 한 손으로 올려놓기 → 착지 |
| 2 | `dribble` 드리블 | 슛·패스·점프 없이 제자리에서 공을 바닥에 튀기기 |
| 3 | `chest_pass` 체스트 패스 | 가슴 앞에서 두 손으로 공을 **앞으로** 밀기 |

## 결과 한눈에

| | 베이스라인 (E0) | 최종 (E7) |
|---|---|---|
| 입력 | 30프레임 × 99 (33관절 xyz) | 30프레임 × 41 (정규화 몸통 13관절 xyz + 골반 이동 2) |
| 모델 | 교수님 MLP (388,804 파라미터) | 시간축 1D CNN (33,988 파라미터) |
| 교차검증 macro F1 (분할 3가지 반복) | 0.75 ± 0.04 | **0.94 ± 0.02** |
| 테스트 정확도 / macro F1 (20개, 학습에 없는 9명) | 0.70 / 0.65 | **0.95 / 0.94** |

남은 오답: `t29_side_1` 체스트 패스 → 점프슛 (확신도 0.52). 원인 분석은 보고서 참고.

## 1. 설치 (Python 3.9 권장)

```bash
git clone https://github.com/thddmstkd/basketball-action.git
cd basketball-action
conda create -n ai_ml python=3.9 -y        # conda가 없으면: python -m venv venv  후  venv\Scripts\activate (Windows)
conda activate ai_ml
pip install -r requirements.txt
```

**바로 확인 (학습 없이 1분)** : 학습된 가중치와 키포인트가 레포에 있으므로

```bash
python scripts/p4_evaluate.py      # -> [E7_extra] 테스트 클립 20개 | 정확도 0.950 | macro F1 0.937
```

- 아무것도 없는 새 가상환경(Python 3.9, 3.12)에 requirements만 설치하고 레포 밖의 다른 폴더에서 실행해 위 숫자가 그대로 나오는 것을 확인했습니다. 처음부터 다시 학습(p3)해도 같은 결과(시드 고정)입니다.
- 모든 경로는 레포 폴더 기준 상대 경로입니다 (`scripts/` 안에서 `Path(__file__)`로 찾음). 어느 폴더에서 실행해도 됩니다.
- Python 3.13 이상에서는 mediapipe가 설치되지 않아 p1·p6(영상 처리)만 안 되고, 학습·평가는 그대로 됩니다.

## 2. 실행 순서

원본 영상은 얼굴이 나와서 레포에 없습니다. **키포인트(`data/keypoints`)가 들어 있으므로 p1_2부터 바로 실행**하면 됩니다.

```bash
# 재실행 순서 (가이드: p1_2 -> p2 -> p3 -> p4)
python scripts/p1_2_post_processing.py  # 1) 과제3 보정(Hampel + SG) 전/후 떨림 비교
python scripts/p2_create_dataset.py     # 2) 데이터 모양·사람 단위 fold 확인
python scripts/p3_train.py              # 3) 최종 모델(E7) : 사람 단위 5-fold 교차검증 -> 전체로 학습 -> checkpoints/E7_extra.pth
python scripts/p4_evaluate.py           # 4) 테스트 평가 -> results/E7_extra/confusion_test.png, report_test.txt

# 실험·분석 (선택)
python scripts/p5_experiments.py        # 실험 E0~E8 전부 -> results/experiments.md, experiments.png  (CPU 약 10분)
python scripts/p8_robust_cv.py          # fold 분할 3가지로 CV 반복 -> results/robust_cv.md  (CPU 약 3분, 최종 모델 선택 기준)
python scripts/p7_analysis.py           # 데이터 통계, world vs 영상 골반 그림, 떨림, 틀린 클립 스켈레톤 비교
```

학습된 가중치는 `checkpoints/`에 있어서 학습 없이 `p4_evaluate.py`만 돌려도 됩니다.
다른 실험을 보려면 `--config E0_baseline` 처럼 지정합니다 (기본값은 `configs.py`의 `FINAL = "E7_extra"`).

원본 영상이 있을 때만:

```bash
python scripts/p1_extract_keypoints.py   # 영상 -> data/keypoints/*.npz + data/quality_report.csv
python scripts/p6_demo_video.py --all    # 데모 영상 results/demo.mp4 (테스트 영상 위에 스켈레톤·예측·확률)
```

## 3. 데이터

```
data/raw_videos/<source>/<class>/<사람>_<각도>_<번호>.mp4   원본 (레포에 안 올림)
data/keypoints/<source>/<class>/<같은 이름>.npz           BlazePose 키포인트 (레포에 올림)
```

| source | 내용 | 클립 (점프슛·레이업·드리블·패스) | 사람 | 용도 |
|---|---|---|---|---|
| `train` | 1차 촬영 (12/9, 동아리, 육상 트랙) | 25 (8·3·7·7) | 25명 | 학습 / 교차검증 |
| `extra` | 2차 추가 촬영 (12/16, 주차장) — 세트슛·대각선·레이업 | 10 (4·2·2·2) | 1명 | 학습 / 교차검증 (실험 E7) |
| `test` | 학습에 없는 사람 (12/9 주차장 8개 + 12/16 12개) | 20 (9·4·4·3) | 9명 | **테스트만** |

- 모든 영상은 직접 촬영 (1080p 30fps, 폰 고정, 3~4m). 촬영자 동의를 받았고 원본은 공개하지 않습니다.
- 각도: `front` 정면, `side` 측면, `diag` 대각선(45°). 이름의 `set` = 세트슛(점프 거의 없음)
- 학습·테스트는 사람 단위로 완전히 분리 (`p2_create_dataset.py`가 겹치면 경고).
  한계: `extra`(학습)와 test의 12/16 영상은 같은 날·같은 장소에서 찍었습니다 (사람은 다름).
- npz의 `data` 키는 교수님 형식 그대로 (frame, landmark, x, y, z, visibility). 추가로 `image`(영상 좌표), `n_frames`, `fps` 저장
- 폰 원본 영상은 회전 정보가 따로 있어서 `p1`에서 세워서 읽습니다 (안 하면 사람이 옆으로 누워서 검출됨)
- `data/video_map.csv` : 원본 파일 이름 ↔ 정리한 이름, `data/quality_report.csv` : 클립별 검출률·사람 크기

## 4. 실험 (scripts/configs.py)

각 실험은 바로 앞 실험에서 **한 가지만** 바꿉니다.
비교와 모델 선택은 **학습 사람 단위 5-fold 교차검증 macro F1**(클래스 비율을 맞춘 fold)로 하고, 테스트 영상은 마지막 확인에만 씁니다.

| 실험 | 진단 | 바꾼 것 | CV F1 | test acc |
|---|---|---|---|---|
| E0 | — | 교수님 베이스라인 (raw 99, window 30/15, MLP) | 0.80 ± 0.17 | 0.70 |
| E1 | 키포인트 떨림 43 mm/f² | 과제3 보정 (Hampel + Savitzky-Golay) | 0.80 ± 0.17 | 0.75 |
| E2 | 위치·키·각도 차이 | 몸 기준 정규화 + 몸통 13관절 | 0.79 ± 0.17 | 0.70 |
| E3 | window가 동작을 자르고 긴 드리블이 샘플 독식 | 클립 전체 30프레임 리샘플 + 구간 자르기 증강 | 0.62 ± 0.09 | 0.65 |
| E4 | 레이업이 전부 점프슛으로 (world 좌표엔 점프·전진이 없음) | 영상 좌표 골반 이동 2개 추가 | 0.72 ± 0.08 | 0.75 |
| E5 | 과적합 (train 1.00 vs CV 0.72) | MLP → 1D CNN | 0.87 ± 0.10 | 0.75 |
| E6 | 측면 클립 오류, 방향·손 편중 | 좌우 반전 증강 | 0.93 ± 0.09 | 0.85 |
| **E7** | 세트슛(점프 없는 슛) → 패스 | 추가 촬영 데이터 학습 | 0.91 ± 0.13 | **0.95** |
| E8 | 남은 오류: 패스 → 점프슛 (팔 방향만 다름) | 팔 방향 특징 6개 추가 | 0.89 ± 0.10 | 1.00 |

데이터가 적어 분할 하나로는 흔들리므로 `p8_robust_cv.py`로 분할 3가지를 반복했습니다 (`results/robust_cv.md`):
E0 0.75 ± 0.04 → E5 0.86 ± 0.03 → E6 0.89 ± 0.06 → **E7 0.94 ± 0.02 (최종)** → E8 0.91 ± 0.02.

E8은 테스트가 20/20이지만 교차검증이 E7보다 낮고 교차검증의 패스 오답이 그대로라 **채택하지 않았습니다** (선택 기준은 테스트가 아니라 교차검증, 테스트 1개 = 5%p).

## 5. 결과 파일

```
results/experiments.md, experiments.png      실험 표·그래프
results/robust_cv.md                          분할 3가지 반복 CV
results/<실험>/cv_confusion.png               교차검증 혼동 행렬
results/<실험>/confusion_test.png             테스트 혼동 행렬
results/<실험>/report_test.txt                클래스별 P/R/F1, 각도별·사람별 정확도, 틀린 클립
results/<실험>/curve.png                      학습 곡선
results/E7_extra/failures/                    틀린 클립 스켈레톤 vs 학습 데이터 비교
results/analysis/                             데이터 통계, world vs 영상 골반 높이, 떨림
checkpoints/<실험>.pth                        학습된 가중치
```

## 6. 코드 구성

| 파일 | 하는 일 |
|---|---|
| `common.py` | 클래스·관절 정의, 파일 이름 파싱, 키포인트 불러오기(빈 프레임 보간), 정규화, 좌우 반전, 리샘플, 지표(numpy) |
| `configs.py` | 실험 E0~E8 설정, `FINAL` |
| `p1_extract_keypoints.py` | BlazePose 추출 (회전 보정) + 품질 리포트 |
| `p1_2_post_processing.py` | 과제3 보정 (Hampel + SG) |
| `p2_create_dataset.py` | 사람 단위·클래스 비율 맞춘 fold, 학습/검증 데이터 |
| `p3_train.py` | MLP / 1D CNN, 교차검증 → 최종 학습 |
| `p4_evaluate.py` | 테스트 평가 |
| `p5_experiments.py` | 실험 전체 실행·표 |
| `p6_demo_video.py` | 데모 영상 |
| `p7_analysis.py` | 분석 그림 |
| `p8_robust_cv.py` | 분할 3가지 반복 교차검증 |

scipy / scikit-learn 없이 numpy로 지표와 SG 필터를 구현했습니다 (작업 PC 보안 정책이 scipy 계열 DLL을 막아서).

## 7. 교수님 베이스라인 코드에서 바꾼 것

| 단계 | 베이스라인 (10~12주 제공) | 이 레포 |
|---|---|---|
| p1 키포인트 | 영상 → BlazePose → npz | 폰 영상 회전 보정, 영상 좌표 저장, 품질 리포트 |
| p1_2 후처리 | 키 보정 예시 | 과제3 Hampel + Savitzky-Golay |
| p2 데이터셋 | num_classes 2, window 30/15, 무작위 20% 검증 | 클래스 4개, 정규화·13관절·골반 이동·클립 리샘플·증강·좌우 반전 (window는 E0 베이스라인으로 유지), 클래스 비율 맞춘 사람 단위 5-fold |
| p3 학습 | ActionMLP | ActionMLP(베이스라인) + ActionCNN(1D CNN), CV로 epoch 결정 후 전체 재학습 |
| p4 평가 | 정확도 | 혼동 행렬, 클래스별 P/R/F1, 각도·사람별 정확도, 틀린 클립 목록 |
| 추가 | — | p5 실험 자동 실행, p6 데모 영상, p7 분석 그림, p8 반복 CV |
