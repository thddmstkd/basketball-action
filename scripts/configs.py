"""
configs.py : 실험 설정. 각 실험은 '바로 앞 실험에서 딱 한 가지'만 바꾼다 (최종 안내: 실험 1개의 기준)

  feature  : raw  = 33관절 xyz 그대로 (교수님 베이스라인, 99차원)
             norm = 골반 원점 + 몸통 길이로 나누기 + 몸 방향 회전, 몸통 13관절 (39차원)
  smooth   : 과제3 보정(Hampel + Savitzky-Golay) 적용
  length   : window   = 30프레임씩 15칸 간격으로 자르기 (베이스라인)
             resample = 클립 전체를 30프레임으로 맞추고, 학습 때 앞뒤를 조금 잘라 n_aug개 더 만들기
  traj     : 영상 속 골반 위/옆 이동 2개 값 추가 (점프, 달려가기)
  model    : mlp = 교수님 ActionMLP / cnn = 시간축 1D CNN
  mirror   : 학습 데이터를 좌우 반전해서 2배로
  sources  : 학습에 쓰는 데이터 (train=동아리 1차 촬영, extra=2차 추가 촬영(세트슛 등), youtube, ai)

실제 결과를 보고 순서/내용을 바꿔도 됨. 바꾸면 보고서 실험 표의 '진단'도 같이 바꾸기
"""
BASE = dict(feature="raw", smooth=False, length="window", n_aug=0, traj=False,
            model="mlp", mirror=False, sources=["train"], epochs=60, lr=1e-3, batch=16)


def chain():
    """누적 실험 목록 [(이름, 설정, 바꾼 것)]"""
    steps = [
        ("E0_baseline", {}, "교수님 베이스라인 그대로 (raw xyz, window 30/15, MLP)"),
        ("E1_smooth",   {"smooth": True}, "과제3 보정으로 키포인트 떨림/튐 제거"),
        ("E2_norm",     {"feature": "norm"}, "몸 기준 정규화 (위치·키·카메라 방향 제거)"),
        ("E3_resample", {"length": "resample", "n_aug": 8}, "클립 전체를 30프레임으로 (동작이 잘리지 않게)"),
        ("E4_traj",     {"traj": True}, "영상 속 골반 이동 추가 (점프·달려가기)"),
        ("E5_cnn",      {"model": "cnn"}, "MLP -> 시간축 1D CNN"),
        ("E6_mirror",   {"mirror": True}, "좌우 반전 데이터 추가"),
        ("E7_extra",    {"sources": ["train", "extra"]}, "추가 촬영(세트슛·대각선·레이업) 학습에 추가"),
        ("E8_arm",      {"arm": True}, "팔 방향 특징 6개 추가 (슛=위, 패스=앞)"),
    ]
    out, cur = [], dict(BASE)
    for name, change, desc in steps:
        cur = {**cur, **change}
        out.append((name, dict(cur), desc))
    return out


CONFIGS = {name: cfg for name, cfg, _ in chain()}
# 최종 모델 : 실험 결과를 보고 가장 좋은 걸로 바꾸기 (p3/p4/p6 기본값)
FINAL = "E7_extra"
