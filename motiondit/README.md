# KoNet Loss를 넣은 MotionDiT 학습과 영상 생성

- `ditto_sync.py`: Ditto의 MotionDiT를 공식 가중치에서 시작해 원래 움직임 Loss + KoNet Loss로 이어 학습합니다.
  제출 설정: `--sync-weight 1e-4 --steps 12000 --batch 192 --sync-clips 96 --shares aihub538=0.35,ta2=0.35`, 감독 모델 4개(`--sync`).
- `render_ko.py`: 학습된 가중치로 평가 60편을 만듭니다. 제출 설정: `GUIDANCE=2 EXP_POINTS=lip6 LIP_GAIN=0.5`,
  입력 음성은 음량을 고르게 맞춘 것(`ffmpeg -af dynaudnorm=f=150:g=15:p=0.9:m=20`). 사진만 쓰는 챌린지 규칙에서는 `FOLLOW_VIDEO=0`.

- `fixed_pose_trace.py`: `render_ko.py`가 불러 쓰는 보조 코드. 머리가 사진의 자세에 그대로 있었는지 확인하고, 예측한 표정 값을 기록합니다.

공식 Ditto 코드와 모델(https://github.com/antgroup/ditto-talkinghead)이 필요합니다. 연구용 코드 그대로입니다.

바로 돌려 보려면 [examples/konet-submission/](../examples/konet-submission/)을 쓰세요. `setup.sh`가 공식 Ditto 코드(커밋 고정)와 모델, 학습된 가중치([Release weights-20261209](https://github.com/p030610/konet/releases/tag/weights-20261209))를 받고, `run.sh`가 위 제출 설정으로 `render_ko.py`를 실행합니다.
