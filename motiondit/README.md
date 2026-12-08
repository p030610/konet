# KoNet 손실을 넣은 MotionDiT 학습과 영상 생성

- `ditto_sync.py`: Ditto의 MotionDiT를 공식 가중치에서 시작해 원래 움직임 손실 + KoNet 손실로 이어 학습합니다.
  제출 설정: `--sync-weight 1e-4 --steps 12000 --batch 192 --sync-clips 96 --shares aihub538=0.35,ta2=0.35`, 감독 모델 4개(`--sync`).
- `render_ko.py`: 학습된 가중치로 평가 60편을 만듭니다. 제출 설정: `GUIDANCE=2 EXP_POINTS=lip6 LIP_GAIN=0.5`,
  입력 음성은 음량을 고르게 맞춘 것(`ffmpeg -af dynaudnorm=f=150:g=15:p=0.9:m=20`). 사진만 쓰는 챌린지 규칙에서는 `FOLLOW_VIDEO=0`.

공식 Ditto 코드와 모델(https://github.com/antgroup/ditto-talkinghead)이 필요합니다. 연구용 코드 그대로이며, 경로 기본값은 실행 장비 기준입니다.
