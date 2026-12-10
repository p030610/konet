# KoNet: 움직임 값을 보는 감독 모델

Ditto의 움직임 값 16프레임(머리 각도·위치·크기와 얼굴 점 21개의 표정 값, 프레임당 265개)과 같은 구간의 음성 특징(HuBERT 1024차원)을 각각 벡터로 바꾸고,
제때의 쌍은 가깝게, 시간이 어긋난 쌍은 멀게 학습합니다. 학습된 모델은 `../motiondit/ditto_sync.py`에서 MotionDiT 학습 Loss로 쓰입니다.

- `train.py`: 학습 진입점 (`--help`로 옵션 확인)
- `msync/model.py`: 네트워크, `msync/data.py`: 데이터 적재, `msync/evaluate.py`: 시간차 판별 평가, `msync/fast.py`: 학습 중 빠른 평가

연구용 코드 그대로이며, 데이터 경로는 실행한 장비의 경로가 기본값으로 들어 있습니다. 실행 전 인자로 바꿔 주세요.
