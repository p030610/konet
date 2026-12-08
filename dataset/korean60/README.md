# 한국어 평가 세트 (korean60)

AIHub 립리딩(입모양) 음성인식 데이터의 개발 화자 5명(C004, C293, C596, C670, C686), 화자당 12편, 편당 10초(25fps, 250프레임).
이 화자들은 KoNet과 MotionDiT 학습에 쓰지 않았습니다.

| 파일 | 내용 |
|---|---|
| `korean60-inputs.zip` | 편마다 `inputs/<slug>/source.png`(입력 사진, 512×512, 녹화의 한 프레임)과 `audio.wav`(16 kHz 모노, 10초). `python evaluation/unpack_inputs.py`로 풉니다 |
| `cases.json` | 편 이름(`slug`), 화자, 프레임 수, 원본 녹화에서의 시작 프레임과 시작 표본 위치 |
| `reference_mouth.npz` | 실제 녹화의 입 벌림 곡선(얼굴 특징점, 편당 250값). 입 모양 직접 측정의 기준 |

원본 데이터: https://aihub.or.kr (데이터셋 538, 립리딩(입모양) 음성인식 데이터). 평가 입력 게시는 운영자가 확인받은 범위에서 제공합니다.
