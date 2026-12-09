# KoNet 한국어 말하는 얼굴 챌린지: 참가 안내

사진 한 장과 한국어 음성으로 말하는 얼굴 영상을 만들고, 입이 소리와 얼마나 잘 맞는지 겨룹니다.
운영 웹사이트: https://p030610.github.io/konet/

## 1. 준비

```bash
git clone https://github.com/p030610/konet.git && cd konet
pip install -r evaluation/requirements-challenge.txt
python evaluation/unpack_inputs.py      # dataset/korean60/inputs/<slug>/{source.png, audio.wav} 60편
python evaluation/download_judge.py     # 심판 SyncNet 가중치 (syncnet_python 배포본)
```

평가 세트는 AIHub 립리딩(입모양) 음성인식 데이터의 개발 화자 5명(C004, C293, C596, C670, C686), 화자당 12편, 편당 10초(250프레임)입니다.
`dataset/korean60/cases.json`에 편 이름, 화자, 원본에서의 시작 위치가 있습니다.

## 2. 규칙

- **입력은 그 편의 사진 한 장(`source.png`)과 음성(`audio.wav`)뿐입니다.** 실제 녹화 영상, 그 영상에서 뽑은 머리 움직임·표정·입 모양은 쓸 수 없습니다.
- **평가 화자 5명의 영상과 음성은 학습과 모델 선택에 쓸 수 없습니다.**
- 공개된 사전학습 모델과 외부 데이터는 쓸 수 있습니다. 제출할 때 이름, 버전, 출처를 밝혀 주세요.
- 음성을 모델 안에서 가공하는 것(잡음 제거, 음량 맞추기 등)은 자유입니다. 채점은 원래 `audio.wav`로 합니다.

## 3. 영상 만들기

- 편마다 `<slug>.mp4` 하나. 25fps, 250프레임 이상(250프레임 뒤는 무시), 얼굴 하나.
- 해상도와 화면 구성은 자유입니다. 영상에 들어 있는 소리는 채점에 쓰지 않습니다.

## 4. 직접 채점하기 (선택)

제출한 영상은 운영자가 채점하므로 이 단계는 필요 없습니다. 미리 확인하고 싶을 때만 씁니다.

```bash
python evaluation/score_submission.py <영상 폴더> --name "팀 이름 · 방법 이름" --out result.json
```

GPU에서 돌리기를 권합니다(`--cpu`로도 돌지만 오래 걸립니다). 운영자 채점도 같은 스크립트이며, 편마다 아래 값을 기록합니다.

| 값 | 뜻 |
|---|---|
| `c_min`, `d_min` | Sync-C ↑, Sync-D ↓. 고전 SyncNet으로 소리를 ±15프레임까지 밀어 보고 가장 잘 맞는 자리에서 읽은 값으로, 논문(syncnet_python)과 같은 방식입니다(Wav2Lip 논문의 LSE-C, LSE-D와 같은 값). **순위는 Sync-C** |
| `c0`, `d0` | Sync-C@0 ↑, Sync-D@0 ↓. 소리를 밀지 않은 자리(시간차 0)에서 읽은 값. 입이 늦게 움직이면 여기서 점수를 잃습니다 |
| `offset` | 가장 잘 맞는 시간차(0이면 입이 제때) |
| `win1`~`win3`, `margin1`~`margin3` | 5프레임 창마다 제때 소리가 ±40/80/120ms 민 소리를 양쪽 다 이긴 비율, 그 점수 차이 |
| `random` | ±40~320ms 12개 후보에 대한 평균 승률 |
| `follow`, `closure`, `range` | 얼굴 특징점으로 잰 입 벌림: 실제 녹화 따라가기, 다물어야 할 때 다문 비율, 움직임 폭 |

보조 지표로 운영자가 StableSyncNet(LatentSync 1.5 공개 가중치) 점수도 잽니다(`evaluation/score_stablesyncnet.py`, LatentSync 1.5 코드와 `stable_syncnet.pt` 필요). `ss0`는 소리를 밀지 않은 자리의 영상·음성 코사인 유사도, `ss_acc`는 그 값이 0.5를 넘는 창의 비율, `ss_offset`은 가장 잘 맞는 시간차입니다. LatentSync 1.5와 MuseTalk 1.5가 이 계열의 SyncNet을 학습 손실로 썼으므로 순위에는 쓰지 않습니다.

화질 지표로 운영자가 FID와 FVD도 잽니다(`evaluation/score_quality.py`). 실제 녹화와 비교한 값이며 낮을수록 좋습니다. 모델마다 화면 구성이 달라 얼굴 부분만 잘라서(S3FD 얼굴 상자의 1.4배) 비교합니다. FID는 250프레임을 Inception-v3(pytorch-fid)로, FVD는 16프레임 창 15개를 I3D(StyleGAN-V의 `i3d_torchscript.pt`)로 잽니다.

## 4-1. 영어 HDTF 리더보드

주 리더보드는 한국어 60편이고, 영어 보조 리더보드로 HDTF 75편(학습에 쓰지 않은 HDTF 검증 녹화 18개에서 겹치지 않는 10초 구간을 녹화당 최대 6개, 17명)이 있습니다. 규칙과 영상 형식은 같고, 채점은 같은 스크립트에 `--set hdtf75`를 붙입니다.

```bash
python evaluation/score_submission.py <영상 폴더> --set hdtf75 --name "팀 이름 · 방법 이름" --out result-hdtf75.json
```

## 5. 제출

1. 영상 60편을 zip으로 묶어 공개 주소(Google Drive 공유 링크, Hugging Face, GitHub Release 등)에 올립니다.
2. 이 저장소에서 **New issue → 리더보드 제출**을 골라 양식(이름, 영상 주소, 방법 설명, 학습 데이터, 추론·학습 매개변수 수, 규칙 확인)을 채웁니다.
3. 운영자가 영상을 받아 같은 스크립트(`evaluation/score_submission.py`)로 채점합니다. 결과를 이슈 댓글로 알려 드리고 `leaderboard/entries/`에 추가해 리더보드를 갱신합니다. 제출은 모아서 처리합니다.

리더보드는 `python evaluation/build_leaderboard.py`로 만들며, 결과는 `leaderboard/leaderboard.json`에 있습니다.

## 6. 출처

심판 SyncNet의 네트워크 정의(`evaluation/third_party/syncnet_model.py`)는 joonson/syncnet_python(MIT)에서 가져왔고, 가중치는 같은 저자의 배포본을 내려받아 씁니다.
