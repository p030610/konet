# KoNet 한국어 말하는 얼굴 챌린지

박성재 · 202020814 · 아주대학교 소프트웨어학과

인물 사진 한 장과 10초짜리 한국어 음성으로, 그 인물이 그 음성을 말하는 25fps 영상을 만드는 모델을 겨루는 챌린지입니다.
만든 영상의 입 움직임이 소리와 얼마나 잘 맞는지(Talking Face Generation 분야에서 사용하는 Sync-C)로 순위를 매깁니다.

- **공식 순위는 공개하지 않는 비공개 Test 60편으로 매깁니다.** 참가자는 영상이 아니라 **모델**(공개 GitHub 저장소의 커밋)을 내고, 주최 측 GPU 채점기(RTX 4070)가 그 모델로 60편의 영상을 만들어 채점합니다. 공개하는 것은 전체 점수뿐입니다.
- 입력이 공개된 **공개 개발 세트**(한국어 60편)로 누구나 모델을 맞추고 스스로 채점해 볼 수 있습니다.

바로 가기:

- 웹사이트 (리더보드, 비교 영상, 평가 방법): https://p030610.github.io/konet/
- 참가 안내 (평가 세트, 규칙, 제출 규약, 채점기 환경, 제출 절차): [CHALLENGE.md](CHALLENGE.md)
- 제출 예제 (`setup.sh`, `run.sh`): [examples/still-photo-submission/](examples/still-photo-submission/) (정지 사진), [examples/konet-submission/](examples/konet-submission/) (주최 측 모델)
- 주최 측 모델 가중치: [Release weights-20261209](https://github.com/p030610/konet/releases/tag/weights-20261209), Colab 노트북: [notebooks/konet_colab.ipynb](https://colab.research.google.com/github/p030610/konet/blob/main/notebooks/konet_colab.ipynb)
- 제출: [비공개 Test 모델 제출 양식](https://github.com/p030610/konet/issues/new?template=submission.yml)

## 평가 세트

| 세트 | 구성 | 입력 | 쓰임 |
|---|---|---|---|
| **비공개 Test** | AIHub 립리딩 데이터의 다른 화자 5명, 60편 | 공개하지 않음 | **공식 순위** |
| 공개 개발 세트 (`korean60`) | AIHub 립리딩 데이터의 화자 5명, 60편 | [dataset/korean60/](dataset/README.md)에 공개 | 조정과 직접 채점, 주최 측 참고 보드 |
| 영어 HDTF 75편 (`hdtf75`) | HDTF 검증 녹화 18개(17명), 75편 | 저장소에 싣지 않음 | 주최 측 참고 보드 |

공개 개발 세트의 화자 5명은 학습에 쓸 수 없지만, 이 세트로 점수를 재 보며 설정을 고르는 것은 괜찮습니다. 자세한 규칙은 [CHALLENGE.md](CHALLENGE.md)에 있습니다.

## 제출 방법 요약

1. 모델 저장소에 `setup.sh`(의존성 설치와 가중치 내려받기, 네트워크 사용 가능)와 `run.sh <입력 폴더> <출력 폴더>`(네트워크 없이 60편 생성, 시간 제한 없음)를 둡니다. `run.sh`는 `<입력 폴더>/<편>/source.png`, `audio.wav`를 읽어 `<출력 폴더>/<편>.mp4`(25fps, 250프레임 이상, 얼굴 하나)를 만듭니다.
2. 공개 개발 세트로 미리 영상을 만들고 채점해 봅니다(아래 "공개 개발 세트로 채점하기").
3. 제출 양식에 저장소 주소, 커밋 해시(40자), 방법 설명, 학습 데이터를 적어 이슈를 엽니다.
4. 주최 측이 코드를 확인하고 `run-private-test` 라벨을 붙이면, GitHub Actions 작업이 주최 측 GPU 채점기에서 영상을 만들고 채점해 전체 점수를 이슈에 댓글로 남기고 리더보드에 올립니다.

## 저장소 구성

| 위치 | 내용 |
|---|---|
| [CHALLENGE.md](CHALLENGE.md) | 참가 안내 |
| [examples/](examples/) | 제출 예제 두 개: 정지 사진(점수의 아래 기준선)과 주최 측 모델(공개 가중치로 리더보드 영상을 다시 만드는 방법) |
| [notebooks/](notebooks/konet_colab.ipynb) | 주최 측 모델을 Colab에서 돌려 보는 노트북 |
| [dataset/](dataset/README.md) | 공개 개발 세트(한국어 60편)의 사진과 음성, 편 목록, 평가 세트 설명 |
| [evaluation/](evaluation/README.md) | 채점 스크립트와 리더보드 집계 스크립트 |
| [leaderboard/](leaderboard/) | 공개 보드: 모델마다 편별 점수(`entries/`, `entries-hdtf75/`)와 집계 결과(`leaderboard.json`, `leaderboard-hdtf75.json`). 비공개 Test: 집계 줄만 담은 `leaderboard-private.json` |
| [.github/](.github/) | 제출 양식(`ISSUE_TEMPLATE/submission.yml`)과 비공개 Test 자동 채점 작업(`workflows/private-test.yml`, `scripts/`) |
| [baseline/](baseline/README.md) | 비교한 공개 모델 11개의 실행 조건 |
| [konet/](konet/README.md) | 감독 모델 KoNet의 구조와 학습 코드 |
| [motiondit/](motiondit/README.md) | KoNet Loss를 넣은 MotionDiT 학습 코드와 영상 생성 코드. 기준 모델인 공식 Ditto도 같은 코드에 공식 가중치로 돌립니다 |
| `index.html`, `media/` | 웹사이트 페이지와 비교 영상 |
| [index-20261029.html](index-20261029.html), `app.js`, `styles.css`, `data/`, `assets/`, [reproducibility-20261029/](reproducibility-20261029/README.md) | 2026년 10월 제출본(판별 모델 연구) 자료: 그때의 웹페이지와 재현 자료 |
| [LICENSE](LICENSE), [NOTICE](NOTICE) | 라이선스와 데이터 이용 조건 |

## 주최 측 모델

주최 측은 얼굴 움직임 값과 음성이 제때 맞는지 판단하는 감독 모델 **KoNet**을 만들고, 그 판단을 Ditto의 움직임 생성 모델(MotionDiT) 학습 Loss로 더했습니다.
이 모델의 설정(입 움직임 0.5배, KoNet Loss 가중치, 학습 길이, 음량 맞추기)은 공개 개발 세트에서 골랐습니다. 주최 측 모델은 공개 보드와 비공개 Test 모두에서 점수 자리에 참고 줄로만 싣고 순위를 매기지 않습니다.

가중치(MotionDiT 시드 3개, 감독 모델 KoNet 6개)는 [Release weights-20261209](https://github.com/p030610/konet/releases/tag/weights-20261209)에 있습니다. [examples/konet-submission/](examples/konet-submission/)의 `setup.sh`와 `run.sh`가 이 가중치와 공식 Ditto 코드·모델을 받아 리더보드와 같은 설정으로 영상을 만들며, [Colab 노트북](https://colab.research.google.com/github/p030610/konet/blob/main/notebooks/konet_colab.ipynb)도 같은 스크립트를 씁니다.

## 공개 개발 세트로 채점하기

```bash
git clone https://github.com/p030610/konet.git && cd konet
pip install -r evaluation/requirements-challenge.txt
python evaluation/unpack_inputs.py     # 공개 개발 세트 60편의 사진과 음성을 dataset/korean60/inputs/ 에 풉니다
python evaluation/download_judge.py    # 심판 SyncNet 가중치를 evaluation/judge/ 에 받습니다

bash <제출 폴더>/setup.sh
bash <제출 폴더>/run.sh "$PWD/dataset/korean60/inputs" "$PWD/dev-videos"
python evaluation/score_submission.py dev-videos --name "팀 이름 · 모델 이름" --out result.json
```

GPU가 있으면 GPU에서 돌고, `result.json`에 편별 Sync-C, Sync-D와 보조 지표가 기록됩니다. 편 이름은 [dataset/korean60/cases.json](dataset/korean60/cases.json)에 있습니다.
비공개 Test도 주최 측 채점기에서 같은 스크립트로 채점합니다. 값의 뜻과 다른 채점 스크립트는 [evaluation/README.md](evaluation/README.md)에 있습니다.

## 리더보드 현황

- **비공개 Test (공식 순위)**: 주최 측 기준 모델(KoNet Loss로 학습한 MotionDiT의 학습 시드 3개, 공식 Ditto, LatentSync 1.5, VideoReTalking, SadTalker, SoulX-FlashHead Lite, AniTalker, MuseTalk 1.5)을 지금 돌리고 있습니다. 결과와 참가 제출은 `leaderboard/leaderboard-private.json`에 집계 줄로 실립니다. Sonic, Hallo, EchoMimic, AniPortrait는 영상을 만드는 데 시간이 오래 걸려 공개 보드에만 있습니다.
- **공개 보드 (참고)**: 사진 한 장과 음성만 받는 공개 모델 11개가 한국어 60편과 영어 HDTF 75편에서 Talking Face Generation 분야에서 사용하는 방식의 Sync-C로 정렬되어 있습니다. 원자료: [leaderboard/leaderboard.json](leaderboard/leaderboard.json), [leaderboard/leaderboard-hdtf75.json](leaderboard/leaderboard-hdtf75.json)

## 라이선스와 데이터

- 이 저장소에서 주최 측이 작성한 코드는 MIT 라이선스입니다. 전문은 [LICENSE](LICENSE)에 있습니다.
- 데이터, 이 저장소에 들어 있는 제3자 코드, 비교 모델과 심판 모델에는 MIT 라이선스가 적용되지 않습니다. 각각 어떤 조건을 따르는지는 [NOTICE](NOTICE)에 있습니다.
- 공개 개발 세트는 AIHub 립리딩(입모양) 음성인식 데이터에서 만들었습니다. 주최 측은 이 챌린지를 위해 평가용 사진, 음성, 실제 녹화 영상 조각과 그것으로 만든 영상을 게시하는 것을 AIHub로부터 허락받았습니다. 출처와 원본을 받는 방법은 [dataset/README.md](dataset/README.md)에 있습니다.
- HDTF와 VoxCeleb2는 연구용 데이터셋으로, 각 데이터셋의 이용 조건을 따릅니다.
- 비공개 Test는 배포하지 않습니다.
