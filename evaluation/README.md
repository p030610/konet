# 채점 스크립트

모든 명령은 저장소 맨 위 폴더에서 실행합니다. 평가 세트는 `--set`으로 고릅니다.

- `korean60` (기본값): 한국어 60편, 공개 개발 세트. 입력이 공개되어 있어 누구나 조정과 직접 채점에 씁니다. 웹사이트의 한국어 보드는 주최 측이 돌린 모델의 참고 결과입니다.
- `hdtf75`: 영어 HDTF 75편, 참고 보드. 입력을 이 저장소에 싣지 않으므로 주최 측이 채점합니다.
- `private`: 비공개 Test 60편, 공식 순위. 입력은 주최 측 GPU 채점기에만 있으므로, 채점기가 `--set private --data <비공개 Test 폴더>`로 부릅니다.

참가자는 영상이 아니라 모델을 내고, 주최 측 채점기가 그 모델로 만든 비공개 Test 영상을 아래 `score_submission.py`와 `score_stablesyncnet.py`로 채점합니다([.github/scripts/private_score.sh](../.github/scripts/private_score.sh)). 공개 개발 세트에서 같은 스크립트를 돌리면 제출 전에 미리 확인할 수 있습니다. 제출 절차는 [CHALLENGE.md](../CHALLENGE.md)에 있습니다.

## 준비

```bash
pip install -r evaluation/requirements-challenge.txt   # score_submission.py에 필요한 패키지
python evaluation/unpack_inputs.py    # dataset/korean60/inputs/<slug>/{source.png, audio.wav} 60편 (zip의 MD5 확인)
python evaluation/download_judge.py   # 심판 가중치 syncnet_v2.model을 evaluation/judge/ 에 받음 (MD5 확인)
```

## 1. score_submission.py: 주 채점 (고전 SyncNet)

```bash
python evaluation/score_submission.py <영상 폴더> --name "팀 이름 · 방법 이름" [--out result.json] [--set korean60|hdtf75|private] [--data <평가 세트 폴더>] [--cpu] [--no-mouth]
```

| 인자 | 뜻 |
|---|---|
| `<영상 폴더>` | 편마다 `<slug>.mp4`. 25fps, 250프레임 이상(250프레임 뒤는 무시), 얼굴 하나. 영상 속 소리는 쓰지 않고 그 편의 `audio.wav`로 채점합니다 |
| `--name` | 리더보드에 보일 팀과 방법 이름 (필수) |
| `--out` | 결과 파일 (기본 `result.json`) |
| `--set` | `korean60`(기본), `hdtf75`, `private`. 결과 파일의 `set`에 그대로 적히고, `--data`가 없으면 `dataset/<set>` 폴더를 씁니다. 예전 영어 18편 표에 쓰던 `hdtf18`도 받습니다 |
| `--data` | 평가 세트 폴더를 직접 줍니다. 폴더에는 `cases.json`(편마다 `slug`, `speaker`)과 `inputs/<slug>/audio.wav`가 있어야 하고, `reference_mouth.npz`가 있으면 입 모양 값도 잽니다. 주지 않으면 `dataset/<set>`을 씁니다. 비공개 Test는 저장소 밖(채점기)에 있으므로 `--set private`에는 늘 `--data`를 함께 줍니다 |
| `--cpu` | GPU가 있어도 CPU로 돌립니다. GPU가 없으면 저절로 CPU를 쓰며, 오래 걸립니다 |
| `--no-mouth` | 얼굴 특징점으로 재는 입 모양 값(`follow`, `closure`, `range`)을 건너뜁니다 (더 빠름) |

주최 측 채점기에서 비공개 Test를 채점하는 명령은 이런 꼴입니다(폴더 이름은 예시).

```bash
python evaluation/score_submission.py <만든 영상 폴더> --set private --data <비공개 Test 폴더> --name "팀 이름 · 모델 이름" --out <결과 파일>
```

심판은 고전 SyncNet(`syncnet_v2.model`, joonson/syncnet_python 배포본)입니다. 프레임마다 S3FD로 얼굴을 찾아 syncnet_python과 같은 방식으로 224×224 얼굴을 잘라 내고, 5프레임 창의 입 특징과 같은 구간의 음성 특징(MFCC) 사이 거리를 잽니다. 거리가 작을수록 입과 소리가 잘 맞습니다. 소리를 −15~+15프레임 밀어 가며 같은 거리를 재고, 영상 밖으로 밀려난 소리는 0으로 채웁니다(syncnet_python과 같음).

편마다 기록하는 값:

| 값 | 뜻 |
|---|---|
| `c_min`, `d_min` | **Sync-C ↑, Sync-D ↓ (Talking Face Generation 분야에서 사용하는 방식, 순위에 씀).** 31개 시간차 가운데 평균 거리가 가장 작은 자리에서 읽은 값입니다. Sync-D는 그 거리, Sync-C는 31개 평균 거리의 중앙값에서 그 거리를 뺀 값입니다. Wav2Lip 논문의 LSE-C, LSE-D와 같은 값입니다 |
| `c0`, `d0` | Sync-C@0 ↑, Sync-D@0 ↓. 소리를 밀지 않은 자리(시간차 0)에서 읽은 값입니다. 입이 일정하게 늦거나 빠르면 여기서 점수를 잃습니다 |
| `offset` | 평균 거리가 가장 작은 시간차(프레임). 0이면 입이 제때 움직입니다 |
| `curve` | 시간차 −15~+15프레임의 평균 거리 31개 |
| `win1`~`win3` | 고정 시간차 승률. 5프레임 창마다 제때 소리의 거리가 ±d프레임(d = 1, 2, 3, 즉 40, 80, 120ms) 민 소리의 거리보다 양쪽 다 작은 비율입니다. 차이가 1e-6 이내인 동점은 진 것으로 셉니다 |
| `margin1`~`margin3` | 같은 창들에서 (양쪽 민 소리의 거리 중 작은 값 − 제때 소리의 거리)의 평균 |
| `random` | ±1, 2, 3, 4, 6, 8프레임(±40~320ms) 12개 시간차와 하나씩 비교한 평균 승률. 동점은 0.5 |
| `follow` | 입 벌림 따라가기. 얼굴 특징점 68개(face_alignment 2D-FAN)로 잰 입 벌림 곡선과 실제 녹화 곡선의 상관으로, ±5프레임 안에서 가장 높은 값 |
| `closure` | 말하는 동안 실제 녹화에서 입이 닫히는 순간에 만든 영상의 입도 닫힌 비율 |
| `range` | 입 움직임 폭(5~95 백분위 폭)을 실제 녹화와 견준 비율. 실제 녹화 = 1 |
| `face_found` | 얼굴을 찾은 프레임의 비율 |

입 모양 값은 실제 녹화의 입 벌림 곡선(평가 세트 폴더의 `reference_mouth.npz`)이 있는 편에서만 잽니다.
결과 파일에는 `name`, `set`, `judge`, `scored`(채점 날짜), `complete`(모든 편을 채점했는지), `problems`(빠진 영상, 프레임 부족, 얼굴 없음 등), `clips`(편별 값)가 들어갑니다.

## 2. score_stablesyncnet.py: 보조 심판 (StableSyncNet)

LatentSync 1.5와 함께 공개된 화소 공간 Sync 모델(`stable_syncnet.pt`)로 한 번 더 잽니다. LatentSync 1.5 코드와 그 의존 패키지가 있는 환경에서 GPU로 돌립니다.

```bash
python evaluation/score_stablesyncnet.py <영상 폴더> --latentsync <LatentSync 1.5 저장소> --weights stable_syncnet.pt [--out stablesyncnet.json] [--set korean60|hdtf75|private] [--data <평가 세트 폴더>]
```

`--set`과 `--data`는 `score_submission.py`와 같습니다(`--data` 폴더에서 `cases.json`과 `inputs/<slug>/audio.wav`를 읽습니다). 비공개 Test는 `--set private --data <비공개 Test 폴더>`로 채점합니다.
스크립트가 실행 중에 LatentSync 저장소 폴더로 옮겨 가므로 `--latentsync`에는 절대 경로를 주는 것이 안전합니다. `--data`는 옮겨 가기 전에 절대 경로로 바꾸지 않으므로, `--data`에는 반드시 절대 경로를 주세요.
LatentSync가 이 모델의 학습 데이터를 만드는 방식 그대로, 프레임마다 LatentSync의 얼굴 정렬로 256×256 얼굴을 만들고, 16프레임의 아래쪽 절반(입)과 같은 구간의 멜 스펙트로그램(52단계)을 각각 벡터로 바꿔 코사인 유사도를 잽니다. 창은 2프레임 간격으로 잡습니다. 앞 250프레임과 그 편의 `audio.wav`를 쓰는 것은 주 채점과 같습니다.

| 값 | 뜻 |
|---|---|
| `ss0` | 소리를 밀지 않은 자리의 평균 코사인 유사도 ↑ |
| `ss_acc` | 그 값이 0.5(LatentSync의 정답 기준)를 넘는 창의 비율 ↑ |
| `ss_curve`, `ss_offset` | 소리를 −15~+15프레임 밀었을 때의 평균 유사도, 그리고 그 값이 가장 큰 시간차 |
| `ss_missed_frames` | 얼굴을 찾지 못해 앞 프레임의 얼굴로 대신한 프레임 수 |

LatentSync 1.5는 이 모델을, MuseTalk 1.5는 LatentSync의 이전 SyncNet을 학습 Loss로 썼기 때문에 두 모델에 유리할 수 있어 순위에는 쓰지 않습니다.

## 3. score_quality.py: 화질 (FID, FVD)

```bash
python evaluation/score_quality.py <실제 녹화 폴더> <생성 영상 폴더> [<생성 영상 폴더> ...] --i3d i3d_torchscript.pt [--set korean60|hdtf75] [--out quality.json]
```

실제 녹화와 견준 값이며 둘 다 낮을수록 좋습니다. 모델마다 화면 구성(사진 전체, 얼굴만, 512 또는 256 화소)이 달라서 얼굴 부분만 잘라 비교합니다. S3FD로 5프레임마다 가장 큰 얼굴을 찾고, 상자를 9프레임에 걸쳐 고르게 한 뒤 상자 한 변의 1.4배 정사각형으로 자릅니다.

- FID: 250프레임 전부를 299×299로 맞춰 Inception-v3(pytorch-fid의 신경망과 가중치) 특징끼리 비교합니다.
- FVD: 겹치지 않는 16프레임 창(편당 15개)을 224×224로 맞춰 I3D(StyleGAN-V, DIGAN의 TorchScript I3D, `i3d_torchscript.pt`) 특징끼리 비교합니다.

실제 녹화의 특징은 `--out` 옆에 `<set>-real-features.npz`로 저장해 두고 다시 씁니다. 결과는 생성 영상 폴더 이름마다 `fid`, `fvd`, `frames`, `windows`, `problems`로 `--out` 파일에 더해집니다. pytorch-fid와 face-alignment가 필요합니다.
실제 녹화 영상은 이 저장소에 없으므로 리더보드의 FID와 FVD는 운영자가 잽니다. 비공개 Test는 채점기가 `--set private --data <비공개 폴더>`로 같은 방법으로 재며, 그 세트의 실제 녹화 60편이 기준입니다.

## 4. score_identity.py: 얼굴 유지 (CSIM)

```bash
python evaluation/score_identity.py <영상 폴더> [<영상 폴더> ...] --models <models/buffalo_l이 들어 있는 폴더> [--set korean60|hdtf75] [--out identity.json]
```

insightface의 buffalo_l 모델(SCRFD det_10g 얼굴 찾기, ArcFace w600k_r50 얼굴 인식)로 입력 사진(`source.png`)과, 앞 250프레임에서 5프레임마다 한 장씩 뽑은 50프레임의 가장 큰 얼굴을 벡터로 바꿉니다. 편의 CSIM은 프레임 벡터와 사진 벡터의 코사인 유사도 평균이고, 모델의 CSIM은 편 평균입니다. 높을수록 좋습니다(1 = 같은 얼굴 벡터). 얼굴을 찾지 못한 프레임은 빼고 그 수를 `frames_without_face`로 셉니다.
입력 사진을 쓰므로 먼저 `unpack_inputs.py`를 실행합니다. 결과는 폴더 이름마다 `csim`, `clips`, `frames_without_face`, `problems`, `per_clip`으로 `--out` 파일에 더해집니다. 비공개 Test는 채점기가 `--set private --data <비공개 폴더>`로 같은 방법으로 잽니다.

## 5. build_leaderboard.py: 리더보드 만들기

```bash
python evaluation/build_leaderboard.py [--set korean60|hdtf75|private] [--entries <항목 폴더>] [--reference konet]
```

| `--set` | 읽는 항목 | 만드는 파일 |
|---|---|---|
| `korean60` (기본) | `leaderboard/entries/*.json` | `leaderboard/leaderboard.json` |
| `hdtf75` | `leaderboard/entries-hdtf75/*.json` | `leaderboard/leaderboard-hdtf75.json` |
| `private` | `--entries`로 준 저장소 밖 폴더의 `*.json` (꼭 필요) | `leaderboard/leaderboard-private.json` |

- `--entries`: 항목 파일을 읽을 폴더를 직접 줍니다. 주지 않으면 위 표의 저장소 안 폴더를 읽습니다. `--set private`은 `--entries`가 없으면 멈춥니다. 비공개 Test의 항목 파일에는 편 이름이 든 편별 값이 있으므로 채점기에만 두고 저장소에는 넣지 않습니다.
- `leaderboard-private.json`에는 모델마다 집계 줄(편 평균, 화자 평균, 기준 항목과의 차이와 95% 구간)만 들어가고, 편 이름과 편별 값은 들어가지 않습니다.
- 기준 항목(`--reference`, 기본 `konet`)이 읽는 폴더에 있어야 합니다.
- 비공개 Test에서는 채점기의 공개 작업([.github/scripts/private_publish.py](../.github/scripts/private_publish.py))이 제출마다 항목 파일을 만들고 이 스크립트를 `--set private --entries <채점기의 항목 폴더>`로 불러 `leaderboard-private.json`만 커밋합니다.

항목 파일 하나는 `score_submission.py`의 결과 파일에 운영자가 `meta`를 붙인 것입니다.

- `meta`: `id`, `name`, `kind`, `input`, `verified`, `date`, `notes` 등. 운영자가 따로 잰 `fid`, `fvd`, `csim`과 매개변수 수도 여기에 적습니다.
- `clips`(편별 값) 또는 `runs`(학습 시드 여러 개의 편별 값). `runs`이면 편마다 시드 평균을 씁니다.
- StableSyncNet 값은 운영자가 편별 값에 `ss0`, `ss_acc`, `ss_at0`(가장 잘 맞는 시간차가 0이면 1)으로 넣습니다.

집계 방법:

- Sync-C, Sync-D, Sync-C@0, Sync-D@0, `closure`, `ss0`, `ss_acc`, `ss_at0`은 편 평균입니다.
- 고정 시간차 지표(`win`, `margin`, `random`)와 `follow`, `range`는 화자마다 먼저 평균한 뒤, 화자들을 같은 무게로 평균합니다.
- `in_time`은 가장 잘 맞는 시간차가 0인 편의 비율, `late`는 그 시간차의 평균입니다.
- 모든 항목을 기준 항목(`--reference`, 기본 `konet`)과 편별로 견주어, 차이(기준 − 항목)의 평균, 편을 4,000번 다시 뽑아 구한 95% 구간, 차이가 양수인 편 수와 음수인 편 수를 `diff_<값>`으로 기록합니다.

순위:

- 2026-12-09부터 Talking Face Generation 분야에서 사용하는 Sync-C(`c_min`)가 높은 순서로 매깁니다. Sync-C@0, Sync-D@0은 옆에 함께 둡니다.
- `kind`가 `reference`인 항목(실제 녹화)과 `meta.unranked`가 있는 항목은 표에 나오지만 순위를 받지 않고, 순위 항목 뒤에 놓입니다. `meta.unranked`에는 순위에서 뺀 까닭을 적습니다. 공개 보드(`korean60`, `hdtf75`)에서는 주최 측 KoNet 항목이 여기에 해당합니다. 설정을 공개 개발 세트에서 골랐기 때문입니다. 비공개 Test에서는 KoNet도 다른 모델과 똑같이 순위를 받습니다.
- 규칙 표시: 웹사이트 표는 집계 값 `range`가 0.8~1.2를 벗어나거나 `late`의 크기가 1프레임을 넘는 항목에 표시를 붙입니다. 순위는 바꾸지 않습니다.
- 영상이 없거나 채점되지 못한 편은 평균에 들어가지 않습니다. 채점된 편 수는 집계 줄의 `clips`에 있습니다.

## 출처

`third_party/syncnet_model.py`는 joonson/syncnet_python(MIT)의 SyncNet 네트워크 정의입니다. 가중치는 저장소에 넣지 않고 `download_judge.py`로 저자 배포본을 받습니다. 자세한 내용은 [third_party/README.md](third_party/README.md)에 있습니다.

## 채점 장비에 따른 차이

같은 영상 60편(비공개 Test의 실제 녹화)을 주최 측 작업 장비(RTX 5090)와 비공개 Test 채점기(RTX 4070)에서 같은 스크립트로 채점해 비교했습니다.

| 지표 | 작업 장비 | 채점기 | 편별 최대 차이 |
|---|---|---|---|
| Sync-C | 5.1438 | 5.1447 | 0.019 |
| Sync-D | 7.5856 | 7.5850 | 0.011 |
| Sync-C@0 | 4.6202 | 4.6210 | 0.015 |
| Sync-D@0 | 8.1091 | 8.1087 | 0.010 |

가장 잘 맞는 시간차는 60편 모두 같았습니다. 평균 차이가 0.001 수준이므로, 주최 측이 작업 장비에서 만든 기준 모델의 영상과 채점기에서 만든 참가 모델의 영상을 같은 표에 싣습니다.
