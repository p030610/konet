# 예제 제출: 주최 측 모델 (KoNet Loss로 학습한 MotionDiT)

주최 측 모델을 챌린지의 제출 규약대로 묶은 예제입니다. 리더보드의 주최 측 줄을 만든 것과 같은 코드, 같은 설정, 같은 가중치입니다. 실제 모델을 어떻게 묶는지 보여 주는 본보기이자, 결과를 다시 만들어 보는 방법입니다.

- `setup.sh` (네트워크 사용): Python 3.10 가상 환경과 패키지(`requirements.txt`), 공식 Ditto 코드(커밋 고정), 공식 Ditto 모델(Hugging Face, 판 고정, 약 2.8 GB), 주최 측 MotionDiT 가중치(이 저장소의 Release, 191 MB)를 받습니다.
  - `KONET_SEED=1701|1702|1703`: 학습 시드를 고릅니다(기본 1701). 리더보드의 주최 측 줄은 세 시드의 편별 평균입니다.
  - `KONET_TORCH_CUDA=cu130|cu126`: PyTorch의 CUDA 판을 고릅니다(기본 cu130). NVIDIA 드라이버가 오래된 환경에서는 `cu126`을 쓰세요.
- `run.sh <입력 폴더> <출력 폴더>` (네트워크 없음): 편마다 음성의 음량을 고르게 맞춘 뒤(`dynaudnorm`) 입술 움직임을 만들고, 0.5배로 줄여 공식 Ditto 렌더러로 그립니다. 머리는 사진의 자세에 둡니다. 영상 생성은 [motiondit/render_ko.py](../../motiondit/render_ko.py)가 합니다.

## 직접 돌려 보기

```bash
git clone https://github.com/p030610/konet && cd konet
bash examples/konet-submission/setup.sh
python evaluation/unpack_inputs.py                      # 공개 개발 세트 60편의 사진과 음성
bash examples/konet-submission/run.sh dataset/korean60/inputs out-konet
python evaluation/download_judge.py
python evaluation/score_submission.py out-konet --name "KoNet 시드 1701"
```

Colab에서는 [notebooks/konet_colab.ipynb](../../notebooks/konet_colab.ipynb)를 열면 같은 순서로 실행됩니다.

제출 양식에는 저장소 `https://github.com/p030610/konet`, 커밋 해시, 폴더 `examples/konet-submission`을 적습니다.

공식 Ditto 코드와 모델은 [antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead)의 것이며 그 저장소의 라이선스를 따릅니다. 주최 측 MotionDiT 가중치는 공식 가중치에서 이어 학습한 것입니다.

## 재현 확인

이 예제를 비공개 Test 채점기에서 제출과 똑같은 방식(일반 사용자, `run.sh`는 네트워크 없음, RTX 4070)으로 돌려 60편을 만들고(44분), 주최 측 작업 장비에서 같은 가중치(시드 1701)로 만든 영상과 비교했습니다.

| 지표 | 작업 장비에서 만든 영상 | 이 예제로 채점기에서 만든 영상 | 편별 상관 |
|---|---|---|---|
| Sync-C | 6.317 | 6.321 | 0.9999 |
| Sync-D | 6.919 | 6.916 | 0.9985 |

편별 Sync-C 차이는 평균 0.017, 최대 0.063입니다. 공개한 가중치와 공식 Ditto 코드만으로 리더보드의 주최 측 줄이 다시 만들어집니다.
