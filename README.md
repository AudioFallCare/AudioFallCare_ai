# AudioFallCare — AI Server

소리 기반 AI 낙상 감지 시스템 AudioFallCare의 AI 추론 서버입니다.
IoT 리코더가 스트리밍하는 오디오를 실시간으로 분석해 낙상 여부를 판단하고, 감지 시 백엔드에 알립니다.

## 개요

낙상 소리(둔탁한 충격음 등)를 CNN 기반 모델로 분류합니다. IoT 리코더 → AI 서버 → 백엔드 → 보호자 앱으로 이어지는 파이프라인에서 실시간 추론을 담당하는 구간입니다.

## 기술 스택

| 분류 | 기술 |
|---|---|
| Language | Python 3.11 |
| Deep Learning | PyTorch, torchaudio |
| Audio Processing | librosa, soundfile |
| Server | FastAPI, uvicorn, WebSocket |
| 인프라 | Docker (CPU 전용 빌드로 이미지 경량화) |

## 프로젝트 구조

```
AudioFallCare_ai/
├── src/
│   ├── train.py         # 모델 학습
│   ├── inference.py     # 추론 로직 (Detector)
│   ├── model.py         # CNN 모델 정의
│   ├── dataset.py       # 데이터셋 로더
│   └── preprocess.py    # 오디오 전처리 (Mel Spectrogram 등)
├── server/
│   ├── main.py          # FastAPI 앱 진입점
│   ├── routes.py        # HTTP 엔드포인트 (health, model info)
│   ├── websocket.py     # 실시간 오디오 스트리밍 WebSocket
│   └── notifier.py      # 낙상 감지 시 백엔드로 알림 전송
├── models/               # 학습된 모델 가중치
├── notebooks/            # 실험용 Jupyter 노트북
├── tests/
├── requirements.txt
└── Dockerfile
```

## 실시간 처리 흐름

```
IoT 리코더
  │  WS  /ws/audio/stream?code=..&guardianId=..&recorderId=..
  ▼
websocket.py  — 3초 단위 PCM 오디오(int16) 청크 수신
  │  int16 → float32 정규화, RMS 0.1 미만(조용한 구간)은 추론 생략
  ▼
inference.py  — 모델 추론 (fall 여부, confidence, soundType)
  │
  ├─ 리코더에 결과 즉시 응답 (WebSocket)
  └─ fall=True 인 경우 → notifier.py
                             │  HTTP POST (X-API-Key 헤더)
                             ▼
                    Spring 백엔드 /api/internal/fall
                    { guardianId, recorderId, confidence, soundType, detectedAt }
```

## API

```
GET   /ai/health        # 서버 상태, 모델 로드 여부, 활성 연결 수
GET   /ai/model/info    # 모델 정확도/F1, 임계값, 샘플레이트 등
WS    /ws/audio/stream  # 실시간 오디오 스트리밍 (3초 청크)
```

## 모델

- 4층 Conv2D + Batch Normalization + Dropout 기반 CNN, 이진 분류(낙상/비낙상)
- 16kHz 리샘플링 → Mel Spectrogram 변환 → 추론
- 낙상 판정 신뢰도 임계값(`THRESHOLD`, 기본 0.5)은 환경변수로 조정 가능
- 학습 데이터: 공개 데이터셋 SAFE(950개, 10 fold) + 범일정보 제공 소리 데이터. **fold 10을 평가용으로 분리**해 같은 녹음이 학습·평가에 섞이지 않게 함

### 성능 (fold 10, 학습에 쓰지 않은 95개)

| 지표 | 값 |
|---|---|
| 낙상 놓침(재현율) | 43개 중 0개 놓침 — **재현율 1.00** |
| 헛경보(정밀도) | 비낙상 52개 중 3개를 낙상으로 판정 — 정밀도 0.93 |
| F1 / 정확도 | 0.966 / 0.968 (체크포인트 epoch 12) |
| 추론 시간 | 3초 청크당 중앙값 약 4ms (CPU, 전처리 포함) |

> 알려진 한계: 3초 창을 겹치지 않게 자르기 때문에, 충돌음이 두 창의 경계에 걸리도록 만든 실험에서는 43개 중 35개만 감지했습니다(무음 패딩으로 만든 실험 조건).

## 로컬 실행

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env  # SPRING_SERVER_URL, MODEL_PATH, THRESHOLD, INTERNAL_API_KEY 등 설정

uvicorn server.main:app --reload --port 8000
```

### 학습

```bash
python src/train.py --data ./data --epochs 50
```

### 백엔드 내부 API 인증

낙상 알림(`POST /api/internal/fall`)은 백엔드의 `InternalApiKeyFilter`가 `X-API-Key` 헤더를 검사합니다. 백엔드의 `internal.api-key`와 같은 값을 AI 서버 `INTERNAL_API_KEY`에 넣으면 헤더가 붙고, 비워 두면 보내지 않습니다(로컬 개발용).

## Docker

CPU 전용 PyTorch로 빌드해 이미지 크기를 줄였습니다.

```bash
docker build -t audiofallcare-ai .
docker run -p 8000:8000 --env-file .env audiofallcare-ai
```

또는 백엔드 저장소의 `docker compose --profile full up`으로 전체 스택과 함께 실행합니다.

## 관련 저장소

- [AudioFallCare_was](https://github.com/AudioFallCare/AudioFallCare_was) — 백엔드
- [AudioFallCare_web](https://github.com/AudioFallCare/AudioFallCare_web) — 프론트엔드
- [AudioFallcare_docs](https://github.com/AudioFallCare/AudioFallcare_docs) — 문서
