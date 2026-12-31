# platecap

블랙박스 이벤트 영상에서 번호판이 가장 잘 읽히는 프레임을 골라 PC에 저장하는 로컬 소프트웨어.
설계는 상위 폴더의 `블랙박스_번호판최적프레임_SW판_설계초안.md`를 따른다.

## 설치

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ffmpeg는 `imageio-ffmpeg` 패키지에 포함된 실행 파일을 쓴다. 별도 설치가 필요 없다.

탐지 모델은 저장소에 넣지 않는다. 처음 한 번 받아 `models/`에 둔다 (YOLO11n 번호판 탐지, AGPL-3.0, 약 10MB).

```powershell
curl.exe -L -o models\lp_yolov11n.onnx https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.onnx
```

## 실행

### GUI

`run_gui.bat`을 더블클릭하거나 `.venv\Scripts\python.exe -m platecap gui`.

- SD카드를 꽂으면 이동식 드라이브를 감지하고 모델 프로필(Z9900 폴더 구조)을 확인한 뒤 미처리 이벤트 수를 보여준다. 처리는 **처리 시작**을 눌러야 시작한다.
- 알려진 구조가 아니면 **카드/폴더 선택**으로 이벤트 폴더를 직접 지정한다. 후방(`_R`) 파일은 제외한다.
- **수동 지정**은 영상 파일 하나와 사고 시각(초)을 지정한다. 블랙박스가 감지하지 못한 아차사고용이다.
- 진행률은 전체/현재 이벤트 두 줄로 표시하고, 완료 후 **리포트 열기**가 활성화된다. 처리 중 카드가 빠지면 중단한다.
- 결과 폴더 기본값은 `문서\platecap_결과`이며 카드 안은 지정할 수 없다. 설정은 `%APPDATA%\platecap\settings.json`.

### 인수 시험 (블랙박스 도착 당일)

절차: [docs/인수시험_절차.md](docs/인수시험_절차.md)

```powershell
.venv\Scripts\python.exe -m platecap inspect E:\ --out 인수시험
```

카드를 읽기만 하고 `인수시험\inspect_<시각>\`에 보고서(`report.md`, `report.json`)와 첫·마지막 프레임 그림을 만든다. 폴더 구조, 코덱·해상도·fps·길이, MP4 상자/AVI 청크 구조(제조사 G센서·GPS 데이터 위치 후보), 파일명 시각 규칙(연속 파일 간격·수정 시각·내장 생성 시각), 이벤트-주행 파일 겹침, 전후방 짝을 측정한다.

### 명령줄

```powershell
# SD카드(또는 복사한 폴더) 전체: 모델 프로필 자동 인식 → 이벤트 폴더의 전방 파일 처리
# --model 을 생략하면 models\lp_yolov11n.onnx 를 쓴다
.venv\Scripts\python.exe -m platecap run E:\ --out 결과

# 파일 하나 (수동 모드). --prior는 충격 시점 사전값(초)
.venv\Scripts\python.exe -m platecap file REC_20261101_101530_F.MP4 --out 결과 --prior 10
```

충격 전 15초가 이벤트 클립에 없으면 `Driving` 폴더의 직전 파일을 찾아 이어붙인다(`run` 명령에서만).

결과 폴더에 `*_best.png`, `*_plate.png`, `*_fused.png`, 이벤트별 `*.json`, `report.html`, 처리 기록 `processed.json`이 생긴다.
원본 파일은 읽기만 하며, 처리 전후 SHA-256을 비교한다.

## 블랙박스 도착 전 검증

두 가지 시험 영상을 만들 수 있다.

```powershell
# 1) 합성 SD카드: 그린 번호판 + 정답 박스. 충격 추정·점수·선택·이어붙이기 검증용
.venv\Scripts\python.exe tools\make_synthetic.py sample_card
.venv\Scripts\python.exe -m platecap run sample_card --out sample_out --use-gt

# 2) 실제 차량 사진으로 만든 블랙박스 유사 클립: 실제 탐지 모델 검증용
.venv\Scripts\python.exe tools\make_photo_clip.py testdata\commons\SeoulGangseoPoliceStationPatrolCar.JPG.jpg photo_card\Driving_Shock\REC_20261101_120000_F.MP4 --focus 0.23 0.66
.venv\Scripts\python.exe -m platecap run photo_card --out photo_out

.venv\Scripts\python.exe -m pytest -q tests
```

`--use-gt`는 영상 옆의 `*.gt.json`을 탐지 결과로 쓰는 검증용 옵션이다. 그린 번호판은 실제 모델이 거의 잡지 못하므로(재현율 4.5%) 합성 카드는 정답 박스로만 검증한다.

## 탐지기 미세조정 (설계서 9.2~9.4)

국내 공개 데이터(AI Hub 71573, 172) 확보 절차는 [docs/데이터_확보_안내.md](docs/데이터_확보_안내.md). 회원가입·다운로드 신청·API 키 발급은 본인이 직접 한다.

```powershell
# AI Hub 71573: 장소별로 고른 부분 다운로드 → YOLO 변환 (zip을 직접 읽음)
.venv\Scripts\python.exe tools\aihub.py plan 71573 --split Validation --max-gb 15 --save aihub_plan.json
.venv\Scripts\python.exe tools\aihub.py download 71573 --plan aihub_plan.json --out D:\aihub\71573
.venv\Scripts\python.exe tools\aihub71573_to_yolo.py D:\aihub\71573 dataset
```

```powershell
# 실측 영상에서 세션별 프레임 추출 (+ 현재 모델로 사전 라벨, 사람이 반드시 검수)
.venv\Scripts\python.exe tools\export_frames.py dataset s01_day_10m_front 영상1.MP4 영상2.MP4 --prelabel
# 세션 단위 분할. synth_/public_ 으로 시작하는 세션은 학습에만 들어간다
.venv\Scripts\python.exe tools\split_sessions.py dataset --test s07_night_20m s08_rain_10m
# 정답 수정은 YOLO 형식을 지원하는 라벨링 도구(CVAT, Label Studio 등)로 한다
```

학습은 Colab에서 `train/train.py`로 한다 (ultralytics 필요, 로컬 venv에는 설치하지 않음). `split_sessions.py`는 절대 경로 목록을 쓰므로 Colab에서 다시 실행한다. 결과 ONNX를 `models/`에 넣고 `--model`로 지정한다. 성능 측정은 `tools/eval_detector.py`.

## 모듈

| 파일 | 역할 | 설계서 |
|---|---|---|
| `profiles.py` | 모델별 폴더·파일명·충격 위치 (아이나비 Z9900) | 6.1, 18 |
| `video.py` | ffmpeg 파이프 디코드, 한글 경로 대응 PNG 저장 | 6.4 |
| `impact.py` | 위상 상관 기반 흔들림 지수로 충격 시점 추정 (규칙 기반) | 6.2 |
| `detect.py` | YOLO ONNX 탐지기, 검증용 정답 탐지기 | 7.1 |
| `track.py` | IoU 기반 차량별 묶기 | 7.2 |
| `score.py` | 가독성 점수 (크기, 방향별 선명도, 기울기, 노출, 블록 노이즈, 신뢰도) | 7.3 |
| `fuse.py` | ECC 정렬 + 픽셀 중앙값 융합 (비생성형) | 7.5 |
| `pipeline.py` | 이벤트 1건 처리, 메타데이터 저장 | 6.3, 7.4, 7.6 |
| `report.py` | 로컬 HTML 리포트 | 7.6 |
| `runner.py` | 카드/폴더 단위 처리, 처리 기록으로 중복 방지, 진행률·중단 | 8 |
| `carddetect.py` | 이동식 드라이브 삽입 감지 (Windows API) | 8 |
| `gui.py` | tkinter GUI | 8 |
| `inspect_card.py` | SD카드 인수 시험 보고서 | 18.5 |
| `cli.py` | 명령줄 | 5 |

| 도구 (`tools/`) | 역할 |
|---|---|
| `make_synthetic.py` | 합성 SD카드 (그린 번호판 + 정답) |
| `make_photo_clip.py` | 실제 사진으로 블랙박스 유사 클립 |
| `eval_detector.py` | 탐지 재현율·정밀도·추론 시간 |
| `export_frames.py` | 실측 영상 → 라벨링용 프레임 (+ 사전 라벨) |
| `split_sessions.py` | 세션 단위 분할, data.yaml |
| `aihub.py` | AI Hub 목록·부분 다운로드 (WSL 불필요) |
| `aihub71573_to_yolo.py` | AI Hub 71573 → YOLO, 번호판 주변 크롭 |

## 현재 상태 (2026-10-23)

구현됨: 설계서 10.1의 1~3단계와 6단계(카드 감지·GUI). 공개 탐지 모델 연결, 직전 파일 이어붙이기, 학습 데이터 도구, AI Hub 다운로드·변환까지. 테스트 12개.

실물 확인이 필요한 것: 실제 SD카드 삽입 감지(이동식 드라이브로 잡히는지), AI Hub 실제 zip의 박스 형식과 폴더 구조(가짜 zip으로만 검증).

측정값 (Ryzen 7 8845HS, CPU만):

| 항목 | 값 |
|---|---|
| 충격 시점 추정 (합성, 정답 10.0초) | 10.0~10.1초 |
| 탐지 추론 시간 | 프레임당 약 45ms |
| QHD 이벤트 1건 전체 처리 (이어붙임 포함 20초 구간) | 21~29초 (목표 2분 이내) |
| 실제 차량 사진 클립 | 번호판 신뢰도 약 0.76, 선명 구간 프레임 선택. 차체 문구·간판 오탐 3건 |

남은 일:

1. **실물 카드 측정 후 프로필 갱신.** 파일명 시각이 클립 시작 시각인지(이어붙이기의 전제), 클립 길이, 코덱을 확인한다 (설계서 18.5).
2. **국내 데이터로 탐지기 미세조정.** 차체 문구("경찰", "POLICE")와 간판을 오답 예시로 포함한다.
3. **점수 기준값 보정.** `score.REF`, `WEIGHTS`, `profiles.plate_ref_px`는 합성 영상 기준 초기값이다. 실측 영상과 사람 판독 실험으로 조정한다.
4. OCR 점수 (AI Hub 172 번호판 이미지 활용), 사람 판독 실험 (설계서 10.1의 7단계).
