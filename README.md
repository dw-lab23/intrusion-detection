# 라즈베리파이 기반 침입 감지 시스템

라즈베리파이 웹캠으로 촬영한 사진에서 서버가 YOLOv8n으로 사람을 탐지하고,
RetinaFace와 ArcFace로 등록자 여부를 판별하여 웹 화면에 기록하는 시스템입니다.
(졸업논문: 라즈베리파이 기반 침입 감지 시스템의 신원 판별 정확도와 기록 신뢰성 향상)

## 폴더 구성
```
server/       노트북(서버)
  main.py         사진 수신, 사람 탐지, 얼굴 판별, DB 저장, 웹 화면
  face_embed.py   RetinaFace 검출·정렬, ArcFace 임베딩, 알아볼 수 없는 얼굴 기준점
  config.py       경로, 서버 주소, DB 접속 정보, 판별 기준, 사진 보관 정책
  templates/      웹 화면 HTML (판별 기록, 등록자 관리, 등록자 상세)
pi_client/    라즈베리파이
  pi_client.py    움직임 감지, 선명한 사진 선택, SQLite 대기열 저장 후 재전송
```

## 판별 규칙
1. 얼굴을 찾지 못함 → 판별불가
2. 알아볼 수 없는 얼굴의 기준점과 거리 < 0.15 → 판별불가
3. 가장 가까운 등록자와의 거리 > 0.40 → 미등록됨
4. 1·2순위 등록자의 거리 차이 < 0.05 → 판별불가
5. 그 외 → 등록됨

## 실행 방법
### 서버 (Windows, Python 3.10)
```bat
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set FACE_DB_PASSWORD=<MySQL 비밀번호>
python main.py --init-db          :: 처음 한 번: 테이블 생성
python main.py --prepare-models   :: 처음 한 번: 모델 준비
python main.py                    :: 서버 실행 → http://127.0.0.1:8000
```
등록자는 http://127.0.0.1:8000/persons 에서 이름과 얼굴 사진으로 추가합니다.

### 라즈베리파이
`pi_client/pi_client.py`의 `SERVER_URL`에서 `<SERVER_IP>`를 노트북 IP(`ipconfig`로 확인)로 바꾼 뒤 실행합니다.
```bash
cd pi_client
python3 -m venv env
source env/bin/activate
pip install -r requirements-pi.txt
python3 pi_client.py --queue-status   # 대기열 확인
python3 pi_client.py                  # 촬영·전송 시작 (종료: Ctrl+C)
```

## 개인정보
등록 얼굴 사진(`server/registered/`), 판별 사진(`server/detections/`), 임베딩(`*.npy`),
라즈베리파이 대기열(`upload_queue.db`)은 개인정보이므로 저장소에 포함하지 않습니다.
판별 사진은 7일 동안만 보관되고 자동 삭제됩니다.
