# -*- coding: utf-8 -*-
"""서버 설정 파일: 경로·주소·DB·판별 기준·사진 보관 정책은 모두 여기에서만 바꿉니다.

모든 경로는 이 폴더를 기준으로 계산하므로 폴더를 다른 곳으로 옮겨도 그대로 동작합니다.
"""

import os
from pathlib import Path

# ==================================================
# 1. 폴더·파일 경로 (이 폴더 기준)
# ==================================================
BASE_DIR = Path(__file__).resolve().parent

# 등록자 사진과 임베딩: registered\<등록자ID>\images\*.jpg, embeddings\*.npy
# DB(registered_images)에는 이 폴더 기준 상대 경로만 저장합니다.
REGISTERED_DIR = BASE_DIR / "registered"

# 판별 사진(침입 증거): detections\<기록ID>.jpg
# 아래 4번의 보관 정책에 따라 필요한 사진만, 정해진 기간·개수만큼 보관합니다.
DETECTION_IMAGE_DIR = BASE_DIR / "detections"

TEMPLATES_DIR = BASE_DIR / "templates"  # 웹 화면 HTML 파일
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"  # 없으면 처음 실행할 때 자동으로 내려받음

# ==================================================
# 2. 서버 주소
# ==================================================
SERVER_HOST = "0.0.0.0"  # 같은 와이파이의 라즈베리파이에서도 접속할 수 있도록 모든 주소에서 받음
SERVER_PORT = 8000  # 웹 화면: http://127.0.0.1:8000 / 라즈베리파이: http://<노트북 IP>:8000/upload
# ※ 노트북 IP가 바뀌면 라즈베리파이가 옛 주소로 계속 보내 전송이 실패합니다.
#   공유기에서 노트북 IP를 고정(DHCP 예약)하세요.

# ==================================================
# 3. MySQL 접속 정보
# ==================================================
DB_CONFIG = dict(
    host="127.0.0.1",  # MySQL이 실행되는 컴퓨터: 이 노트북
    port=3306,  # MySQL 기본 포트
    user="root",  # MySQL 계정
    # 환경변수 FACE_DB_PASSWORD가 있으면 그 값을, 없으면 "root"를 사용합니다.
    password=os.environ.get("FACE_DB_PASSWORD", "root"),
    database="face_system",  # 테이블 3개(registered_persons, registered_images, detections)
    charset="utf8mb4",  # 한글 이름 저장
)

# ==================================================
# 4. 판별 기준과 판별 결과
# ==================================================
YOLO_CONF = 0.20  # 사람 탐지 confidence 기준 (1학기 threshold 실험 결과)
FACE_THRESHOLD = 0.40  # 코사인 거리 ≤ 0.40 → 등록됨, 초과 → 미등록됨
# 1·2순위 차이 규칙 (1학기): 가장 가까운 등록자와 두 번째로 가까운 '다른' 등록자의 거리 차이가
# 이 값보다 작으면 누구인지 확정하지 않고 판별불가로 둠. (0.1은 큰 차이라 절반인 0.05 사용)
MARGIN_THRESHOLD = 0.05
FACE_DETECTOR = "retinaface"  # 얼굴 검출기 (2차: OpenCV → RetinaFace)
ALIGN_FACE = True  # 두 눈 위치 기준 얼굴 정렬 (2차)
# [속도] RetinaFace 확대 여부. True(라이브러리 기본)면 사진의 짧은 변을 1024px로 키워서 검출 → 640×480이 4.5배 커짐.
# 근거리 카메라라 얼굴이 충분히 크므로 False(원본 크기 그대로). 바꾸면 --rebuild-embeddings 1회
# 검출·정렬은 face_embed.py (서버와 test/eval_detectors.py가 같은 코드를 사용)
RETINA_UPSCALE = False
# 검출기·정렬 설정을 바꾸면 기존 NPY와 기준이 달라지므로 `python main.py --rebuild-embeddings` 실행

# [5차] 알아볼 수 없는 얼굴 기준점 (논문①)
# 기준점 파일: 없으면 서버 시작 때 등록 사진으로 한 번 만들고, 등록 사진도 없으면 첫 등록 때 만듦.
# 한 번 만들면 등록자가 추가돼도 다시 만들지 않음(고정). 다시 만들려면 이 파일을 지우고 서버 재시작.
UI_CENTER_PATH = BASE_DIR / "ui_center.npy"
# 기준점과의 코사인 거리가 이 값보다 작으면 '알아볼 수 없는 얼굴'
#   → 판별할 때: 판별불가 / 등록할 때: 저장하지 않음
# None이면 걸러내지 않고 거리만 기록(측정용). test/measure_ui.py로 값을 정한 뒤 숫자로 바꾸세요.
UI_THRESHOLD = 0.15  # [5차] 측정 결과: 가린 사진 최대 0.099 / 정상 최소 0.285 사이에서 선택

STATUS_REGISTERED = "등록됨"
STATUS_UNREGISTERED = "미등록됨"
# 사람은 탐지됐지만 얼굴을 찾지 못한 경우(얼굴을 가림, 뒤돌아 있음 등).
# 침입 가능성이 있으므로 기록을 버리지 않고 '판별불가'로 남깁니다.
STATUS_UNKNOWN = "판별불가"
# [4차] 사람은 탐지되어 기록·사진은 저장됐고, 얼굴 판별을 기다리는 중
STATUS_PENDING = "판별 중"

# ==================================================
# 5. 판별 사진 보관 정책
# ==================================================
# 모든 판별 결과의 사진을 같은 기간만 보관합니다.
# - 미등록됨·판별불가: 침입 증거
# - 등록됨: 가장 위험한 오류(침입자를 등록자로 판단)를 나중에 확인할 수 있는 유일한 근거
KEEP_IMAGE_STATUSES = (STATUS_REGISTERED, STATUS_UNREGISTERED, STATUS_UNKNOWN)
MAX_KEEP_DAYS = 7  # 보관 기간: 지나면 자동 삭제 (개인정보 보호법 제21조: 목적 달성 후 파기)
MAX_KEEP_FILES = 1000  # 최대 보관 장수: 넘으면 오래된 사진부터 삭제

# ==================================================
# 6. 화면·메모리 한도
# ==================================================
PAGE_SIZE = 30  # 대시보드 한 페이지에 보이는 판별 기록 수
MAX_DISPLAY_IMAGES = 100  # RAM에 보관하는 판별 사진 최대 장수 (빠른 표시용, 디스크 보관과 별개)
MAX_DISPLAY_BYTES = 64 * 1024 * 1024  # RAM에 보관하는 판별 사진 합계 한도: 64 MiB
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 라즈베리파이 전송 1건의 최대 크기: 20 MiB
DELAY_NOTICE_SEC = 10  # 촬영 후 이 시간보다 늦게 도착한 기록은 대시보드에 '지연 전송'으로 표시
DASHBOARD_REFRESH_SEC = 3  # [4차] '판별 중' 기록이 보이면 이 간격(초)으로 대시보드 자동 새로고침
