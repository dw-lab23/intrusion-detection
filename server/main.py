# -*- coding: utf-8 -*-
"""침입 감지 서버: 판별(/upload), 등록자 관리, 대시보드.

설정(경로·주소·DB·판별 기준·사진 보관 정책): config.py
웹 화면 HTML: templates/
등록 사진·임베딩: registered/<등록자ID>/images, embeddings
판별 사진: detections/<기록ID>.jpg로 보관 (7일·1000장 초과 시 오래된 것부터 자동 삭제)

실행:            python main.py
DB·경로 확인:    python main.py --check-db
모델 준비:       python main.py --prepare-models
등록 NPY 재생성: python main.py --rebuild-embeddings   (검출기·정렬 설정을 바꾼 뒤 1회)
등록 폴더 열기:  python main.py --open-registered-folders

[5차 알아볼 수 없는 얼굴 걸러내기] (논문①: Deng et al., WACV 2023)
- 기준점: 등록 사진을 흐림·가림 등으로 일부러 알아볼 수 없게 만든 사진들의 ArcFace 숫자 평균 (ui_center.npy)
- 기준점 파일이 없으면 서버 시작 때 등록 사진으로 한 번 만들고, 등록 사진도 없으면 첫 등록 때 만듦 → 이후 고정
- 등록할 때: 기준점과 가까운 사진은 저장하지 않음 / 판별할 때: 등록자보다 먼저 기준점과 비교, 가까우면 판별불가

[3차 기록 유실 방지]
- 라즈베리파이는 사진마다 촬영 고유 번호(capture_id)와 촬영 시각(captured_at)을 함께 보냅니다.
- 같은 번호가 다시 오면(재전송) 판별하지 않고 처음 결과를 그대로 돌려줍니다. → 중복 기록 방지
- 판별과 DB 저장이 모두 끝난 뒤에만 성공(200)을 응답합니다. 실패하면 라즈베리파이가 다시 보냅니다.
- 사람은 있는데 얼굴을 못 찾으면 버리지 않고 '판별불가'로 기록합니다.

메모리 사진은 이 프로세스에만 있으므로 서버는 단일 프로세스로 실행합니다.
"""

from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Lock
from typing import List
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid

import cv2
import mysql.connector  # Python에서 MySQL 연결과 SQL 실행을 지원하는 라이브러리
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool  # 무거운 판별을 별도 스레드에서 실행
from python_multipart import create_form_parser

from config import RETINA_UPSCALE  # RetinaFace 확대 여부 (속도)
from config import DASHBOARD_REFRESH_SEC  # [4차] 판별 중일 때 대시보드 자동 새로고침 간격
from face_embed import retina_embedding  # RetinaFace 직접 검출·정렬 + ArcFace
from face_embed import corrupted_embeddings, make_ui_center  # [5차] 기준점 만들기
from config import UI_CENTER_PATH, UI_THRESHOLD  # [5차] 기준점 파일·기준값
from config import (  # 경로·주소·DB·판별 기준은 config.py 한 곳에서 관리
    ALIGN_FACE,
    BASE_DIR,
    DB_CONFIG,
    DELAY_NOTICE_SEC,
    DETECTION_IMAGE_DIR,
    FACE_DETECTOR,
    FACE_THRESHOLD,
    KEEP_IMAGE_STATUSES,
    MARGIN_THRESHOLD,
    MAX_DISPLAY_BYTES,
    MAX_DISPLAY_IMAGES,
    MAX_KEEP_DAYS,
    MAX_KEEP_FILES,
    MAX_UPLOAD_BYTES,
    PAGE_SIZE,
    REGISTERED_DIR,
    SERVER_HOST,
    SERVER_PORT,
    STATUS_PENDING,
    STATUS_REGISTERED,
    STATUS_UNKNOWN,
    STATUS_UNREGISTERED,
    TEMPLATES_DIR,
    YOLO_CONF,
    YOLO_MODEL_PATH,
)

# ==================================================
# 1. 설정: 값은 config.py에 있고, 아래는 이 파일에서 쓰는 짧은 이름입니다.
# ==================================================
BASE = BASE_DIR  # DB에 저장하는 상대 경로의 기준 폴더
REG_DIR = REGISTERED_DIR
DB = DB_CONFIG
NO_STORE = {"Cache-Control": "no-store, max-age=0", "Pragma": "no-cache", "Expires": "0"}
yolo = None
face_cache = []  # 등록 NPY를 읽어 판별에 사용하는 목록
ui_center = None  # [5차] 알아볼 수 없는 얼굴 기준점 (길이 1인 512개 숫자). 없으면 None


# ==================================================
# 2. 판별 사진의 RAM 보관 (빠른 표시용)
#    사진 조회 순서와 관계없이 가장 오래 입력된 사진부터 제거합니다.
# ==================================================
class DisplayImageCache:
    def __init__(self, max_count, max_bytes):
        self.max_count = max_count
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def put(self, detection_id, jpeg):
        if self.max_count < 1 or len(jpeg) > self.max_bytes:
            return False
        with self._lock:
            previous = self._items.pop(detection_id, None)
            if previous is not None:
                self._bytes -= len(previous)
            self._items[detection_id] = jpeg
            self._bytes += len(jpeg)
            while len(self._items) > self.max_count or self._bytes > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self._bytes -= len(removed)
            return detection_id in self._items

    def get(self, detection_id):
        with self._lock:
            return self._items.get(detection_id)

    def ids(self):
        with self._lock:
            return set(self._items)

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0


display_images = DisplayImageCache(MAX_DISPLAY_IMAGES, MAX_DISPLAY_BYTES)


# ==================================================
# 3. [3차] 판별 사진의 디스크 보관: 침입 증거가 필요한 사진만, 정해진 기간·개수만큼
# ==================================================
def detection_image_path(detection_id):
    return DETECTION_IMAGE_DIR / f"{detection_id}.jpg"


def save_detection_image(detection_id, status, jpeg):
    """보관 대상(config.KEEP_IMAGE_STATUSES) 사진을 디스크에 저장합니다. 저장하지 않았으면 False.
    [4차] '판별 중' 사진은 얼굴 판별에 써야 하므로 항상 저장합니다(판별 후 보관 대상이 아니면 삭제)."""
    if status not in KEEP_IMAGE_STATUSES and status != STATUS_PENDING:
        return False
    try:
        DETECTION_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = DETECTION_IMAGE_DIR / f"{detection_id}.tmp"
        tmp.write_bytes(jpeg)  # 임시 이름으로 끝까지 쓴 뒤
        tmp.replace(detection_image_path(detection_id))  # 이름을 바꿔, 반쯤 쓴 사진이 남지 않게 함
        cleanup_detection_images()
        return True
    except OSError as e:
        # 판별 기록은 이미 DB에 저장됐으므로, 사진 저장 실패가 응답을 실패로 만들지 않게 합니다.
        print("Detection image save failed:", e)
        return False


def pending_ids():
    """[4차] '판별 중' 기록의 ID 목록(문자열). DB를 못 읽으면 빈 집합."""
    try:
        rows = sql("SELECT id FROM detections WHERE intrusion_status=%s", (STATUS_PENDING,), "all")
        return {str(r["id"]) for r in rows}
    except Exception:
        return set()


def cleanup_detection_images():
    """보관 기간이 지났거나 최대 장수를 넘은 사진을 오래된 것부터 삭제합니다."""
    if not DETECTION_IMAGE_DIR.exists():
        return 0
    pending = pending_ids()  # [4차] 아직 판별하지 않은 사진은 지우지 않음
    files = sorted(
        (p for p in DETECTION_IMAGE_DIR.glob("*.jpg") if p.stem not in pending),
        key=lambda p: p.stat().st_mtime,
    )  # 오래된 순
    cutoff = time.time() - MAX_KEEP_DAYS * 86400  # 보관 기간 시작 시각
    removed = 0
    for index, path in enumerate(files):
        too_old = path.stat().st_mtime < cutoff
        too_many = index < len(files) - MAX_KEEP_FILES  # 앞쪽(오래된) 사진이 초과분
        if too_old or too_many:
            path.unlink(missing_ok=True)
            removed += 1
    for tmp in DETECTION_IMAGE_DIR.glob("*.tmp"):  # 저장 도중 꺼져서 남은 임시 파일 정리
        tmp.unlink(missing_ok=True)
    return removed


# ==================================================
# 4. MySQL 연결: mysql-connector-python의 mysql.connector를 사용합니다.
#    execute(): SQL 실행 / commit(): 변경 확정 / lastrowid: 새 ID
# ==================================================
def conn(with_db=True):
    config = DB.copy()
    if not with_db:
        config.pop("database")
    # **config는 위의 접속 정보를 항목별로 connect()에 전달합니다.
    return mysql.connector.connect(**config)


def sql(query, params=(), fetch=None):
    c = conn()
    # SQL 명령을 보내고, 조회한 행을 항목명으로 읽을 수 있는 형태로 받습니다.
    cur = c.cursor(dictionary=True)
    try:
        # SQL을 실행합니다. params의 값은 SQL의 %s 자리에 대응합니다.
        cur.execute(query, params)
        if fetch == "one":
            result = cur.fetchone()
        elif fetch == "all":
            result = cur.fetchall()
        else:
            result = cur.lastrowid
        c.commit()  # INSERT/UPDATE/DELETE로 바꾼 내용을 DB에 확정
        return result
    except Exception:
        c.rollback()  # 실패한 SQL 처리의 변경을 취소
        raise
    finally:
        cur.close()
        c.close()


def init_db():
    c = conn(False)
    cur = c.cursor()
    cur.execute("CREATE DATABASE IF NOT EXISTS face_system " "CHARACTER SET utf8mb4")
    cur.close()
    c.close()
    sql("""
        CREATE TABLE IF NOT EXISTS registered_persons (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(100) NOT NULL UNIQUE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    sql("""
        CREATE TABLE IF NOT EXISTS registered_images (
            id INT AUTO_INCREMENT PRIMARY KEY,
            person_id INT NOT NULL,
            image_path VARCHAR(255) NOT NULL,
            embedding_path VARCHAR(255) NOT NULL,
            FOREIGN KEY(person_id)
            REFERENCES registered_persons(id)
            ON DELETE CASCADE
        )
    """)
    sql("""
        CREATE TABLE IF NOT EXISTS detections (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            capture_time DATETIME DEFAULT CURRENT_TIMESTAMP,
            intrusion_status VARCHAR(20) NOT NULL,
            matched_person_id INT,
            matched_person_name VARCHAR(100),
            yolo_confidence FLOAT,
            face_distance FLOAT,
            FOREIGN KEY(matched_person_id)
            REFERENCES registered_persons(id)
            ON DELETE SET NULL
        )
    """)
    migrate_detections()


def migrate_detections():
    """[3차] 기존 detections 테이블에 새 열을 추가합니다. 이미 있으면 건너뜁니다.

    capture_id : 라즈베리파이가 붙인 촬영 고유 번호. UNIQUE라서 같은 번호는 한 번만 저장됨
    captured_at: 라즈베리파이의 촬영 시각 (capture_time은 서버가 받은 시각)
    sharpness  : 라즈베리파이가 계산한 사진 선명도
    second_distance, second_person_name: 1순위와 '다른 등록자' 중 가장 가까운 거리와 이름
        → 1·2순위 차이 규칙(판별불가) 판단 근거를 기록에 남김
    """
    columns = {
        row["name"]
        for row in sql(
            """SELECT COLUMN_NAME AS name FROM information_schema.COLUMNS
               WHERE TABLE_SCHEMA=%s AND TABLE_NAME='detections'""",
            (DB["database"],),
            "all",
        )
    }
    if "capture_id" not in columns:
        # NULL은 여러 개 허용되므로, 번호 없이 보내는 이전 라즈베리파이 코드도 그대로 동작합니다.
        sql("ALTER TABLE detections ADD COLUMN capture_id VARCHAR(36) NULL, "
            "ADD UNIQUE KEY uq_detections_capture_id (capture_id)")
    if "captured_at" not in columns:
        sql("ALTER TABLE detections ADD COLUMN captured_at DATETIME NULL")
    if "sharpness" not in columns:
        sql("ALTER TABLE detections ADD COLUMN sharpness FLOAT NULL")
    if "second_distance" not in columns:
        sql("ALTER TABLE detections ADD COLUMN second_distance FLOAT NULL, "
            "ADD COLUMN second_person_name VARCHAR(100) NULL")
    if "person_box" not in columns:
        # [4차] YOLO가 찾은 사람 영역 "x1,y1,x2,y2": 얼굴 판별을 나중에 할 때 같은 영역을 다시 잘라 씀
        sql("ALTER TABLE detections ADD COLUMN person_box VARCHAR(50) NULL")
    if "face_box" not in columns:
        # [4차 검증] RetinaFace가 찾은 얼굴 위치를 남겨 대시보드 사진 위에 그림 → 얼굴이 아닌 곳을 잡았는지 바로 확인
        #   face_box: 전체 사진 기준 "x1,y1,x2,y2" / face_points: 5개 점 "x,y;x,y;..." (왼눈,오른눈,코,입왼,입오)
        #   face_score: 얼굴 확률 / eye_angle: 두 눈 기울기(도) / first_person_name: 1순위 등록자(판별불가여도 남김)
        sql("ALTER TABLE detections ADD COLUMN face_box VARCHAR(50) NULL, "
            "ADD COLUMN face_points VARCHAR(120) NULL, ADD COLUMN face_score FLOAT NULL, "
            "ADD COLUMN eye_angle FLOAT NULL, ADD COLUMN first_person_name VARCHAR(100) NULL")
    if "all_distances" not in columns:
        # [4차 검증] 등록자 전원과의 거리 "A:0.3120;B:0.3410;C:0.7100" (가까운 순) → 대시보드에 모두 표시
        sql("ALTER TABLE detections ADD COLUMN all_distances VARCHAR(500) NULL")
    if "ui_distance" not in columns:
        # [5차] 기준점(알아볼 수 없는 얼굴)과의 거리: 판별 근거 표시 + 기준값을 정하는 측정 자료
        sql("ALTER TABLE detections ADD COLUMN ui_distance FLOAT NULL")


# ==================================================
# 5. 모델 준비와 이미지 처리
#    DB 확인만 할 때는 YOLO/ArcFace/RetinaFace 모델을 불러오지 않습니다.
# ==================================================
def init_models():
    global yolo
    from ultralytics import YOLO
    from deepface import DeepFace

    # models/yolov8n.pt가 없으면 ultralytics가 같은 위치로 자동으로 내려받습니다(인터넷 필요).
    YOLO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(YOLO_MODEL_PATH))
    DeepFace.build_model("ArcFace")
    # RetinaFace 가중치를 서버 시작 시 미리 내려받아, 첫 요청이 느려지지 않게 합니다.
    try:
        DeepFace.build_model(model_name=FACE_DETECTOR, task="face_detector")
    except Exception as e:
        # 미리 불러오기에 실패해도 첫 판별 요청에서 DeepFace가 다시 불러옵니다.
        print("Face detector preload skipped:", e)
    warm_up()


def warm_up():
    """[속도] 첫 판별은 TensorFlow 초기화 때문에 수십 초 걸리므로, 서버 시작 때 빈 사진으로 한 번 미리 실행"""
    from deepface import DeepFace

    start = time.perf_counter()
    # YOLO 예열: 첫 탐지는 초기화 때문에 약 3초 걸림(4차 측정) → 서버 시작 때 빈 사진으로 1회 실행
    yolo.predict(np.zeros((480, 640, 3), dtype=np.uint8), classes=[0], conf=YOLO_CONF, verbose=False)
    try:
        get_embedding(np.zeros((480, 640, 3), dtype=np.uint8))  # RetinaFace 예열 (얼굴 없음 → ValueError 정상)
    except ValueError:
        pass
    try:
        # ArcFace 예열: 검출 없이(skip) 112×112 빈 얼굴로 임베딩 1회
        DeepFace.represent(img_path=np.zeros((112, 112, 3), dtype=np.uint8), model_name="ArcFace",
                           detector_backend="skip", enforce_detection=False)
    except Exception as e:
        print("ArcFace warm-up skipped:", e)
    print(f"모델 예열 완료 ({time.perf_counter() - start:.1f}초)")


def decode_image(data):
    array = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image")
    return image


model_lock = Lock()  # RetinaFace·ArcFace는 한 번에 하나만 사용 (동시 사용 시 느려지고 불안정)
yolo_lock = Lock()  # [4차] YOLO는 따로 잠금 → 얼굴 판별 중에도 새 사진의 사람 탐지는 바로 진행


def get_embedding(image):
    """얼굴을 찾아 ArcFace 임베딩을 만듭니다. 얼굴이 없으면 ValueError가 발생합니다."""
    from deepface import DeepFace

    if FACE_DETECTOR == "retinaface":
        # [속도] RetinaFace를 직접 호출(확대 끔) + 직접 정렬 → 얼굴 단계 약 8.5초 → 약 2초 (face_embed.py 참고)
        with model_lock:
            embedding = retina_embedding(image, allow_upscaling=RETINA_UPSCALE)
        return normalize_embedding(embedding)
    with model_lock:
        results = DeepFace.represent(
            img_path=image,
            model_name="ArcFace",  # 얼굴 특징을 512차원 숫자 배열(임베딩)로 변환
            detector_backend=FACE_DETECTOR,  # RetinaFace로 얼굴 영역과 눈 위치 검출
            # 얼굴이 검출된 경우에만 임베딩 생성 (없으면 ValueError)
            enforce_detection=True,
            align=ALIGN_FACE,  # 검출된 두 눈 위치를 기준으로 얼굴 정렬
        )
    # 여러 얼굴이 검출되면 가장 큰 얼굴 사용
    result = max(results, key=lambda x: x["facial_area"]["w"] * x["facial_area"]["h"])
    return normalize_embedding(np.asarray(result["embedding"], dtype=np.float32))


def get_embedding_and_face(image):
    """[4차] 임베딩과 함께 RetinaFace가 찾은 얼굴 박스·5개 점도 반환 (의심 사진 확인용). 얼굴 없으면 ValueError"""
    with model_lock:
        embedding, face = retina_embedding(image, allow_upscaling=RETINA_UPSCALE, return_face=True)
    return normalize_embedding(embedding), face


def face_info(face, offset_x, offset_y):
    """[4차 검증] RetinaFace 결과(사람 영역 기준) → 전체 사진 기준 좌표로 바꿔 DB 저장용 값으로 만듦"""
    import math
    x1, y1, x2, y2 = (int(v) for v in face["facial_area"])
    box = f"{x1 + offset_x},{y1 + offset_y},{x2 + offset_x},{y2 + offset_y}"
    order = ["left_eye", "right_eye", "nose", "mouth_left", "mouth_right"]
    lm = face["landmarks"]
    points = ";".join(f"{int(lm[k][0]) + offset_x},{int(lm[k][1]) + offset_y}" for k in order)
    (lx, ly), (rx, ry) = sorted([lm["left_eye"], lm["right_eye"]], key=lambda p: p[0])
    angle = math.degrees(math.atan2(ry - ly, rx - lx))  # 두 눈 기울기: 2차의 회전 문제를 숫자로 확인
    return box, points, float(face.get("score", 0) or 0), round(angle, 1)


def normalize_embedding(embedding):
    """임베딩 검사 후 길이 1로 정규화 (코사인 거리 계산용)"""
    if embedding.ndim != 1 or not np.isfinite(embedding).all():
        raise ValueError("Invalid embedding")
    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise ValueError("Invalid embedding")
    return embedding / norm


def relative_path(path):
    return path.relative_to(BASE).as_posix()


def crop_person(image, result, padding=0.10):
    """YOLO가 검출한 사람 중 가장 큰 사람을 선택한 뒤 주변에 10% 여유를 주어 crop 한다."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None, None, None
    h, w = image.shape[:2]
    # 가장 큰 사람 선택
    areas = []
    for box in boxes.xyxy:
        x1, y1, x2, y2 = box.cpu().numpy()
        areas.append((x2 - x1) * (y2 - y1))
    index = int(np.argmax(areas))
    x1, y1, x2, y2 = boxes.xyxy[index].cpu().numpy().astype(int)
    confidence = float(boxes.conf[index].item())
    # 얼굴이 잘리지 않도록 약간 여유 추가
    pad_x = int((x2 - x1) * padding)
    pad_y = int((y2 - y1) * padding)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None, None
    return crop, confidence, (int(x1), int(y1), int(x2), int(y2))  # [4차] 영역도 반환 → 나중에 판별할 때 사용


# ==================================================
# 6. 등록 임베딩 목록 갱신과 Top-1 코사인 거리 비교
# ==================================================
def load_face_cache():
    """DB 경로의 NPY를 읽어 서버 메모리의 비교 목록에 반영합니다."""
    global face_cache
    rows = sql(
        """
        SELECT
            ri.id AS image_id,
            ri.person_id,
            rp.name,
            ri.embedding_path
        FROM registered_images ri
        JOIN registered_persons rp
        ON rp.id = ri.person_id
    """,
        fetch="all",
    )
    cache = []
    for row in rows:
        path = BASE / row["embedding_path"]
        if not path.exists():
            continue
        try:
            embedding = np.load(path, allow_pickle=False).astype(np.float32)
            if embedding.ndim != 1 or not np.isfinite(embedding).all():
                raise ValueError("Invalid embedding file")
        except (OSError, ValueError) as e:
            print("Embedding load failed:", path, e)
            continue
        norm = np.linalg.norm(embedding)
        if norm == 0:
            continue
        embedding /= norm
        row["embedding"] = embedding
        cache.append(row)
    face_cache = cache


def rank_registrants(input_embedding):
    """등록자별 가장 가까운 거리 → [(등록자 ID, (이름, 거리)), ...] 거리 오름차순

    한 사람이 사진 여러 장을 가지므로, 등록자마다 가장 가까운 거리만 남깁니다.
    """
    nearest = {}
    for item in face_cache:
        distance = 1.0 - float(np.dot(input_embedding, item["embedding"]))  # Cosine Distance
        pid = item["person_id"]
        if pid not in nearest or distance < nearest[pid][1]:
            nearest[pid] = (item["name"], distance)
    return sorted(nearest.items(), key=lambda kv: kv[1][1])


def recognize(input_embedding):
    """Top-1 판별: 가장 가까운 등록 임베딩의 거리가 기준 이하이면 그 등록자로 판단합니다.

    돌려주는 값: (상태, 등록자 ID, 이름, 1순위 거리, 2순위 이름, 2순위 거리)
    2순위 = 1순위와 '다른 등록자' 중 가장 가까운 사람

    판별 규칙
      [5차] 기준점과 거리 < UI_THRESHOLD                → 판별불가 (알아볼 수 없는 얼굴, 가장 먼저 확인)
      1순위 거리 > 기준(0.40)                         → 미등록됨
      1순위 거리 ≤ 기준, 2순위와 차이 < 0.05 (1학기 규칙) → 판별불가 (두 등록자 중 누구인지 확정하지 않음)
      1순위 거리 ≤ 기준, 차이 ≥ 0.05 또는 등록자가 1명   → 등록됨
    """
    if not face_cache:
        return STATUS_UNREGISTERED, None, None, None, None, None
    ranked = rank_registrants(input_embedding)
    best_id, (best_name, best_distance) = ranked[0]
    second_name, second_distance = ranked[1][1] if len(ranked) > 1 else (None, None)
    if is_unrecognizable(input_embedding):
        # [5차] 등록자와 비교하기 전에 기준점 확인: 알아볼 수 없는 얼굴 → 판별불가
        # (등록자가 1명뿐이어서 1·2순위 차이 규칙을 쓸 수 없을 때도 막힘. 거리 값은 확인용으로만 남김)
        return STATUS_UNKNOWN, None, None, best_distance, second_name, second_distance
    if best_distance > FACE_THRESHOLD:
        return STATUS_UNREGISTERED, None, None, best_distance, second_name, second_distance
    if second_distance is not None and second_distance - best_distance < MARGIN_THRESHOLD:
        # 두 등록자와 거리가 비슷해 누구인지 확정할 수 없음 → 이름을 남기지 않음
        return STATUS_UNKNOWN, None, None, best_distance, second_name, second_distance
    return STATUS_REGISTERED, best_id, best_name, best_distance, second_name, second_distance


# ==================================================
# 6-1. [5차] 알아볼 수 없는 얼굴 기준점
# ==================================================
def ui_distance(embedding):
    """기준점과의 코사인 거리. 기준점이 아직 없으면 None"""
    if ui_center is None:
        return None
    return 1.0 - float(np.dot(embedding, ui_center))


def is_unrecognizable(embedding):
    """기준점과 기준값(UI_THRESHOLD)보다 가까우면 True. 기준점이 없거나 기준값이 None(측정 중)이면 False"""
    d = ui_distance(embedding)
    return d is not None and UI_THRESHOLD is not None and d < UI_THRESHOLD


def build_ui_center():
    """등록 사진(JPG) 전체를 변형해 기준점을 만들고 파일로 저장. 등록 사진이 없으면 아무것도 안 함
    [진행 표시] 사진 1장을 처리할 때마다 '몇 장째 / 전체, 경과 시간, 남은 예상 시간'을 출력"""
    global ui_center
    rows = sql("SELECT image_path FROM registered_images ORDER BY id", fetch="all")
    total = len(rows)
    if total:
        print(f"[기준점] 등록 사진 {total}장으로 기준점을 만듭니다 (1장당 약 5초)", flush=True)
    t0 = time.perf_counter()
    embeddings, used = [], 0
    for i, row in enumerate(rows, start=1):
        path = BASE / row["image_path"]
        image = cv2.imread(str(path))
        if image is None:
            print(f"[기준점] {i}/{total} 읽기 실패 → 제외: {path}", flush=True)
            continue
        try:
            with model_lock:
                embeddings += corrupted_embeddings(image, allow_upscaling=RETINA_UPSCALE)  # 사진 1장 → 변형 4장
            used += 1
            result = "완료"
        except ValueError:
            result = "얼굴 없음 → 제외"  # 얼굴을 못 찾은 사진은 기준점에 넣지 않음
        elapsed = time.perf_counter() - t0
        remain = elapsed / i * (total - i)  # 지금까지 평균 속도로 남은 시간 추정
        print(f"[기준점] {i}/{total} {result} (경과 {elapsed:.0f}초, 남은 예상 {remain:.0f}초)", flush=True)
    if not embeddings:
        print("[기준점] 등록 사진이 없어 아직 만들지 않음 → 첫 등록 때 만듭니다.", flush=True)
        return
    ui_center = make_ui_center(embeddings)
    np.save(UI_CENTER_PATH, ui_center)
    print(f"[기준점] 등록 사진 {used}장 × 변형 4장 = {len(embeddings)}개 평균으로 생성 "
          f"({time.perf_counter() - t0:.1f}s) → {UI_CENTER_PATH.name}", flush=True)


def load_ui_center():
    """서버 시작 때: 기준점 파일이 있으면 읽고(고정), 없으면 등록 사진으로 한 번 만듦"""
    global ui_center
    if UI_CENTER_PATH.exists():
        ui_center = np.load(UI_CENTER_PATH, allow_pickle=False).astype(np.float32)
        print(f"[기준점] {UI_CENTER_PATH.name} 읽음 (기준값 {UI_THRESHOLD})")
    else:
        build_ui_center()
    if UI_THRESHOLD is None:
        print("[기준점] 기준값이 None → 걸러내지 않고 기준점 거리만 기록합니다(측정용).")


# ==================================================
# 7. /upload의 입력을 RAM으로 수신
#    UploadFile 기본 처리는 큰 파일을 임시 디스크로 옮길 수 있습니다.
#    판별 요청은 메모리 전용 multipart 파서로 읽어 이를 방지합니다.
#    [3차] file 외에 capture_id, captured_at, sharpness 글자 항목도 받습니다.
# ==================================================
UPLOAD_TEXT_FIELDS = {"capture_id", "captured_at", "sharpness", "dropped_full"}  # [4차] dropped_full: 파이 유실 누적 수


async def read_detection_upload(request: Request):
    """multipart 요청에서 (사진 바이트, 글자 항목 dict)를 꺼냅니다."""
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(415, "multipart/form-data의 file 필드로 전송하세요.")
    uploaded = []
    fields = {}
    parsed_parts = []

    def on_file(file):
        # 파서가 끝에서 마지막 part를 한 번 더 finalize하므로 종료 후 닫습니다.
        parsed_parts.append(file)
        file.file_object.seek(0)
        uploaded.append((file.field_name, file.file_object.read()))

    def on_field(field):
        parsed_parts.append(field)
        name = (field.field_name or b"").decode("utf-8", "replace")
        value = (field.value or b"").decode("utf-8", "replace").strip()
        fields[name] = value

    try:
        parser = create_form_parser(
            {"Content-Type": content_type.encode("latin-1")},
            on_field,
            on_file,
            config={"MAX_MEMORY_FILE_SIZE": float("inf")},
        )
    except ValueError as exc:
        raise HTTPException(400, "잘못된 multipart 요청입니다.") from exc
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "판별 입력 요청은 20 MiB 이하로 전송하세요.")
            parser.write(chunk)
        parser.finalize()
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, "입력 파일을 읽을 수 없습니다.") from exc
    finally:
        parser.close()
        for part in parsed_parts:
            part.close()
    if len(uploaded) != 1 or uploaded[0][0] != b"file":
        raise HTTPException(422, "file 필드에 이미지 한 장을 전송하세요.")
    if not uploaded[0][1]:
        raise HTTPException(400, "입력 이미지가 비어 있습니다.")
    unknown = set(fields) - UPLOAD_TEXT_FIELDS
    if unknown:
        raise HTTPException(422, f"알 수 없는 항목: {sorted(unknown)}")
    return uploaded[0][1], fields


LEGACY_MODE = False  # python main.py --legacy 로 켬 (적용 전 측정용)


def parse_upload_fields(fields):
    """[3차] 글자 항목을 검사해 (capture_id, captured_at, sharpness)로 바꿉니다."""
    capture_id = fields.get("capture_id") or None
    if capture_id is not None:
        try:
            capture_id = str(uuid.UUID(capture_id))  # 형식이 UUID인지 확인하고 표준 형태로 맞춤
        except ValueError:
            raise HTTPException(422, "capture_id는 UUID 형식이어야 합니다.")
    captured_at = None
    if fields.get("captured_at"):
        try:
            captured_at = datetime.fromisoformat(fields["captured_at"]).replace(tzinfo=None)
        except ValueError:
            # 시각 형식이 틀려도 기록을 버리지 않습니다. 서버 수신 시각만 남깁니다.
            print("Invalid captured_at:", fields["captured_at"])
    sharpness = None
    if fields.get("sharpness"):
        try:
            sharpness = float(fields["sharpness"])
        except ValueError:
            pass
    return capture_id, captured_at, sharpness


def find_detection(capture_id):
    return sql("SELECT * FROM detections WHERE capture_id=%s", (capture_id,), "one")


def detection_response(row, duplicate=False, image_available=None):
    """판별 기록 한 줄을 라즈베리파이에 돌려줄 응답 형태로 바꿉니다."""
    if image_available is None:
        image_available = (
            row["id"] in display_images.ids() or detection_image_path(row["id"]).exists()
        )
    distance = row.get("face_distance")
    yolo_conf = row.get("yolo_confidence")
    return {
        # 기존 Pi 코드와의 호환을 위해 saved를 유지합니다. 의미는 DB 기록 성공입니다.
        "saved": True,
        "duplicate": duplicate,  # True면 재전송된 사진이라 새로 판별하지 않았다는 뜻
        "id": row["id"],
        "capture_id": row.get("capture_id"),
        "status": row["intrusion_status"],
        "name": row.get("matched_person_name"),
        "distance": round(distance, 4) if distance is not None else None,
        "yolo_confidence": round(yolo_conf, 4) if yolo_conf is not None else None,
        "image_available": image_available,
        "image_url": f"/detection-image/{row['id']}" if image_available else None,
    }


# ==================================================
# 8. 웹 화면: templates/ 폴더의 HTML을 Jinja2로 채워 응답합니다.
#    Jinja2: DB 조회 결과를 {{ 변수 }}와 {% for %}에 넣어 HTML을 완성 (자동 escape로 HTML 주입 방지)
# ==================================================
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ==================================================
# 9. 서버 시작: DB 준비 → 오래된 판별 사진 정리 → 등록 NPY 읽기 → 모델 준비
# ==================================================
@asynccontextmanager
async def lifespan(app):
    REG_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    removed = cleanup_detection_images()
    if removed:
        print(f"보관 기간·개수를 넘은 판별 사진 {removed}장 삭제")
    load_face_cache()
    init_models()
    load_ui_center()  # [5차] 기준점 읽기(없으면 등록 사진으로 한 번 만듦)
    # [4차] 판별 담당 시작: 서버가 꺼져 있던 동안 남은 '판별 중' 기록도 여기서 이어서 판별됨
    # (legacy 모드는 적용 전 동작 재현이라 업로드 때 바로 판별하므로 판별 담당을 쓰지 않음)
    worker = threading.Thread(target=judge_worker, daemon=True)
    if not LEGACY_MODE:
        worker.start()
    left = count_pending()
    if left:
        print(f"이전에 판별하지 못한 기록 {left}장을 이어서 판별합니다.")
    try:
        yield
    finally:
        judge_stop.set()
        judge_wakeup.set()
        if worker.is_alive():
            worker.join(timeout=10)
        display_images.clear()


app = FastAPI(title="Face System", lifespan=lifespan)


# ==================================================
# 10. 판별 결과 화면: DB 기록 + RAM 또는 디스크에 남아 있는 사진
# ==================================================
@app.get("/")
def dashboard(request: Request, page: int = 1):
    page = max(page, 1)
    offset = (page - 1) * PAGE_SIZE
    total = sql("SELECT COUNT(*) AS n FROM detections", fetch="one")["n"]
    rows = sql(
        """
        SELECT
            id,
            capture_time,
            captured_at,
            intrusion_status,
            matched_person_name,
            yolo_confidence,
            face_distance,
            first_person_name,
            second_person_name,
            second_distance,
            face_score,
            eye_angle,
            all_distances,
            ui_distance
        FROM detections
        ORDER BY id DESC
        LIMIT %s OFFSET %s
    """,
        (PAGE_SIZE, offset),
        "all",
    )
    in_memory = display_images.ids()
    for row in rows:
        row["image_available"] = (
            row["id"] in in_memory or detection_image_path(row["id"]).exists()
        )
        # [3차] 촬영 시각이 있으면 촬영 시각을, 없으면 서버 수신 시각을 표시합니다.
        row["shown_time"] = row["captured_at"] or row["capture_time"]
        row["pending"] = row["intrusion_status"] == STATUS_PENDING  # [4차] 얼굴 판별 대기 중
        # [4차 검증] "A:0.3120;B:0.3410" → [("A", "0.3120"), ("B", "0.3410")] (가까운 순)
        row["dist_list"] = [tuple(x.split(":", 1)) for x in (row.get("all_distances") or "").split(";") if ":" in x]
        row["delay_sec"] = None
        if row["captured_at"] and row["capture_time"]:
            delay = (row["capture_time"] - row["captured_at"]).total_seconds()
            if delay >= DELAY_NOTICE_SEC:
                row["delay_sec"] = int(delay)  # 재전송 등으로 늦게 도착한 기록
    pending_total = count_pending()  # [4차] 전체 판별 대기 수 (다른 페이지에 있는 것까지 포함)
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        headers=NO_STORE,
        context={
            "rows": rows,
            "page": page,
            "prev": page > 1,
            "next": offset + PAGE_SIZE < total,
            "keep_days": MAX_KEEP_DAYS,
            "pending_total": pending_total,
            "pi_dropped": load_dropped(),  # [4차] 라즈베리파이 유실 누적 수
            # [4차] 판별 대기가 하나라도 있으면 몇 초마다 자동 새로고침 → 대기 수가 줄고 결과가 채워지는 것이 보임
            "refresh_sec": DASHBOARD_REFRESH_SEC if pending_total else None,
        },
    )


@app.get("/detection-image/{id}")
def detection_image(id: int, boxes: int = 0):
    # RAM에 있으면 RAM에서, 없으면 디스크에서 반환합니다.
    # [4차 검증] boxes=1이면 원본은 그대로 두고, 보여줄 때만 YOLO 사람 박스·얼굴 박스·5개 점을 그려서 반환
    jpeg = display_images.get(id)
    if jpeg is None:
        path = detection_image_path(id)
        if not path.exists():
            raise HTTPException(404, "보관 기간이 지났거나 저장하지 않는 사진입니다.", headers=NO_STORE)
        jpeg = path.read_bytes()
    if boxes:
        row = sql("SELECT person_box, face_box, face_points, face_score, eye_angle FROM detections WHERE id=%s",
                  (id,), "one")
        if row:
            jpeg = draw_boxes(jpeg, row)
    return Response(content=jpeg, media_type="image/jpeg", headers=NO_STORE)


def draw_boxes(jpeg, row):
    """[4차 검증] 사진 위에 판별 근거를 그림
      파랑: YOLO 사람 영역 / 초록: RetinaFace 얼굴 박스 / 빨강: 5개 점(눈2·코·입양끝) / 글자: 얼굴 확률·눈 기울기
    """
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jpeg
    if row.get("person_box"):
        x1, y1, x2, y2 = (int(v) for v in row["person_box"].split(","))
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
    if row.get("face_box"):
        x1, y1, x2, y2 = (int(v) for v in row["face_box"].split(","))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"face {row['face_score'] or 0:.2f} / {row['eye_angle'] or 0:+.0f}deg"
        cv2.putText(img, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    if row.get("face_points"):
        for p in row["face_points"].split(";"):
            x, y = (int(v) for v in p.split(","))
            cv2.circle(img, (x, y), 3, (0, 0, 255), -1)
    ok, out = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out.tobytes() if ok else jpeg


# ==================================================
# 11. 등록자 관리: 등록용 JPG/NPY는 계속 파일로 저장합니다.
# ==================================================
# 서버를 실행한 뒤 Chrome/Edge에서 http://127.0.0.1:8000/persons 로 접속합니다.
@app.get("/persons")
def persons(request: Request):
    rows = sql(
        """
        SELECT
            p.id,
            p.name,
            p.created_at,
            COUNT(i.id) AS image_count
        FROM registered_persons p
        LEFT JOIN registered_images i
        ON i.person_id = p.id
        GROUP BY p.id
        ORDER BY p.id
    """,
        fetch="all",
    )
    return templates.TemplateResponse(request=request, name="persons.html", context={"persons": rows})


async def save_person_images(person_id, files):
    image_dir = REG_DIR / str(person_id) / "images"
    embedding_dir = REG_DIR / str(person_id) / "embeddings"
    image_dir.mkdir(parents=True, exist_ok=True)
    embedding_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for file in files:
        image_path = None
        embedding_path = None
        try:
            # 업로드 바이트를 픽셀 배열로 변환하고 같은 설정으로 ArcFace를 실행합니다.
            image = decode_image(await file.read())
            embedding = get_embedding(image)
            if is_unrecognizable(embedding):
                # [5차] 알아볼 수 없는 사진은 등록하지 않음 (이런 사진이 판별 입력을 끌어당겼던 4차 문제 방지)
                print(f"[등록 제외] {file.filename}: 기준점 거리 {ui_distance(embedding):.4f} < {UI_THRESHOLD}")
                continue
            # 한 이미지의 JPG와 NPY에 같은 고유 파일명을 사용합니다.
            key = uuid.uuid4().hex
            image_path = image_dir / f"{key}.jpg"
            embedding_path = embedding_dir / f"{key}.npy"
            if not cv2.imwrite(str(image_path), image):
                raise OSError("JPG save failed")
            np.save(embedding_path, embedding)
            # 파일 저장 후 소유자 ID와 두 상대 경로를 DB에 자동 기록합니다.
            sql(
                """
                INSERT INTO registered_images
                (
                    person_id,
                    image_path,
                    embedding_path
                )
                VALUES (%s,%s,%s)
            """,
                (person_id, relative_path(image_path), relative_path(embedding_path)),
            )
            saved += 1
        except Exception as e:
            # 실패한 이미지의 파일이 DB에 연결되지 않은 채 남지 않도록 정리합니다.
            for failed_path in (image_path, embedding_path):
                if failed_path is not None:
                    failed_path.unlink(missing_ok=True)
            print("Registration image failed:", e)
        finally:
            await file.close()
    # 다음 판별 요청부터 새 등록 임베딩을 사용할 수 있도록 메모리 목록을 갱신합니다.
    load_face_cache()
    if ui_center is None and saved:
        build_ui_center()  # [5차] 첫 등록: 기준점이 없으면 방금 저장한 사진으로 만듦 (이후 고정)
    return saved


# HTML의 form에 적은 전송 주소와 아래 수신 주소를 같게 설정합니다.
@app.post("/persons/register")
async def register_person(
    name: str = Form(...),  # Form: 웹 입력란에서 전송한 이름을 받음
    files: List[UploadFile] = File(...),  # UploadFile: 업로드한 사진 내용을 읽고 관리
):
    name = name.strip()
    if not name or len(name) > 100:
        raise HTTPException(400, "이름은 1~100자로 입력하세요.")
    try:
        # 이름을 저장하고 DB가 자동 생성한 id를 반환받습니다.
        person_id = sql("INSERT INTO registered_persons(name) VALUES(%s)", (name,))
    except mysql.connector.IntegrityError:
        raise HTTPException(400, "이미 등록된 이름입니다.")
    saved = await save_person_images(person_id, files)
    if saved == 0:
        sql("DELETE FROM registered_persons WHERE id=%s", (person_id,))
        shutil.rmtree(REG_DIR / str(person_id), ignore_errors=True)
        raise HTTPException(400, "유효한 얼굴 이미지가 없어 등록을 취소했습니다.")
    return RedirectResponse("/persons", status_code=303)


@app.get("/persons/{id}")
def person_detail(request: Request, id: int):
    person = sql("SELECT * FROM registered_persons WHERE id=%s", (id,), "one")
    if not person:
        raise HTTPException(404)
    images = sql("SELECT id FROM registered_images WHERE person_id=%s ORDER BY id", (id,), "all")
    return templates.TemplateResponse(
        request=request, name="person_detail.html", context={"person": person, "images": images}
    )


@app.post("/persons/{id}/name")
def rename_person(id: int, name: str = Form(...)):
    name = name.strip()
    if not name or len(name) > 100:
        raise HTTPException(400, "이름은 1~100자로 입력하세요.")
    if not sql("SELECT id FROM registered_persons WHERE id=%s", (id,), "one"):
        raise HTTPException(404, "등록자를 찾을 수 없습니다.")
    try:
        sql("UPDATE registered_persons SET name=%s WHERE id=%s", (name, id))
    except mysql.connector.IntegrityError:
        raise HTTPException(400, "이미 등록된 이름입니다.")
    load_face_cache()
    return RedirectResponse(f"/persons/{id}", status_code=303)


@app.post("/persons/{id}/images")
async def add_images(id: int, files: List[UploadFile] = File(...)):
    if not sql("SELECT id FROM registered_persons WHERE id=%s", (id,), "one"):
        raise HTTPException(404, "등록자를 찾을 수 없습니다.")
    await save_person_images(id, files)
    return RedirectResponse(f"/persons/{id}", status_code=303)


@app.get("/registered-image/{id}")
def registered_image(id: int):
    row = sql("SELECT image_path FROM registered_images WHERE id=%s", (id,), "one")
    if not row:
        raise HTTPException(404)
    path = BASE / row["image_path"]
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.post("/registered-image/{id}/delete")
def delete_registered_image(id: int):
    row = sql(
        "SELECT person_id, image_path, embedding_path FROM registered_images WHERE id=%s",
        (id,),
        "one",
    )
    if not row:
        raise HTTPException(404)
    sql("DELETE FROM registered_images WHERE id=%s", (id,))
    for key in ("image_path", "embedding_path"):
        path = BASE / row[key]
        if path.exists():
            path.unlink()
    load_face_cache()
    return RedirectResponse(f"/persons/{row['person_id']}", status_code=303)


@app.post("/persons/{id}/delete")
def delete_person(id: int):
    if not sql("SELECT id FROM registered_persons WHERE id=%s", (id,), "one"):
        raise HTTPException(404, "등록자를 찾을 수 없습니다.")
    sql("DELETE FROM registered_persons WHERE id=%s", (id,))
    shutil.rmtree(REG_DIR / str(id), ignore_errors=True)
    load_face_cache()
    return RedirectResponse("/persons", status_code=303)


# ==================================================
# 12. 실제 입력 판별: 중복 확인 → YOLO → 사람 crop → 얼굴 검출·ArcFace → Top-1 비교 → 저장
#     응답 코드의 의미 (라즈베리파이가 재전송 여부를 정하는 기준)
#       200      : 처리 끝 (저장됨 / 재전송이라 처음 결과 반환 / 사람 없음) → 대기열에서 삭제
#       400·413·415·422 : 사진이나 요청 형식이 잘못됨 → 다시 보내도 같으므로 재전송하지 않음
#       500      : 서버 내부 오류(DB·모델) → 횟수 제한을 두고 재전송
# ==================================================
@app.post(
    "/upload",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "capture_id": {"type": "string", "format": "uuid"},
                            "captured_at": {"type": "string"},
                            "sharpness": {"type": "number"},
                        },
                    }
                }
            },
        }
    },
)
async def upload(request: Request):
    image_bytes, fields = await read_detection_upload(request)
    # [속도·응답성] 판별은 CPU를 수 초 쓰므로 별도 스레드에서 실행합니다.
    # async 함수 안에서 바로 실행하면 판별하는 동안 대시보드 등 다른 화면 요청이 모두 멈춥니다.
    return await run_in_threadpool(process_upload, image_bytes, fields)


# [4차] 라즈베리파이 유실 수: 파이가 매 전송마다 누적값을 보내면 파일에 저장 → 서버를 재시작해도 유지
DROPPED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pi_dropped.txt")


def save_dropped(value):
    try:
        n = int(value)
    except (TypeError, ValueError):
        return  # 옛 파이 코드는 값을 안 보냄 → 무시
    if n != load_dropped():
        with open(DROPPED_FILE, "w", encoding="utf-8") as f:
            f.write(str(n))
        print(f"[유실 기록] 라즈베리파이 상한 초과 누적 {n}장")


def load_dropped():
    try:
        with open(DROPPED_FILE, encoding="utf-8") as f:
            return int(f.read())
    except (OSError, ValueError):
        return 0


def log_timing(t0, t_yolo, t_face=None, t_db=None, note=""):
    """[속도 측정] 단계별 처리 시간 출력 → 어디가 느린지 확인"""
    parts = [f"YOLO {t_yolo - t0:.2f}s"]
    if t_face:
        parts.append(f"얼굴(RetinaFace+ArcFace) {t_face - t_yolo:.2f}s")
    if t_db:
        parts.append(f"DB {t_db - t_face:.2f}s")
    end = time.perf_counter()
    print(f"[처리 시간] {' / '.join(parts)} / 합계 {end - t0:.2f}s {note}")


def process_upload(image_bytes, fields):
    """[4차] 사람 탐지까지만 하고 바로 저장·응답합니다. 얼굴 판별은 판별 담당(judge_worker)이 순서대로 합니다.

    흐름: 중복 확인 → YOLO(약 0.1초) → 사람 없음: 버림 / 사람 있음: 사진·기록을 '판별 중'으로 저장 → 응답
    → 라즈베리파이는 판별(약 2초)을 기다리지 않고 다음 사진을 보낼 수 있어 대기열이 빨리 비워짐
    """
    t0 = time.perf_counter()
    save_dropped(fields.get("dropped_full"))  # [4차] 파이가 보낸 유실 누적 수 저장
    capture_id, captured_at, sharpness = parse_upload_fields(fields)

    # ① 중복 확인: 이미 받은 번호면 다시 처리하지 않고 처음 기록을 돌려줍니다.
    if capture_id:
        existing = find_detection(capture_id)
        if existing:
            # [4차 검증] 재전송된 사진을 막았다는 근거를 로그로 남김 (패킷 손실 시험에서 횟수 집계)
            print(f"[중복 차단] id={existing['id']} capture={capture_id[:8]} → 다시 저장하지 않음")
            return detection_response(existing, duplicate=True)

    # ② 사람 탐지 (YOLO 전용 잠금: 얼굴 판별이 진행 중이어도 기다리지 않음)
    try:
        image = decode_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, "올바른 이미지 파일이 아닙니다.") from exc
    with yolo_lock:
        result = yolo.predict(image, classes=[0], conf=YOLO_CONF, verbose=False)[0]
    person_crop, yolo_conf, box = crop_person(image, result, padding=0.10)
    t_yolo = time.perf_counter()
    if person_crop is None:
        log_timing(t0, t_yolo, note="(사람 없음)")
        # 사람이 없는 사진은 기록하지 않습니다(1학기 설계). 처리는 끝났으므로 200으로 응답합니다.
        return {"saved": False, "reason": "person_not_detected", "capture_id": capture_id}

    # ③ 기록 저장: 상태는 '판별 중'. 저장이 끝나야 200을 응답하므로, 저장 실패는 500 → 라즈베리파이가 다시 보냄
    try:
        detection_id = sql(
            """INSERT INTO detections
               (capture_id, captured_at, intrusion_status, yolo_confidence, sharpness, person_box)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            (capture_id, captured_at, STATUS_PENDING, yolo_conf, sharpness, ",".join(map(str, box))),
        )
    except mysql.connector.IntegrityError:
        # 같은 번호가 거의 동시에 두 번 도착한 경우: 먼저 저장된 기록을 돌려줍니다.
        existing = find_detection(capture_id) if capture_id else None
        if existing:
            print(f"[중복 차단] id={existing['id']} capture={capture_id[:8]} (동시 도착) → 다시 저장하지 않음")
            return detection_response(existing, duplicate=True)
        raise

    # ④ 사진 저장: 디스크(판별 담당이 읽음, 재시작 후에도 남음) + RAM(대시보드 빠른 표시)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    jpeg = encoded.tobytes() if ok else None
    in_memory = display_images.put(detection_id, jpeg) if jpeg else False
    on_disk = save_detection_image(detection_id, STATUS_PENDING, jpeg) if jpeg else False
    row = {"id": detection_id, "capture_id": capture_id, "intrusion_status": STATUS_PENDING,
           "person_box": ",".join(map(str, box)), "yolo_confidence": yolo_conf}

    if LEGACY_MODE or not on_disk:
        # [실험용 --legacy] 또는 디스크 저장 실패(나중에 사진을 못 읽음) → 이 자리에서 바로 판별
        status = judge_detection(row, image=image)
        log_timing(t0, t_yolo, note=f"→ {status or '기록 안 함'} (즉시 판별)")
        if status is None:  # legacy: 얼굴 미검출 → 기록 삭제
            return {"saved": False, "reason": "face_not_detected", "capture_id": capture_id}
        return detection_response(find_detection_by_id(detection_id), image_available=in_memory or on_disk)

    judge_wakeup.set()  # 판별 담당 깨우기
    log_timing(t0, t_yolo, note=f"→ 판별 중 (대기 {count_pending()}장)")
    return detection_response(row, image_available=in_memory or on_disk)


def find_detection_by_id(detection_id):
    return sql("SELECT * FROM detections WHERE id=%s", (detection_id,), "one")


def count_pending():
    return sql("SELECT COUNT(*) AS n FROM detections WHERE intrusion_status=%s",
               (STATUS_PENDING,), "one")["n"]


def load_detection_image(detection_id):
    """판별할 사진을 디스크(우선) 또는 RAM에서 읽어 픽셀 배열로 반환. 없으면 None."""
    path = detection_image_path(detection_id)
    data = path.read_bytes() if path.exists() else display_images.get(detection_id)
    if data is None:
        return None
    try:
        return decode_image(data)
    except ValueError:
        return None


def judge_detection(row, image=None):
    """[4차] '판별 중' 기록 1건의 얼굴을 판별해 결과를 DB에 채웁니다. 최종 상태를 반환.

    legacy 모드에서 얼굴을 못 찾으면 기록·사진을 지우고 None을 반환합니다(적용 전 동작 재현).
    """
    t0 = time.perf_counter()
    detection_id = row["id"]
    if image is None:
        image = load_detection_image(detection_id)
    person_id = person_name = distance = second_name = second_distance = None
    face_box = face_points = face_score = eye_angle = first_name = all_distances = None  # [4차 검증] 판별 근거
    ui_dist = None  # [5차] 기준점과의 거리
    if image is None:
        status = STATUS_UNKNOWN  # 사진을 잃어버린 경우: 사람은 있었으므로 기록은 남기고 판별만 보류
        print(f"[판별] id={detection_id} 사진 없음 → 판별불가")
    else:
        x1, y1, x2, y2 = (int(v) for v in row["person_box"].split(","))
        crop = image[y1:y2, x1:x2]  # 업로드 때와 같은 사람 영역
        face = None
        try:
            if FACE_DETECTOR == "retinaface":
                embedding, face = get_embedding_and_face(crop)  # 얼굴 박스·5개 점도 함께 받음
            else:
                embedding = get_embedding(crop)
        except ValueError as exc:
            if LEGACY_MODE:
                print("Face not detected → (legacy) 기록 안 함:", exc)
                sql("DELETE FROM detections WHERE id=%s", (detection_id,))
                detection_image_path(detection_id).unlink(missing_ok=True)
                return None
            print("Face not detected → 판별불가:", exc)
            status = STATUS_UNKNOWN
        else:
            status, person_id, person_name, distance, second_name, second_distance = recognize(embedding)
            ui_dist = ui_distance(embedding)
            ranked = rank_registrants(embedding)
            first_name = ranked[0][1][0] if ranked else None  # 1순위 이름 (판별불가여도 확인용으로 남김)
            all_distances = ";".join(f"{name}:{d:.4f}" for _, (name, d) in ranked)  # 등록자 전원과의 거리
            if face is not None:  # [4차 검증] 얼굴 위치를 전체 사진 기준으로 저장 → 대시보드에서 박스로 그림
                face_box, face_points, face_score, eye_angle = face_info(face, x1, y1)
    sql(
        """UPDATE detections SET intrusion_status=%s, matched_person_id=%s, matched_person_name=%s,
               face_distance=%s, second_distance=%s, second_person_name=%s,
               face_box=%s, face_points=%s, face_score=%s, eye_angle=%s, first_person_name=%s, all_distances=%s,
               ui_distance=%s
           WHERE id=%s""",
        (status, person_id, person_name, distance, second_distance, second_name,
         face_box, face_points, face_score, eye_angle, first_name, all_distances, ui_dist, detection_id),
    )
    if status not in KEEP_IMAGE_STATUSES:  # 판별 결과가 보관 대상이 아니면 디스크 사진 삭제
        detection_image_path(detection_id).unlink(missing_ok=True)
    print(f"[판별] id={detection_id} 얼굴 {time.perf_counter() - t0:.2f}s → {status}")
    return status


judge_wakeup = threading.Event()  # 새 사진이 저장되면 판별 담당을 깨움
judge_stop = threading.Event()  # 서버 종료 시 판별 담당을 멈춤


def judge_worker():
    """[4차] 판별 담당: '판별 중' 기록을 오래된 것부터 하나씩 판별합니다.

    서버가 판별 도중 꺼져도 기록은 '판별 중'으로 DB에, 사진은 디스크에 남아 있으므로
    다시 켜면 이 함수가 남은 것부터 이어서 판별합니다.
    """
    while not judge_stop.is_set():
        try:
            row = sql(
                "SELECT id, person_box FROM detections WHERE intrusion_status=%s ORDER BY id LIMIT 1",
                (STATUS_PENDING,), "one",
            )
        except Exception as e:  # DB 일시 오류 → 잠시 뒤 다시
            print("[판별] DB 조회 실패, 5초 뒤 재시도:", e)
            judge_stop.wait(5)
            continue
        if row is None:  # 판별할 것이 없음 → 새 사진이 오거나 1초가 지날 때까지 대기
            judge_wakeup.wait(1.0)
            judge_wakeup.clear()
            continue
        try:
            judge_detection(row)
        except Exception as e:  # 예상치 못한 오류: 상태는 '판별 중' 그대로 → 5초 뒤 다시 시도
            print(f"[판별] id={row['id']} 오류, 5초 뒤 재시도:", e)
            judge_stop.wait(5)


# ==================================================
# 13. 실행·확인 보조 명령: 서버의 설정과 DB 연결 코드를 그대로 사용
# ==================================================
def check_db():
    required = {
        "registered_persons": {"id", "name", "created_at"},
        "registered_images": {"id", "person_id", "image_path", "embedding_path"},
        "detections": {
            "id",
            "capture_time",
            "intrusion_status",
            "matched_person_id",
            "matched_person_name",
            "yolo_confidence",
            "face_distance",
            "capture_id",  # [3차]
            "captured_at",  # [3차]
            "sharpness",  # [3차]
            "second_distance",  # [3차] 1·2순위 차이 규칙 근거
            "second_person_name",
        },
    }
    # 1) 폴더·파일 경로 확인 (config.py의 값)
    print("[경로]")
    for label, path in (
        ("서버 폴더", BASE),
        ("등록 사진·임베딩", REG_DIR),
        ("판별 사진 보관", DETECTION_IMAGE_DIR),
        ("웹 화면 HTML", TEMPLATES_DIR),
        ("YOLO 모델", YOLO_MODEL_PATH),
    ):
        state = "있음" if path.exists() else "없음"
        print(f"  {label:12} {state:3} {path}")

    # 2) MySQL 접속과 테이블 구조 확인
    c = conn(False)
    c.close()
    print(f"[MySQL] 접속 OK: {DB['user']}@{DB['host']}:{DB['port']} / DB {DB['database']}")
    for table, names in required.items():
        columns = sql(
            """SELECT COLUMN_NAME AS name, IS_NULLABLE AS nullable
            FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s""",
            (DB["database"], table),
            "all",
        )
        existing = {row["name"] for row in columns}
        if names - existing:
            raise RuntimeError(f"{table}: missing columns {sorted(names - existing)} → --init-db 실행")
        if table == "detections":
            old_path = next((row for row in columns if row["name"] == "image_path"), None)
            if old_path and old_path["nullable"] != "YES":
                raise RuntimeError(
                    "기존 detections.image_path가 NOT NULL입니다. "
                    "ALTER TABLE detections MODIFY image_path VARCHAR(255) NULL; 을 먼저 실행하세요."
                )
        print(f"  {table}: 구조 OK")

    # 3) DB에 적힌 등록 사진·임베딩 경로가 실제 파일로 있는지 확인
    rows = sql("SELECT id, image_path, embedding_path FROM registered_images", fetch="all")
    missing = [
        r["id"]
        for r in rows
        if not (BASE / r["image_path"]).exists() or not (BASE / r["embedding_path"]).exists()
    ]
    print(f"[등록 파일] DB 기록 {len(rows)}건 중 파일 없음 {len(missing)}건")

    # 4) [3차] 같은 촬영 번호가 두 번 이상 저장된 기록 (0건이어야 정상)
    dup = sql(
        """SELECT COUNT(*) AS n FROM (SELECT capture_id FROM detections
           WHERE capture_id IS NOT NULL GROUP BY capture_id HAVING COUNT(*) > 1) d""",
        fetch="one",
    )["n"]
    print(f"[중복 기록] 같은 촬영 번호로 2번 이상 저장: {dup}건")


def registered_folders(person_id=None, open_folder=False):
    if person_id is None:
        row = sql("SELECT id FROM registered_persons ORDER BY id DESC LIMIT 1", fetch="one")
        if not row:
            raise RuntimeError("먼저 웹에서 등록자를 추가하세요.")
        person_id = row["id"]
    for name in ("images", "embeddings"):
        folder = REG_DIR / str(person_id) / name
        print(folder)
        if not folder.is_dir():
            raise RuntimeError("등록 폴더가 없습니다. JPG/NPY와 DB 경로를 확인하세요.")
        if open_folder:
            if os.name == "nt":
                os.startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])


def rebuild_embeddings():
    """저장된 등록 JPG로 NPY를 현재 설정(RetinaFace + align)으로 다시 만듭니다."""
    rows = sql(
        "SELECT id, person_id, image_path, embedding_path FROM registered_images ORDER BY id",
        fetch="all",
    )
    updated, failed = 0, []
    for row in rows:
        try:
            image = cv2.imread(str(BASE / row["image_path"]))
            if image is None:
                raise ValueError("JPG read failed")
            np.save(BASE / row["embedding_path"], get_embedding(image))  # 같은 경로에 덮어쓰기
            updated += 1
        except Exception as e:
            failed.append((row["id"], row["person_id"], str(e)[:60]))
    print(f"NPY 재생성: 성공 {updated}장 / 실패 {len(failed)}장 (전체 {len(rows)}장)")
    UI_CENTER_PATH.unlink(missing_ok=True)  # [5차] 검출·정렬 설정이 바뀌었으므로 기준점도 다음 서버 시작 때 다시 만듦
    print("기준점 파일 삭제 → 다음 서버 시작 때 새 설정으로 다시 만듭니다.")
    for image_id, person_id, reason in failed:
        # 실패한 사진은 이전 설정의 NPY가 남아 있으므로 웹 상세 화면에서 삭제하세요.
        print(f"  실패 image_id={image_id} (person_id={person_id}): {reason}")


def check_registered_ui(remove=False):
    """[5차] 이미 등록된 사진 중 기준점과 기준값보다 가까운(알아볼 수 없는) 사진을 찾음.
    저장된 NPY만 읽으므로 모델을 띄우지 않아 몇 초면 끝남. remove=True면 DB와 JPG·NPY를 지움.
    기준점은 다시 만들지 않음(절반만으로 만들어도 0.0012 차이 → 고정)."""
    if not UI_CENTER_PATH.exists():
        print("기준점 파일이 없습니다. 서버를 한 번 실행해 기준점을 먼저 만드세요.")
        return
    if UI_THRESHOLD is None:
        print("config.py의 UI_THRESHOLD가 None입니다. 0.15로 바꾼 뒤 다시 실행하세요.")
        return
    global ui_center
    ui_center = np.load(UI_CENTER_PATH, allow_pickle=False).astype(np.float32)
    rows = sql(
        "SELECT id, person_id, image_path, embedding_path FROM registered_images ORDER BY id",
        fetch="all",
    )
    found = []
    for row in rows:
        path = BASE / row["embedding_path"]
        if not path.exists():
            continue
        d = ui_distance(np.load(path, allow_pickle=False).astype(np.float32))
        if d < UI_THRESHOLD:
            found.append((row, d))
    print(f"등록 사진 {len(rows)}장 중 기준점 거리 < {UI_THRESHOLD}: {len(found)}장")
    for row, d in found:
        print(f"  image_id={row['id']} person_id={row['person_id']} 거리 {d:.4f}  {row['image_path']}")
    if not remove or not found:
        if found:
            print("지우려면: python main.py --remove-unrecognizable")
        return
    for row, _ in found:
        sql("DELETE FROM registered_images WHERE id=%s", (row["id"],))
        for key in ("image_path", "embedding_path"):
            path = BASE / row[key]
            if path.exists():
                path.unlink()
    print(f"{len(found)}장 삭제 완료 (기준점은 그대로 유지)")


def clear_detections():
    """[시험 사이 정리] 판별 기록과 판별 사진만 지움 (등록자는 유지)"""
    sql("DELETE FROM detections")
    sql("ALTER TABLE detections AUTO_INCREMENT = 1")  # 기록 번호를 1부터 다시 시작
    if DETECTION_IMAGE_DIR.exists():
        shutil.rmtree(DETECTION_IMAGE_DIR)
    DETECTION_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    print("판별 기록·판별 사진 삭제 완료 (등록자는 그대로)")


def reset_all():
    """[전체 초기화] DB(face_system)를 지우고 등록 사진·판별 사진 폴더를 비운 뒤 빈 테이블을 다시 만듦"""
    c = conn(False)
    cur = c.cursor()
    cur.execute("DROP DATABASE IF EXISTS face_system")
    cur.close()
    c.close()
    for folder in (REGISTERED_DIR, DETECTION_IMAGE_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
    init_db()
    UI_CENTER_PATH.unlink(missing_ok=True)  # [5차] 등록 사진이 모두 지워졌으므로 기준점도 삭제 → 첫 등록 때 새로 만듦
    print("전체 초기화 완료: 등록자 0명, 판별 기록 0건, 사진 폴더 비움")


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--init-db", action="store_true")
    actions.add_argument("--check-db", action="store_true")
    actions.add_argument("--prepare-models", action="store_true")
    actions.add_argument("--open-registered-folders", action="store_true")
    actions.add_argument("--show-registered-folders", action="store_true")
    actions.add_argument("--rebuild-embeddings", action="store_true")  # 설정 변경 후 NPY 재생성
    actions.add_argument("--clear-detections", action="store_true")  # 판별 기록·사진만 삭제
    actions.add_argument("--reset-all", action="store_true")  # DB·등록·판별 사진 전체 삭제
    actions.add_argument("--check-registered-ui", action="store_true")  # [5차] 알아볼 수 없는 등록 사진 목록
    actions.add_argument("--remove-unrecognizable", action="store_true")  # [5차] 위 사진 삭제
    parser.add_argument("--person-id", type=int)
    parser.add_argument("--host", default=SERVER_HOST)
    parser.add_argument("--port", default=SERVER_PORT, type=int)
    # [실험용] 3차 '적용 전' 측정: 얼굴 미검출 사진을 기록하지 않던 기존 동작으로 실행
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    global LEGACY_MODE
    LEGACY_MODE = args.legacy
    if LEGACY_MODE:
        print("※ legacy 모드: 얼굴 미검출 사진은 기록하지 않음 (적용 전 측정용)")
    if args.init_db:
        init_db()
        check_db()
    elif args.check_db:
        check_db()
    elif args.prepare_models:
        init_models()
        print("YOLO / ArcFace / RetinaFace models ready")
    elif args.open_registered_folders or args.show_registered_folders:
        registered_folders(args.person_id, args.open_registered_folders)
    elif args.rebuild_embeddings:
        rebuild_embeddings()
    elif args.clear_detections:
        clear_detections()
    elif args.reset_all:
        reset_all()
    elif args.check_registered_ui or args.remove_unrecognizable:
        check_registered_ui(remove=args.remove_unrecognizable)
    else:
        # RAM 사진은 프로세스 간 공유하지 않으므로 workers/reload를 늘리지 않습니다.
        uvicorn.run(app, host=args.host, port=args.port, reload=False, workers=1)


if __name__ == "__main__":
    run_cli()
