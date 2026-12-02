# -*- coding: utf-8 -*-
"""라즈베리파이 촬영·전송 프로그램 (3차: 흔들림 줄이기 + 기록 유실 방지)

실행:            python3 pi_client.py
선명도 측정:     python3 pi_client.py --measure-sharpness   (BLUR_THRESHOLD 정할 때)
대기열 확인:     python3 pi_client.py --queue-status

동작 개요
  [촬영 스레드] 움직임 감지 → 1초 동안 프레임을 모아 가장 선명한 1장 선택
               → 고유 번호(UUID)·촬영 시각을 붙여 SQLite 대기열에 먼저 저장
  [전송 스레드] 대기열에서 가장 오래된 사진부터 서버로 전송
               → 성공(200)하면 대기열에서 삭제, 실패하면 남겨 두고 기다렸다 재전송
  두 일을 서로 다른 스레드가 하므로, 서버가 꺼져 재전송을 기다리는 동안에도 촬영은 계속됩니다.
"""

import argparse
import random
import shutil
import sqlite3
import statistics
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import requests

# ==================================================
# 1. 설정
# ==================================================
# 노트북(서버) 주소. 노트북 IP가 바뀌면 전송이 계속 실패하므로 공유기에서 IP를 고정하세요.
SERVER_URL = "http://<SERVER_IP>:8000/upload"  # <SERVER_IP>를 노트북 IP로 바꿔서 사용 (cmd에서 ipconfig로 확인)

CAMERA_INDEX = 0  # 웹캠 번호 (보통 0)
FRAME_WIDTH, FRAME_HEIGHT = 640, 480  # 1학기와 같은 해상도

# 움직임 감지: 1학기 기준 유지 (바뀐 픽셀 수 > 3000 = 화면의 약 1%)
MOTION_PIXEL_THRESHOLD = 3000
DIFF_THRESHOLD = 25  # 두 프레임의 밝기 차이가 이 값보다 크면 '바뀐 픽셀'로 셈

# 흔들림 줄이기: 움직임이 감지되면 이 시간 동안 프레임을 모아 가장 선명한 1장을 고름
EVENT_WINDOW_SEC = 1.0
# 한 번 촬영한 뒤 이 시간 동안은 새 움직임을 무시 (1학기 SEND_INTERVAL = 3초와 같은 역할)
# 사람이 계속 움직일 때 사진이 1초마다 쌓여 서버 판별(장당 수 초)이 밀리는 것을 막음
EVENT_COOLDOWN_SEC = 3.0
# 선명도 기준 (Laplacian 분산). 카메라·조명마다 다르므로 --measure-sharpness로 측정해서 정합니다.
BLUR_THRESHOLD = 100.0
# 모은 프레임이 모두 기준보다 흐리면 한 번 더 모아 봄 (그래도 흐리면 가장 선명한 것을 그대로 보냄)
MAX_EXTRA_WINDOWS = 1
JPEG_QUALITY = 90

# 대기열 (SD카드)
QUEUE_DB = Path(__file__).resolve().with_name("upload_queue.db")
MAX_QUEUE_ITEMS = 300  # 대기열 최대 장수 (약 300 × 54KB ≈ 16MB) → 많이 쌓일수록 복구 후 전송·판별이 길어지므로 짧은 장애만 담음
MIN_FREE_MB = 200  # SD카드 여유 공간이 이보다 작으면 새 사진을 넣지 않음

# 전송
CONNECT_TIMEOUT = 3  # 서버 연결을 기다리는 시간(초)
READ_TIMEOUT = 60  # 판별 결과를 기다리는 시간(초). YOLO·RetinaFace·ArcFace를 거치므로 넉넉히
BACKOFF_BASE = 1.0  # 재시도 대기 시간의 시작값(초)
BACKOFF_CAP = 60.0  # 재시도 대기 시간의 상한(초)
MAX_SERVER_ERROR_ATTEMPTS = 10  # 서버가 응답은 하는데 오류(500)만 낼 때의 재시도 상한

stop_event = threading.Event()  # Ctrl+C를 누르면 두 스레드를 함께 멈추는 신호
new_photo_event = threading.Event()  # 새 사진이 저장되면 전송 스레드를 바로 깨우는 신호 (기다림 없이 즉시 전송)


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# ==================================================
# 2. 선명도 계산 (흔들림 판단)
#    Laplacian은 밝기가 급하게 바뀌는 곳(윤곽)을 찾는 연산입니다.
#    선명한 사진은 윤곽이 뚜렷해 결과의 분산이 크고, 흔들린 사진은 윤곽이 번져 분산이 작습니다.
# ==================================================
def sharpness_of(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ==================================================
# 3. 대기열 (SQLite): 보내기 전에 먼저 저장 → 전송에 성공하면 삭제
#    SQLite는 저장 도중 전원이 꺼져도 '모두 저장 또는 전혀 저장 안 됨'으로 처리해
#    반쯤 저장된 사진이 남지 않습니다.
# ==================================================
def open_queue():
    db = sqlite3.connect(QUEUE_DB, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")  # 촬영 스레드와 전송 스레드가 동시에 읽고 쓸 수 있게 함
    db.execute("PRAGMA synchronous=FULL")  # 저장할 때마다 SD카드에 확실히 기록 (전원 차단 대비)
    db.execute(
        """CREATE TABLE IF NOT EXISTS queue (
               capture_id  TEXT PRIMARY KEY,   -- 촬영 고유 번호 (서버 중복 방지용)
               captured_at TEXT NOT NULL,      -- 촬영 시각
               sharpness   REAL,               -- 선명도
               jpeg        BLOB NOT NULL,      -- 사진
               attempts    INTEGER DEFAULT 0,  -- 서버 오류(500)로 실패한 횟수
               next_try    REAL NOT NULL,      -- 다음 전송 시도 시각 (time.time())
               last_error  TEXT
           )"""
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS failed (  -- 다시 보내도 안 되는 사진 (사람이 확인)
               capture_id TEXT PRIMARY KEY, captured_at TEXT, sharpness REAL, jpeg BLOB,
               reason TEXT, failed_at TEXT
           )"""
    )
    db.execute("CREATE TABLE IF NOT EXISTS stats (key TEXT PRIMARY KEY, value INTEGER)")
    db.commit()
    return db


def add_stat(db, key, amount=1):
    db.execute(
        "INSERT INTO stats(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
        (key, amount),
    )
    db.commit()


def read_dropped():
    """[4차] 상한 초과로 저장 못 한 누적 장수 (전송 스레드에서 짧게 따로 열어 읽음)"""
    try:
        db = sqlite3.connect(QUEUE_DB, timeout=5)
        row = db.execute("SELECT value FROM stats WHERE key='dropped_full'").fetchone()
        db.close()
        return row[0] if row else 0
    except sqlite3.Error:
        return 0  # 읽기 실패해도 사진 전송은 계속


def enqueue(db, frame, sharpness, captured_at):
    """사진을 대기열에 저장합니다. 공간이 부족하면 저장하지 않고 개수를 셉니다."""
    count = db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
    free_mb = shutil.disk_usage(QUEUE_DB.parent).free / 1024 / 1024
    if count >= MAX_QUEUE_ITEMS or free_mb < MIN_FREE_MB:
        add_stat(db, "dropped_full")
        log(f"⚠ 대기열 가득 참 (대기 {count}장, 여유 {free_mb:.0f}MB) → 이 사진은 저장하지 못함")
        return None
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        log("JPEG 변환 실패")
        return None
    capture_id = str(uuid.uuid4())  # 무작위 고유 번호: 장치·시간이 달라도 겹치지 않음
    t0 = time.perf_counter()  # [4차 측정] SQLite 저장에 걸린 시간
    db.execute(
        "INSERT INTO queue(capture_id, captured_at, sharpness, jpeg, next_try) VALUES(?,?,?,?,?)",
        (capture_id, captured_at, sharpness, encoded.tobytes(), time.time()),
    )
    db.commit()  # 여기까지 끝나야 '저장됨' → 이후 전원이 꺼져도 사진이 남음
    log(f"[저장 시간] {(time.perf_counter() - t0) * 1000:.1f} ms ({len(encoded) / 1024:.0f}KB)")
    new_photo_event.set()  # 전송 스레드를 바로 깨움 → 0.5초 대기 없이 즉시 전송
    add_stat(db, "captured")
    return capture_id


# ==================================================
# 4. 촬영 스레드: 움직임 감지 → 가장 선명한 프레임 선택 → 대기열 저장
# ==================================================
def open_camera(source):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 오래된 프레임이 쌓이지 않게 (지원하는 카메라만 적용)
    return cap


def motion_gray(frame):
    """움직임 비교용: 흑백 + 약한 흐림으로 카메라 잡음을 줄입니다."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


def motion_mask(prev_gray, gray):
    """두 흑백 프레임에서 밝기가 크게 바뀐 픽셀을 흰색(255)으로 표시한 마스크."""
    diff = cv2.absdiff(prev_gray, gray)
    _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    return mask


def changed_pixels(prev_gray, gray):
    return int(cv2.countNonZero(motion_mask(prev_gray, gray)))


def moving_region(ref_gray, frame):
    """움직임 전 장면(ref_gray)과 비교해, 바뀐 영역의 사각형 (x, y, w, h)를 돌려줍니다.
    바뀐 픽셀이 기준 이하이면 None → 움직인 물체(사람)가 화면에 없는 프레임."""
    mask = motion_mask(ref_gray, motion_gray(frame))
    if cv2.countNonZero(mask) <= MOTION_PIXEL_THRESHOLD:
        return None
    return cv2.boundingRect(mask)  # 바뀐 픽셀을 모두 감싸는 가장 작은 사각형


def region_sharpness(frame, rect):
    """움직인 영역 안에서만 선명도를 잽니다. (화면 전체로 재면 배경이 점수를 좌우함)"""
    x, y, w, h = rect
    return sharpness_of(frame[y:y + h, x:x + w])


def pick_sharpest(cap, first_frame, ref_gray):
    """움직임이 감지된 뒤 EVENT_WINDOW_SEC 동안 프레임을 모아, 움직인 영역이 가장 선명한 것을 고릅니다.

    - 움직인 물체가 화면에 남아 있는 프레임만 후보로 씁니다.
      (사람이 지나간 뒤의 배경 프레임은 선명해도 사람이 없으므로 제외)
    - 선명도는 움직인 영역(사람이 있는 곳)만으로 잽니다.
    - 모두 기준보다 흐리면 MAX_EXTRA_WINDOWS번 더 모읍니다.
      그래도 흐리면 가장 선명한 후보를 그대로 돌려줍니다. (흐려도 침입 기록을 버리지 않기 위해)
    """
    best_frame, best_time = first_frame, datetime.now()
    rect = moving_region(ref_gray, first_frame)
    best_score = region_sharpness(first_frame, rect) if rect else 0.0  # 처음 프레임이 기본값
    total, candidates = 1, 1 if rect else 0
    for window in range(1 + MAX_EXTRA_WINDOWS):
        end = time.monotonic() + EVENT_WINDOW_SEC
        while time.monotonic() < end and not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            rect = moving_region(ref_gray, frame)
            if rect is None:
                continue  # 움직인 물체가 없는 프레임은 후보에서 제외
            candidates += 1
            score = region_sharpness(frame, rect)
            if score > best_score:
                best_frame, best_score, best_time = frame, score, datetime.now()
        if best_score >= BLUR_THRESHOLD:
            break  # 기준을 넘는 프레임을 찾았으면 더 모으지 않음
    return best_frame, best_score, best_time, total, candidates


def send_direct(frame):
    """[실험용 --legacy] 3차 적용 전 동작 재현: 대기열 없이 바로 1번 보내고, 실패하면 그대로 버림"""
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    try:
        r = requests.post(SERVER_URL, files={"file": ("capture.jpg", encoded.tobytes(), "image/jpeg")},
                          timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        log(f"(legacy) 전송 HTTP {r.status_code}")
    except requests.RequestException as e:
        log(f"(legacy) 전송 실패 → 사진 유실: {type(e).__name__}")


def capture_loop(source, legacy=False):
    db = open_queue()
    cap = open_camera(source)
    prev = None
    last_shot = 0.0  # 마지막 촬영 시각 (쿨다운 계산용)
    log("촬영 시작")
    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            if isinstance(source, str):  # 시험용 동영상 파일이 끝난 경우
                log("동영상 끝 → 촬영 종료")
                break
            log("카메라에서 프레임을 읽지 못함 → 1초 뒤 카메라를 다시 엶")
            cap.release()
            time.sleep(1)
            cap = open_camera(source)
            prev = None
            continue
        gray = motion_gray(frame)
        if prev is None:
            prev = gray
            continue
        moved = changed_pixels(prev, gray)
        ref = prev  # 움직임이 생기기 직전 장면: 이후 프레임에서 '움직인 영역'을 찾는 기준
        prev = gray
        if moved <= MOTION_PIXEL_THRESHOLD:
            continue
        if time.time() - last_shot < EVENT_COOLDOWN_SEC:
            continue  # 방금 찍었으면 쉬는 중: 같은 움직임을 여러 장으로 쪼개지 않음
        best, score, shot_time, total, candidates = pick_sharpest(cap, frame, ref)
        last_shot = time.time()
        state = "선명" if score >= BLUR_THRESHOLD else "흐림(기준 미만이지만 기록 보존을 위해 저장)"
        if legacy:
            log(f"움직임 {moved}px → 바로 전송 (legacy)")
            send_direct(best)
            prev = None
            continue
        try:
            capture_id = enqueue(db, best, score, shot_time.strftime("%Y-%m-%d %H:%M:%S"))
        except sqlite3.Error as e:
            log(f"⚠ 대기열 저장 실패: {e}")
            capture_id = None
        if capture_id:
            log(f"움직임 {moved}px → {total}장(사람 있는 후보 {candidates}장) 중 선명도 {score:.1f} "
                f"{state} → 대기열 저장 {capture_id[:8]}")
        prev = None  # 모으는 동안 장면이 바뀌었으므로 비교 기준을 새로 잡음
    cap.release()
    db.close()


# ==================================================
# 5. 전송 스레드: 대기열의 오래된 사진부터 전송 → 결과에 따라 삭제·대기·제외
# ==================================================
def backoff_delay(failures):
    """지수 백오프 + 지터: 실패할수록 대기 시간을 2배씩 늘리고(상한 있음), 그 안에서 무작위로 고름.
    여러 장치가 동시에 다시 몰리지 않게 하는 방법입니다."""
    return random.uniform(0, min(BACKOFF_CAP, BACKOFF_BASE * (2 ** failures)))


def send_one(item):
    """사진 1장을 전송하고 결과를 'ok' / 'reject' / 'server_error' / 'unreachable'로 돌려줍니다."""
    capture_id, captured_at, sharpness, jpeg = item
    try:
        response = requests.post(
            SERVER_URL,
            files={"file": (f"{capture_id}.jpg", jpeg, "image/jpeg")},
            data={
                "capture_id": capture_id,
                "captured_at": captured_at,
                "sharpness": f"{sharpness:.2f}",
                # [4차] 상한 초과로 저장 못 한 누적 장수 → 서버 대시보드에 표시 (관리자가 파이에 접속하지 않아도 유실을 알 수 있게)
                "dropped_full": str(read_dropped()),
            },
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
    except (requests.ConnectionError, requests.Timeout) as e:
        # 서버 꺼짐, 와이파이 끊김, 응답 지연 → 서버가 받았는지 알 수 없으므로 다시 보냄
        # (이미 저장됐다면 서버가 같은 번호를 알아보고 처음 결과를 돌려줌)
        return "unreachable", type(e).__name__
    code = response.status_code
    if code == 200:
        try:
            return "ok", response.json()
        except ValueError:
            return "unreachable", "200이지만 판별 서버 응답이 아님 (SERVER_URL 확인)"
    if code in (404, 405):
        return "unreachable", f"HTTP {code} (SERVER_URL 주소 확인)"  # 설정 문제 → 사진은 그대로 보관
    if code in (502, 503, 504, 408, 429):
        return "unreachable", f"HTTP {code}"  # 일시적인 상태 → 횟수 제한 없이 기다렸다 재전송
    if 400 <= code < 500:
        return "reject", f"HTTP {code} {response.text[:100]}"  # 요청 자체가 잘못됨 → 재전송해도 같음
    return "server_error", f"HTTP {code} {response.text[:100]}"  # 서버 내부 오류 → 횟수 제한을 두고 재전송


def move_to_failed(db, item, reason):
    capture_id, captured_at, sharpness, jpeg = item
    db.execute(
        "INSERT OR REPLACE INTO failed VALUES(?,?,?,?,?,?)",
        (capture_id, captured_at, sharpness, jpeg, reason, datetime.now().isoformat(timespec="seconds")),
    )
    db.execute("DELETE FROM queue WHERE capture_id=?", (capture_id,))
    db.commit()
    add_stat(db, "failed")


def sender_loop():
    db = open_queue()
    failures = 0  # 연속으로 서버에 닿지 못한 횟수 (와이파이·서버 꺼짐)
    log(f"전송 시작 → {SERVER_URL}")
    while not stop_event.is_set():
        try:
            failures = send_next(db, failures)
        except Exception as e:  # 예상하지 못한 오류로 전송 스레드가 멈추지 않게 함
            log(f"⚠ 전송 처리 중 오류: {e}")
            stop_event.wait(1)
    db.close()


def send_next(db, failures):
    """대기열에서 보낼 차례인 사진 1장을 처리하고, 갱신된 '연속 연결 실패 횟수'를 돌려줍니다."""
    row = db.execute(
        "SELECT capture_id, captured_at, sharpness, jpeg, attempts FROM queue "
        "WHERE next_try <= ? ORDER BY captured_at, rowid LIMIT 1",
        (time.time(),),
    ).fetchone()
    if row is None:
        # 보낼 사진이 없으면 새 사진이 저장될 때까지 기다림 (저장되는 즉시 깨어남, 최대 0.5초마다 재확인)
        new_photo_event.wait(0.5)
        new_photo_event.clear()
        return failures
    item, attempts = row[:4], row[4]
    result, detail = send_one(item)

    if result == "ok":
        db.execute("DELETE FROM queue WHERE capture_id=?", (item[0],))  # 서버 저장 확인 후 삭제
        db.commit()
        add_stat(db, "sent")
        if detail.get("duplicate"):
            add_stat(db, "duplicate_ack")  # [4차 검증] 서버가 "이미 받은 사진"이라고 응답한 횟수 = 중복을 막은 횟수
        if failures:
            log(f"서버 연결 복구 (연속 실패 {failures}회 후)")
        note = " (재전송: 이미 저장된 사진)" if detail.get("duplicate") else ""
        log(f"전송 성공 {item[0][:8]} → {detail.get('status') or detail.get('reason')}{note}")
        return 0

    if result == "reject":  # 요청 자체가 잘못됨 → 다시 보내도 같으므로 failed로 옮겨 사람이 확인
        move_to_failed(db, item, detail)
        log(f"⚠ 전송 거부 {item[0][:8]} → failed로 이동: {detail}")
        return 0

    if result == "server_error":  # 서버 내부 오류 → 이 사진만 횟수 제한을 두고 재시도
        add_stat(db, "retry")  # [4차 검증] 재시도 횟수 집계
        attempts += 1
        if attempts >= MAX_SERVER_ERROR_ATTEMPTS:
            move_to_failed(db, item, detail)
            log(f"⚠ 서버 오류 {attempts}회 {item[0][:8]} → failed로 이동: {detail}")
        else:
            wait = backoff_delay(attempts)
            db.execute(
                "UPDATE queue SET attempts=?, next_try=?, last_error=? WHERE capture_id=?",
                (attempts, time.time() + wait, detail, item[0]),
            )
            db.commit()
            log(f"서버 오류 {item[0][:8]} ({attempts}/{MAX_SERVER_ERROR_ATTEMPTS}) → {wait:.1f}초 뒤 재시도")
        return 0

    # unreachable: 서버에 닿지 못함 → 사진은 그대로 두고, 전체 전송을 잠시 멈췄다가 재시도 (횟수 제한 없음)
    add_stat(db, "retry")  # [4차 검증] 재시도 횟수 집계 (응답이 끊긴 경우도 여기로 옴 → 중복 가능성이 생기는 지점)
    failures += 1
    wait = backoff_delay(failures)
    waiting = db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
    log(f"서버 연결 실패 ({detail}) → {wait:.1f}초 뒤 재시도, 대기 중 {waiting}장")
    stop_event.wait(wait)
    return failures


# ==================================================
# 6. 보조 명령
# ==================================================
def measure_sharpness(source, seconds=20):
    """BLUR_THRESHOLD를 정하기 위해 '움직인 영역'의 선명도를 측정합니다. (실제 선택과 같은 방식)

    1) 처음 3초: 카메라 앞을 비워 두기 → 기준 장면 저장
    2) 다음 절반: 카메라 앞을 천천히 지나가기 / 나머지 절반: 빠르게 지나가기
    """
    cap = open_camera(source)
    log("3초 동안 카메라 앞을 비워 두세요 (기준 장면 저장)")
    end = time.monotonic() + 3
    ref = None
    while time.monotonic() < end:
        ok, frame = cap.read()
        if ok:
            ref = motion_gray(frame)
    if ref is None:
        log("프레임을 읽지 못했습니다.")
        return
    log(f"{seconds}초 측정 시작: 앞 절반은 천천히, 뒤 절반은 빠르게 지나가세요")
    slow, fast = [], []
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            continue
        rect = moving_region(ref, frame)
        if rect is None:
            continue  # 사람이 화면에 없는 프레임은 제외
        score = region_sharpness(frame, rect)
        (slow if time.monotonic() - start < seconds / 2 else fast).append(score)
        print(f"선명도 {score:8.1f}", end="\r", flush=True)
    cap.release()
    print()
    for label, part in (("천천히", slow), ("빠르게", fast)):
        if part:
            print(f"{label}: {len(part)}장 / 최소 {min(part):.1f} / 중앙값 {statistics.median(part):.1f} / 최대 {max(part):.1f}")
        else:
            print(f"{label}: 움직임이 감지된 프레임 없음")
    print("→ '천천히'와 '빠르게' 중앙값 사이 값을 BLUR_THRESHOLD로 정하세요.")


def queue_status():
    db = open_queue()
    waiting = db.execute("SELECT COUNT(*), MIN(captured_at) FROM queue").fetchone()
    failed = db.execute("SELECT COUNT(*) FROM failed").fetchone()[0]
    stats = dict(db.execute("SELECT key, value FROM stats").fetchall())
    print(f"대기 중: {waiting[0]}장 (가장 오래된 촬영: {waiting[1] or '-'})")
    print(f"전송 실패로 제외: {failed}장 / 대기열 가득 차서 못 넣음: {stats.get('dropped_full', 0)}장")
    print(f"누적 촬영 {stats.get('captured', 0)}장 / 누적 전송 성공 {stats.get('sent', 0)}장")
    # [4차 검증] 전송 실패 → 재시도 횟수, 서버가 중복이라고 막은 횟수 (패킷 손실 시험에서 확인)
    print(f"누적 재시도 {stats.get('retry', 0)}회 / 서버가 중복으로 막은 재전송 {stats.get('duplicate_ack', 0)}회")
    # [저장 공간 확인] 대기 중인 사진의 평균 크기로 상한까지 필요한 용량과 SD카드에 넣을 수 있는 장수를 계산
    avg = db.execute("SELECT AVG(LENGTH(jpeg)) FROM queue").fetchone()[0]
    free_mb = shutil.disk_usage(QUEUE_DB.parent).free / 1024 / 1024
    if avg:
        avg_kb = avg / 1024
        print(f"사진 평균 {avg_kb:.0f}KB → 상한 {MAX_QUEUE_ITEMS}장 = 약 {MAX_QUEUE_ITEMS * avg_kb / 1024:.0f}MB"
              f" / SD카드 여유 {free_mb:.0f}MB = 약 {(free_mb - MIN_FREE_MB) * 1024 / avg_kb:.0f}장 저장 가능")
    else:
        print(f"대기 중인 사진이 없어 평균 크기는 계산 불가 (SD카드 여유 {free_mb:.0f}MB)")
    db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(CAMERA_INDEX), help="카메라 번호 또는 동영상 파일 경로(시험용)")
    parser.add_argument("--measure-sharpness", action="store_true")
    parser.add_argument("--queue-status", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="[실험용] 대기열 없이 바로 전송 (적용 전 측정)")
    parser.add_argument("--read-timeout", type=float, default=None,
                        help="[중복 시험용] 서버 응답을 기다리는 시간(초)을 잠시 줄임 (예: 0.15). "
                             "서버는 저장했는데 응답이 늦어 실패로 판단하는 상황을 만듦")
    parser.add_argument("--max-queue", type=int, default=None,
                        help="[시험용] 대기열 상한을 잠시 바꿈 (예: 10). 생략하면 기본 300장")
    args = parser.parse_args()
    global READ_TIMEOUT
    if args.read_timeout is not None:  # [4차 중복 시험] 응답 대기 시간을 줄여 '저장됐지만 응답 못 받음' 상황을 만듦
        READ_TIMEOUT = args.read_timeout
        log(f"※ 중복 시험: 서버 응답을 {READ_TIMEOUT}초만 기다림 (시험 후 옵션 없이 다시 실행)")
    if args.max_queue is not None:  # [4차 상한 시험] 코드 수정 없이 상한만 낮춰서 실행
        global MAX_QUEUE_ITEMS
        MAX_QUEUE_ITEMS = args.max_queue
        log(f"※ 시험용 상한 {MAX_QUEUE_ITEMS}장으로 실행")
    source = int(args.source) if args.source.isdigit() else args.source
    if args.measure_sharpness:
        measure_sharpness(source)
        return
    if args.queue_status:
        queue_status()
        return
    if args.legacy:
        log("※ legacy 모드: 대기열·재전송 없이 바로 전송 (적용 전 측정용)")
        try:
            capture_loop(source, legacy=True)
        except KeyboardInterrupt:
            pass
        return
    open_queue().close()  # 테이블을 먼저 만들어 두 스레드가 동시에 만들지 않게 함
    sender = threading.Thread(target=sender_loop, daemon=True)
    sender.start()
    try:
        capture_loop(source)  # 촬영은 메인 스레드에서
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        sender.join(timeout=5)
        log("종료 (대기열에 남은 사진은 다음 실행 때 이어서 전송)")


if __name__ == "__main__":
    main()
