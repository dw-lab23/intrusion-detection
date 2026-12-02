# -*- coding: utf-8 -*-
"""RetinaFace 검출 + 눈 기준 정렬 + ArcFace 임베딩 (서버·정확도 측정 스크립트가 함께 사용)

[속도] DeepFace.represent(detector_backend="retinaface")는 두 가지 이유로 느렸음 (speed_check.py 측정)
  1) RetinaFace가 사진의 짧은 변을 1024px로 확대 (640×480 → 1365×1024)
  2) DeepFace가 정렬용으로 사진 상하좌우에 테두리를 붙임 (640×480 → 1280×960)
  → 검출 1회 약 8.5초. RetinaFace를 직접 부르고(확대 끔) 정렬도 직접 하면 약 1.9초.
과정: 원본에서 얼굴·눈 위치 검출 → 두 눈이 수평이 되게 회전 → 얼굴 박스만큼 자르기 → ArcFace(검출 생략)
"""

import math

import cv2
import numpy as np

_retina_model = None


def retina_model():
    """RetinaFace 모델은 한 번만 불러와 재사용"""
    global _retina_model
    if _retina_model is None:
        from retinaface import RetinaFace as rf
        _retina_model = rf.build_model()
    return _retina_model


def detect_largest_face(img, allow_upscaling=False):
    """BGR 사진에서 가장 큰 얼굴 1개 → {'facial_area': [x1,y1,x2,y2], 'landmarks': {...}}. 없으면 ValueError"""
    from retinaface import RetinaFace as rf

    faces = rf.detect_faces(img, threshold=0.9, model=retina_model(), allow_upscaling=allow_upscaling)
    if not isinstance(faces, dict) or not faces:  # 얼굴이 없으면 빈 값(또는 tuple)이 돌아옴
        raise ValueError("Face could not be detected (RetinaFace)")
    return max(faces.values(), key=lambda f: (f["facial_area"][2] - f["facial_area"][0])
               * (f["facial_area"][3] - f["facial_area"][1]))


def align_and_crop(img, face):
    """두 눈을 잇는 선이 수평이 되도록 얼굴 박스 중심을 기준으로 회전한 뒤, 얼굴 박스만큼 자름"""
    x1, y1, x2, y2 = [int(v) for v in face["facial_area"]]
    eyes = sorted([face["landmarks"]["left_eye"], face["landmarks"]["right_eye"]], key=lambda p: p[0])
    (lx, ly), (rx, ry) = eyes  # 화면 왼쪽 눈, 화면 오른쪽 눈
    angle = math.degrees(math.atan2(ry - ly, rx - lx))  # 기울어진 각도 (오른쪽 눈이 아래면 +)
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    # getRotationMatrix2D: + 각도 = 반시계 회전 → 기울어진 만큼 되돌려 눈을 수평으로
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    h, w = img.shape[:2]
    rotated = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = rotated[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Empty face crop")
    return crop


def arcface_embedding(face_bgr):
    """정렬된 얼굴 → ArcFace 512차원 임베딩 (검출은 이미 했으므로 skip)"""
    from deepface import DeepFace

    result = DeepFace.represent(img_path=face_bgr, model_name="ArcFace", detector_backend="skip",
                                enforce_detection=False, align=False)
    return np.asarray(result[0]["embedding"], dtype=np.float32)


def unit(v):
    """길이 1로 맞춤 (코사인 거리 계산용)"""
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ==================================================
# [5차] 알아볼 수 없는 얼굴의 기준점 (논문①: Deng et al., WACV 2023)
#   등록 사진의 얼굴을 일부러 알아볼 수 없게 만든 뒤 ArcFace 숫자를 평균 → 기준점
#   판별·등록 때 이 기준점과 너무 가까우면 '알아볼 수 없는 얼굴'로 봄
# ==================================================
def corrupt_faces(face):
    """정렬된 얼굴 1장 → 알아볼 수 없게 만든 4장 (OpenCV)

    1) 강한 흐림   2) 12×12로 줄였다 다시 키움(저해상도)   3) 눈 부분 가림(모자·선글라스)   4) 아래 절반 가림(마스크·손)
    """
    h, w = face.shape[:2]
    blur = cv2.GaussianBlur(face, (0, 0), sigmaX=max(w, h) / 8)
    lowres = cv2.resize(cv2.resize(face, (12, 12), interpolation=cv2.INTER_AREA), (w, h),
                        interpolation=cv2.INTER_LINEAR)
    eyes = face.copy()
    cv2.rectangle(eyes, (0, int(h * 0.20)), (w, int(h * 0.55)), (0, 0, 0), thickness=-1)  # 눈썹~코 위까지 검게
    lower = face.copy()
    cv2.rectangle(lower, (0, h // 2), (w, h), (0, 0, 0), thickness=-1)  # 아래 절반 검게
    return [blur, lowres, eyes, lower]


UI_MAX_SIDE = 1280  # [5차] 기준점용: 긴 변이 이보다 큰 사진(휴대폰 원본 등)은 줄여서 검출 (얼굴은 어차피 112×112로 줄여 씀)


def corrupted_embeddings(img, allow_upscaling=False):
    """등록 사진(BGR) → 변형 4장의 ArcFace 숫자(길이 1) 목록. 얼굴이 없으면 ValueError"""
    h, w = img.shape[:2]
    if max(h, w) > UI_MAX_SIDE:
        # 큰 사진에서 RetinaFace가 한 장에 2~3분 걸리던 문제 → 긴 변을 1280px로 줄여 몇 초로 단축
        scale = UI_MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    face = align_and_crop(img, detect_largest_face(img, allow_upscaling))  # 판별과 같은 검출·정렬
    return [unit(arcface_embedding(c)) for c in corrupt_faces(face)]


def make_ui_center(embeddings):
    """변형 사진 숫자들의 평균(길이 1) = 기준점"""
    return unit(np.mean(np.asarray(embeddings, dtype=np.float32), axis=0))


def retina_embedding(img, allow_upscaling=False, return_face=False):
    """사진(BGR) → 임베딩. 얼굴이 없으면 ValueError (서버는 이 경우 '판별불가'로 기록)

    return_face=True면 (임베딩, 얼굴 정보)를 반환 → [4차] 의심 사진에 얼굴 박스·5개 점을 그려 확인할 때 사용
    """
    face = detect_largest_face(img, allow_upscaling)
    vec = arcface_embedding(align_and_crop(img, face))
    return (vec, face) if return_face else vec
