"""Facial-expression inference using the OpenCV Zoo Progressive Teacher ONNX model.

The model recognizes seven visible facial expressions. It does not diagnose a
person's actual internal emotional state or fatigue.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import cv2
import numpy as np

MODEL_URL = (
    "https://huggingface.co/opencv/facial_expression_recognition/resolve/main/"
    "facial_expression_recognition_mobilefacenet_2022july.onnx"
)
MODEL_SHA256 = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"

# Output order from OpenCV Zoo FacialExpressionRecog implementation.
CLASSES = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
NAMES = {
    "angry": "Злость", "disgust": "Отвращение", "fearful": "Страх",
    "happy": "Радость", "neutral": "Нейтральное выражение",
    "sad": "Грусть", "surprised": "Удивление",
}
EMOJI = {
    "angry": "😠", "disgust": "🤢", "fearful": "😨", "happy": "😄",
    "neutral": "😐", "sad": "😢", "surprised": "😲",
}

# Five-point canonical alignment template used by the OpenCV Zoo model.
REFERENCE_POINTS = np.array([
    [38.2946, 51.6963],  # right eye
    [73.5318, 51.5014],  # left eye
    [56.0252, 71.7366],  # nose tip
    [41.5493, 92.3655],  # right mouth corner
    [70.7299, 92.2041],  # left mouth corner
], dtype=np.float32)


def ensure_model(model_path: str) -> None:
    """Download the ~4.8 MB ONNX model once and verify its SHA-256."""
    if os.path.isfile(model_path):
        with open(model_path, "rb") as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        if digest == MODEL_SHA256:
            return
        os.remove(model_path)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    temporary_path = model_path + ".download"
    try:
        request = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "Emotion-Face-AI/1.0"}
        )
        with urllib.request.urlopen(request, timeout=90) as response, open(temporary_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        with open(temporary_path, "rb") as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError("Контрольная сумма скачанной FER-модели не совпала.")
        os.replace(temporary_path, model_path)
    except Exception as exc:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise RuntimeError(
            "Не удалось загрузить модель распознавания мимики. Проверьте подключение "
            "к Интернету и повторите запуск. Исходная ссылка: " + MODEL_URL
        ) from exc


def _softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size != len(CLASSES):
        raise ValueError(f"FER-модель вернула {values.size} значений вместо 7.")
    if np.all(values >= 0) and np.all(values <= 1) and 0.98 <= float(values.sum()) <= 1.02:
        return values / values.sum()
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def align_face(image: np.ndarray, landmarks) -> np.ndarray:
    """Align face by MediaPipe's eyes, nose and mouth corners to 112x112."""
    h, w = image.shape[:2]
    # MediaPipe Face Mesh indices: eye outer corners, nose tip, mouth corners.
    # Приближаем центры глаз средними координатами нескольких точек контуров.
    def point_mean(indices):
        return [
            float(np.mean([landmarks[i].x for i in indices])) * w,
            float(np.mean([landmarks[i].y for i in indices])) * h,
        ]

    points = np.array([
        point_mean([33, 133, 159, 145]),   # правый глаз
        point_mean([362, 263, 386, 374]),  # левый глаз
        [landmarks[1].x * w, landmarks[1].y * h],
        [landmarks[61].x * w, landmarks[61].y * h],
        [landmarks[291].x * w, landmarks[291].y * h],
    ], dtype=np.float32)
    transform, _ = cv2.estimateAffine2D(points, REFERENCE_POINTS, method=cv2.LMEDS)
    if transform is None:
        raise ValueError("Не удалось выровнять лицо для анализа.")
    return cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def predict_expression(net: cv2.dnn.Net, image: np.ndarray, landmarks) -> dict:
    aligned = align_face(image, landmarks)
    normalized = aligned.astype(np.float32) / 255.0
    normalized = (normalized - 0.5) / 0.5
    blob = cv2.dnn.blobFromImage(normalized)
    net.setInput(blob)
    output = net.forward()
    scores = _softmax(output)
    order = np.argsort(scores)[::-1]
    best = CLASSES[int(order[0])]
    distribution = [
        {"name": NAMES[CLASSES[int(i)]], "class_name": CLASSES[int(i)],
         "emoji": EMOJI[CLASSES[int(i)]], "score": round(float(scores[int(i)]) * 100, 2)}
        for i in order
    ]
    return {
        "result": NAMES[best], "emoji": EMOJI[best],
        "distribution": distribution,
        "score": round(float(scores[int(order[0])]) * 100, 2),
        "margin": round(float(scores[int(order[0])] - scores[int(order[1])]) * 100, 2),
        "aligned_face": aligned,
    }


def analyze_fatigue_signs(landmarks, width: int, height: int) -> dict:
    """Report only visible single-frame signs; never infer a fatigue diagnosis."""
    points = np.array([[p.x * width, p.y * height] for p in landmarks], dtype=np.float32)

    def distance(a, b):
        return float(np.linalg.norm(points[a] - points[b]))

    def eye_aspect_ratio(ids):
        # [outer, upper-1, upper-2, inner, lower-2, lower-1]
        return (distance(ids[1], ids[5]) + distance(ids[2], ids[4])) / max(2 * distance(ids[0], ids[3]), 1e-6)

    left_ear = eye_aspect_ratio([33, 160, 158, 133, 153, 144])
    right_ear = eye_aspect_ratio([362, 385, 387, 263, 373, 380])
    ear = (left_ear + right_ear) / 2
    mouth_opening = distance(13, 14) / max(distance(61, 291), 1e-6)

    signs = []
    if ear < 0.18:
        signs.append("глаза сильно прикрыты или закрыты")
    if mouth_opening > 0.55:
        signs.append("рот широко открыт")

    if len(signs) >= 2:
        summary = "Обнаружены отдельные визуальные признаки, которые могут встречаться при усталости или зевании. Нужна проверка по видео."
    elif signs:
        summary = "Обнаружен отдельный визуальный признак; по одному фото нельзя заключить, что человек устал."
    else:
        summary = "Явные признаки закрытых глаз или широко открытого рта на этом кадре не обнаружены. Это не исключает усталость."

    return {
        "eye_openness": round(ear, 3),
        "mouth_aspect_ratio": round(mouth_opening, 3),
        "signs": signs,
        "summary": summary,
    }
