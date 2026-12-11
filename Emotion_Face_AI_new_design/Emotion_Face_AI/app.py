import os
import uuid
import base64
import joblib
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
from src.extract_features import extract_features
from src.face_emotion import ensure_model, predict_expression, analyze_fatigue_signs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'emotion_model.pkl')
FACE_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'facial_expression_recognition_mobilefacenet_2022july.onnx')
ALLOWED_AUDIO = {'wav', 'webm', 'weba', 'mp3', 'ogg', 'm4a'}
ALLOWED_IMAGE = {'png', 'jpg', 'jpeg', 'webp'}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app = Flask(__name__)
app.config.update(UPLOAD_FOLDER=UPLOAD_FOLDER, MAX_CONTENT_LENGTH=MAX_CONTENT_LENGTH)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Модель загружается один раз при запуске приложения.
voice_model = None
voice_model_error = None
try:
    if os.path.exists(MODEL_PATH):
        voice_model = joblib.load(MODEL_PATH)
    else:
        voice_model_error = 'Файл обученной модели не найден.'
except Exception as exc:
    voice_model_error = f'Не удалось загрузить модель: {exc}'

EMOTION_NAMES = {
    'angry': 'Злость', 'calm': 'Спокойствие', 'disgust': 'Отвращение',
    'fearful': 'Страх', 'happy': 'Радость', 'neutral': 'Нейтрально',
    'sad': 'Грусть', 'surprised': 'Удивление'
}
EMOTION_EMOJI = {
    'angry': '😠', 'calm': '😌', 'disgust': '🤢', 'fearful': '😨',
    'happy': '😄', 'neutral': '😐', 'sad': '😢', 'surprised': '😲'
}


def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


def unique_upload_name(filename):
    safe_name = secure_filename(filename)
    extension = safe_name.rsplit('.', 1)[1].lower() if '.' in safe_name else 'bin'
    return f'{uuid.uuid4().hex}.{extension}'


def predict_voice_emotion(file_path):
    """Выполняет реальный inference сохранённой модели Random Forest."""
    if voice_model is None:
        raise RuntimeError(voice_model_error or 'Голосовая модель не загружена.')

    # Записи браузера обычно имеют контейнер WebM/Opus. Расширение .weba
    # также встречается у аудиофайлов WebM. Перед Librosa декодируем их
    # через FFmpeg в обычный WAV: так не зависит от распознавания расширения.
    extension = os.path.splitext(file_path)[1].lower()
    analysis_path = file_path
    temporary_wav = None
    if extension in {'.webm', '.weba'}:
        ffmpeg_path = shutil.which('ffmpeg')
        if not ffmpeg_path:
            raise RuntimeError(
                'Для обработки записи браузера (.webm/.weba) установите FFmpeg и добавьте его в PATH. '
                'Либо загрузите аудио в формате WAV.'
            )
        fd, temporary_wav = tempfile.mkstemp(suffix='.wav', dir=UPLOAD_FOLDER)
        os.close(fd)
        try:
            conversion = subprocess.run(
                [ffmpeg_path, '-y', '-i', file_path, '-vn', '-ac', '1',
                 '-ar', '22050', '-c:a', 'pcm_s16le', '-f', 'wav', temporary_wav],
                capture_output=True, text=True, timeout=60
            )
            if conversion.returncode != 0 or not os.path.exists(temporary_wav) or os.path.getsize(temporary_wav) < 1000:
                details = (conversion.stderr or '')[-700:]
                raise ValueError('FFmpeg не смог преобразовать запись в WAV. ' + details)
            analysis_path = temporary_wav
            features = extract_features(analysis_path)
        finally:
            if temporary_wav and os.path.exists(temporary_wav):
                os.remove(temporary_wav)
    else:
        features = extract_features(analysis_path)
    if features is None:
        raise ValueError('Не удалось извлечь акустические признаки из аудиофайла.')
    features = np.asarray(features, dtype=np.float64).reshape(1, -1)

    expected_features = getattr(voice_model, 'n_features_in_', None)
    if expected_features is not None and features.shape[1] != expected_features:
        raise ValueError(
            f'Размерность признаков ({features.shape[1]}) не совпадает '
            f'с ожидаемой моделью ({expected_features}).'
        )

    probabilities = voice_model.predict_proba(features)[0]
    classes = voice_model.classes_
    order = np.argsort(probabilities)[::-1]
    best_index = int(order[0])
    best_class = str(classes[best_index])

    distribution = {
        EMOTION_NAMES.get(str(classes[i]), str(classes[i])): round(float(probabilities[i]) * 100, 2)
        for i in order
    }
    sorted_scores = np.sort(probabilities)[::-1]
    top_margin = float(sorted_scores[0] - sorted_scores[1]) if len(sorted_scores) > 1 else 1.0
    safe_probabilities = np.clip(probabilities, 1e-12, 1.0)
    entropy = float(-np.sum(safe_probabilities * np.log(safe_probabilities)))
    normalized_entropy = entropy / float(np.log(len(probabilities))) if len(probabilities) > 1 else 0.0
    # predict_proba здесь отражает долю голосов деревьев, а не калиброванную
    # вероятность эмоционального состояния человека.
    return {
        'result': EMOTION_NAMES.get(best_class, best_class),
        'emoji': EMOTION_EMOJI.get(best_class, '🎭'),
        'distribution': distribution,
        'ensemble_score': round(float(probabilities[best_index]) * 100, 2),
        'top_margin': round(top_margin * 100, 2),
        'normalized_entropy': round(normalized_entropy, 4)
    }


def calculate_distance(p1, p2):
    return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))


def process_face_mesh(image_path, output_path):
    """Detect face, classify seven expressions and report separate visual signs."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError('Не удалось прочитать изображение.')

    # Загружаем FER ONNX один раз при первом запросе анализа лица.
    global face_emotion_net
    if face_emotion_net is None:
        ensure_model(FACE_MODEL_PATH)
        face_emotion_net = cv2.dnn.readNetFromONNX(FACE_MODEL_PATH)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        height, width = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_image)
        if not results.multi_face_landmarks:
            return False, 'Лицо не обнаружено', '❌', None, None, None

        face_landmarks = results.multi_face_landmarks[0].landmark
        prediction = predict_expression(face_emotion_net, image, face_landmarks)
        fatigue = analyze_fatigue_signs(face_landmarks, width, height)

        # Bounding box по лицевым точкам, без подмены классификации геометрией рта.
        xs = [point.x * width for point in face_landmarks]
        ys = [point.y * height for point in face_landmarks]
        x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
        x2, y2 = min(width - 1, int(max(xs))), min(height - 1, int(max(ys)))
        cv2.rectangle(image, (x1, y1), (x2, y2), (60, 190, 90), 2)
        label = f"{prediction['result']} ({prediction['score']:.1f}%)"
        cv2.putText(image, label, (x1, max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (60, 190, 90), 2, cv2.LINE_AA)

        if not cv2.imwrite(output_path, image):
            raise ValueError('Не удалось сохранить обработанное изображение.')

        metrics = {
            'Оценка ведущего класса модели': f"{prediction['score']:.2f}%",
            'Отрыв от второго класса': f"{prediction['margin']:.2f} п.п.",
            'EAR (среднее раскрытие глаз)': fatigue['eye_openness'],
            'MAR (раскрытие рта)': fatigue['mouth_aspect_ratio'],
        }
        return True, prediction['result'], prediction['emoji'], metrics, prediction['distribution'], fatigue


# Сеть FER создаётся лениво при первом анализе фотографии.
face_emotion_net = None


@app.route('/', methods=['GET', 'POST'])
def index():
    result = emoji = error = None
    distribution = None
    ensemble_score = None
    top_margin = normalized_entropy = None

    if request.method == 'POST':
        uploaded = request.files.get('file')
        if not uploaded or not uploaded.filename:
            error = 'Выберите аудиофайл или запишите голос.'
        elif not allowed_file(uploaded.filename, ALLOWED_AUDIO):
            error = 'Неподдерживаемый формат. Используйте WAV, WEBM/WEBA, MP3, OGG или M4A.'
        else:
            filename = unique_upload_name(uploaded.filename)
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            uploaded.save(file_path)
            try:
                prediction = predict_voice_emotion(file_path)
                result = prediction['result']
                emoji = prediction['emoji']
                distribution = prediction['distribution']
                ensemble_score = prediction['ensemble_score']
                top_margin = prediction['top_margin']
                normalized_entropy = prediction['normalized_entropy']
            except Exception as exc:
                error = f'Ошибка анализа аудио: {exc}'
            finally:
                # Загруженный файл не требуется хранить после анализа.
                try:
                    os.remove(file_path)
                except OSError:
                    pass

    return render_template('index.html', result=result, emoji=emoji,
                           top_emotions=distribution, ensemble_score=ensemble_score,
                           top_margin=top_margin, normalized_entropy=normalized_entropy, error=error)


def handle_face_upload(uploaded, source='upload'):
    if not uploaded or not uploaded.filename:
        raise ValueError('Выберите изображение.')
    if not allowed_file(uploaded.filename, ALLOWED_IMAGE):
        raise ValueError('Поддерживаются форматы PNG, JPG, JPEG и WEBP.')
    filename = unique_upload_name(uploaded.filename)
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    output_filename = f'processed_{filename.rsplit(".", 1)[0]}.jpg'
    output_path = os.path.join(UPLOAD_FOLDER, output_filename)
    uploaded.save(input_path)
    success, result, emoji, metrics, distribution, fatigue = process_face_mesh(input_path, output_path)
    return filename, output_filename if success else None, result, emoji, metrics, distribution, fatigue


@app.route('/vision', methods=['GET', 'POST'])
def vision_page():
    original = processed = result = emoji = error = metrics = distribution = fatigue = None
    if request.method == 'POST':
        try:
            original, processed, result, emoji, metrics, distribution, fatigue = handle_face_upload(request.files.get('file'))
        except Exception as exc:
            error = f'Ошибка анализа изображения: {exc}'
    return render_template('vision.html', original=original, processed=processed,
                           result=result, emoji=emoji, metrics=metrics, distribution=distribution, fatigue=fatigue, error=error)


@app.route('/camera', methods=['GET', 'POST'])
def camera_page():
    original = processed = result = emoji = error = metrics = distribution = fatigue = None
    if request.method == 'POST':
        image_data = request.form.get('image_data')
        if image_data:
            try:
                header, encoded = image_data.split(',', 1)
                raw_data = base64.b64decode(encoded, validate=True)
                if len(raw_data) > MAX_CONTENT_LENGTH:
                    raise ValueError('Размер изображения превышает допустимый предел.')
                filename = f'{uuid.uuid4().hex}.jpg'
                input_path = os.path.join(UPLOAD_FOLDER, filename)
                with open(input_path, 'wb') as file:
                    file.write(raw_data)
                output_filename = f'processed_{filename}'
                output_path = os.path.join(UPLOAD_FOLDER, output_filename)
                success, result, emoji, metrics, distribution, fatigue = process_face_mesh(input_path, output_path)
                original = filename
                processed = output_filename if success else None
            except Exception as exc:
                error = f'Ошибка обработки кадра с камеры: {exc}'
    return render_template('camera.html', original=original, processed=processed,
                           result=result, emoji=emoji, metrics=metrics, distribution=distribution, fatigue=fatigue, error=error)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.errorhandler(413)
def too_large(_error):
    return 'Файл слишком большой. Максимальный размер — 20 МБ.', 413


if __name__ == '__main__':
    app.run(debug=False)
