import os
import librosa
import numpy as np


def extract_features(file_path):
    """Извлекает 40 MFCC и 12 Chroma по той же схеме, что и обученная модель.

    Используется моно-сигнал, частота дискретизации 22 050 Гц и фрагмент
    длительностью до 3 секунд, начиная с отметки 0.5 секунды.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f'Аудиофайл не найден: {file_path}')

    try:
        y, sr = librosa.load(
            file_path, sr=22050, mono=True, duration=3.0, offset=0.5
        )
    except Exception as exc:
        raise ValueError(
            'Не удалось декодировать аудио. Для WEBM/MP3 может потребоваться FFmpeg; '
            'попробуйте загрузить WAV.'
        ) from exc

    if y.size == 0:
        raise ValueError('В аудиофайле нет звукового фрагмента после первых 0.5 секунды.')

    duration = librosa.get_duration(y=y, sr=sr)
    if duration < 1.0:
        raise ValueError(
            'Слишком короткая запись: после начального смещения доступно менее 1 секунды. '
            'Запишите голос продолжительностью не менее 2 секунд.'
        )

    rms = float(np.sqrt(np.mean(np.square(y), dtype=np.float64)))
    if not np.isfinite(rms) or rms < 1e-4:
        raise ValueError('Запись практически не содержит звука. Проверьте микрофон и повторите запись.')

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features = np.concatenate((mfcc.mean(axis=1), chroma.mean(axis=1))).astype(np.float64)

    if features.shape != (52,) or not np.all(np.isfinite(features)):
        raise ValueError('Не удалось сформировать корректный вектор из 52 акустических признаков.')
    return features


def parse_ravdess_filename(filename):
    """Извлекает код эмоции из стандартного имени файла RAVDESS."""
    parts = os.path.basename(filename).split('-')
    if len(parts) >= 3:
        emotions = {
            '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
            '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
        }
        return emotions.get(parts[2], 'unknown')
    return 'unknown'


def parse_ravdess_actor(filename):
    """Возвращает идентификатор диктора Actor_XX из имени файла RAVDESS."""
    parts = os.path.basename(filename).split('-')
    if len(parts) >= 7:
        actor_number = parts[6].split('.')[0]
        if actor_number.isdigit():
            return f'Actor_{actor_number}'
    return 'unknown'


def is_ravdess_speech_audio(filename):
    """Оставляет аудио-only речь RAVDESS (modality=03, vocal channel=01)."""
    parts = os.path.basename(filename).split('-')
    return len(parts) >= 7 and parts[0] == '03' and parts[1] == '01'
