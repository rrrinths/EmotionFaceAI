import os
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support,
                             f1_score, precision_score, recall_score)
from extract_features import (extract_features, parse_ravdess_filename,
                               parse_ravdess_actor, is_ravdess_speech_audio)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'RAVDESS')
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')
RESULTS_DIR = os.path.join(BASE_DIR, '..', 'results')


def load_data():
    X, y, groups, filenames = [], [], [], []
    if not os.path.isdir(DATA_PATH):
        raise FileNotFoundError(
            f'Не найдена папка {DATA_PATH}. Разместите распакованный RAVDESS в data/RAVDESS.'
        )

    print('Извлечение акустических признаков RAVDESS...')
    for root, _, files in os.walk(DATA_PATH):
        for filename in sorted(files):
            if filename.lower().endswith('.wav') and is_ravdess_speech_audio(filename):
                emotion = parse_ravdess_filename(filename)
                actor = parse_ravdess_actor(filename)
                if emotion == 'unknown' or actor == 'unknown':
                    continue
                path = os.path.join(root, filename)
                try:
                    features = extract_features(path)
                except Exception as exc:
                    print(f'Пропуск файла {filename}: {exc}')
                    continue
                X.append(features)
                y.append(emotion)
                groups.append(actor)
                filenames.append(filename)

    if not X:
        raise RuntimeError('Не найдено ни одной корректно обработанной записи RAVDESS.')
    return np.asarray(X), np.asarray(y), np.asarray(groups), np.asarray(filenames)


def train_model():
    X, y, groups, filenames = load_data()
    unique_actors = np.unique(groups)
    if len(unique_actors) < 5:
        raise RuntimeError('Для пятикратной групповой кросс-валидации необходимо не менее пяти дикторов.')
    print(f'Обработано аудиозаписей: {len(X)}; дикторов: {len(unique_actors)}')

    # Все записи одного диктора остаются внутри одного фолда.
    # Это снижает риск утечки дикторской информации между обучением и оценкой.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    labels = sorted(np.unique(y).tolist())
    oof_predictions = np.empty(len(y), dtype=object)
    fold_rows = []

    for fold_number, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        fold_model = RandomForestClassifier(
            n_estimators=200, max_depth=20, random_state=42,
            n_jobs=-1, class_weight=None
        )
        fold_model.fit(X[train_idx], y[train_idx])
        predictions = fold_model.predict(X[test_idx])
        oof_predictions[test_idx] = predictions
        fold_rows.append({
            'fold': fold_number,
            'train_samples': int(len(train_idx)),
            'test_samples': int(len(test_idx)),
            'train_actors': ';'.join(sorted(np.unique(groups[train_idx]).tolist())),
            'test_actors': ';'.join(sorted(np.unique(groups[test_idx]).tolist())),
            'accuracy': float(accuracy_score(y[test_idx], predictions)),
            'macro_precision': float(precision_score(y[test_idx], predictions, average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y[test_idx], predictions, average='macro', zero_division=0)),
            'macro_f1': float(f1_score(y[test_idx], predictions, average='macro', zero_division=0))
        })
        print(f"Fold {fold_number}: accuracy={fold_rows[-1]['accuracy']:.4f}, macro-F1={fold_rows[-1]['macro_f1']:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Итоговая модель для веб-приложения обучается на всей доступной выборке.
    final_model = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=42,
        n_jobs=-1, class_weight=None
    )
    final_model.fit(X, y)
    joblib.dump(final_model, os.path.join(MODEL_DIR, 'emotion_model.pkl'))

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(os.path.join(RESULTS_DIR, 'cross_validation_folds.csv'),
                   index=False, encoding='utf-8-sig')

    cm = confusion_matrix(y, oof_predictions, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        os.path.join(RESULTS_DIR, 'confusion_matrix_oof.csv'), encoding='utf-8-sig'
    )
    report = classification_report(y, oof_predictions, labels=labels,
                                   output_dict=True, zero_division=0)
    with open(os.path.join(RESULTS_DIR, 'classification_report_oof.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    feature_names = ([f'MFCC_{i + 1}' for i in range(40)] +
                     [f'Chroma_{i + 1}' for i in range(12)])
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': final_model.feature_importances_
    }).sort_values('importance', ascending=False)
    importance.to_csv(os.path.join(RESULTS_DIR, 'feature_importance.csv'),
                      index=False, encoding='utf-8-sig')

    tree_stats = pd.DataFrame({
        'tree_index': np.arange(len(final_model.estimators_)),
        'depth': [tree.tree_.max_depth for tree in final_model.estimators_],
        'leaf_count': [tree.tree_.n_leaves for tree in final_model.estimators_]
    })
    tree_stats.to_csv(os.path.join(RESULTS_DIR, 'tree_statistics.csv'),
                      index=False, encoding='utf-8-sig')

    overall_accuracy = float(accuracy_score(y, oof_predictions))
    macro_metrics = precision_recall_fscore_support(
        y, oof_predictions, average='macro', zero_division=0
    )
    metadata = {
        'dataset': 'RAVDESS Audio-only Speech (modality 03, vocal channel 01)',
        'feature_count': int(X.shape[1]),
        'mfcc_count': 40, 'chroma_count': 12,
        'audio_offset_seconds': 0.5, 'audio_duration_seconds': 3,
        'n_estimators': 200, 'max_depth': 20, 'random_state': 42,
        'evaluation': '5-fold StratifiedGroupKFold grouped by actor',
        'ravdess_filter': 'modality=03 (audio-only), vocal_channel=01 (speech; songs excluded)',
        'actor_count': int(len(unique_actors)), 'sample_count': int(len(X)),
        'class_labels': labels,
        'oof_accuracy': overall_accuracy,
        'oof_macro_precision': float(macro_metrics[0]),
        'oof_macro_recall': float(macro_metrics[1]),
        'oof_macro_f1': float(macro_metrics[2]),
        'fold_accuracy_mean': float(fold_df['accuracy'].mean()),
        'fold_accuracy_std': float(fold_df['accuracy'].std(ddof=1)),
        'fold_macro_f1_mean': float(fold_df['macro_f1'].mean()),
        'fold_macro_f1_std': float(fold_df['macro_f1'].std(ddof=1)),
        'sklearn_version': sklearn.__version__, 'librosa_version': librosa.__version__
    }
    with open(os.path.join(RESULTS_DIR, 'experiment_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print('\nИтоговая оценка по out-of-fold предсказаниям:')
    print(f"Accuracy: {overall_accuracy:.4f}")
    print(f"Macro-F1: {metadata['oof_macro_f1']:.4f}")
    print(f"Средняя Accuracy по фолдам: {metadata['fold_accuracy_mean']:.4f} ± {metadata['fold_accuracy_std']:.4f}")
    print(classification_report(y, oof_predictions, labels=labels, zero_division=0))
    print(f'Итоговая модель и экспериментальные артефакты сохранены в {MODEL_DIR} и {RESULTS_DIR}')

if __name__ == '__main__':
    train_model()
