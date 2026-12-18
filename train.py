import argparse
import json
import random
import zipfile
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cv_features import read_image, extract_features, feature_names

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42


def collect_images(root):
    records = []
    for path in Path(root).rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTS:
            # Структура ожидается: dataset/Plant/Class/image или dataset/Class/image.
            records.append((path, path.parent.name))
    return records


def augment_train_image(rgb, rng):
    h, w = rgb.shape[:2]
    choice = rng.randrange(4)
    if choice == 0:
        out = cv2.flip(rgb, 1)
    elif choice == 1:
        angle = rng.uniform(-25, 25)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, rng.uniform(.9, 1.1))
        out = cv2.warpAffine(rgb, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    elif choice == 2:
        out = cv2.convertScaleAbs(rgb, alpha=rng.uniform(.85, 1.15), beta=rng.randint(-12, 12))
    else:
        tx, ty = rng.uniform(-.06, .06) * w, rng.uniform(-.06, .06) * h
        m = np.float32([[1, 0, tx], [0, 1, ty]])
        out = cv2.warpAffine(rgb, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return out


def extract_records(records):
    X, y, ids = [], [], []
    total = len(records)
    for idx, (path, label) in enumerate(records, 1):
        try:
            rgb = read_image(path)
            X.append(extract_features(rgb))
            y.append(label)
            ids.append(str(path))
        except Exception as exc:
            print(f"[WARN] {path}: {exc}")
        if idx % 250 == 0 or idx == total:
            print(f"Извлечение признаков: {idx}/{total}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), ids


def balance_training(X, y, ids, seed=SEED):
    """Балансирует только train: аугментация меньших классов + пересчёт признаков."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx, label in enumerate(y):
        by_class[label].append(idx)
    target = max(len(v) for v in by_class.values())
    extra_X, extra_y = [], []
    for label, indices in by_class.items():
        needed = target - len(indices)
        if needed <= 0:
            continue
        print(f"Аугментация train-класса {label}: +{needed}")
        for _ in range(needed):
            path = Path(ids[rng.choice(indices)])
            try:
                rgb = read_image(path)
                augmented = augment_train_image(rgb, rng)
                extra_X.append(extract_features(augmented))
                extra_y.append(label)
            except Exception as exc:
                print(f"[WARN] Не удалось аугментировать {path}: {exc}")
    if extra_X:
        X = np.vstack([X, np.asarray(extra_X, dtype=np.float32)])
        y = np.concatenate([y, np.asarray(extra_y)])
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Обучение классификатора болезней листьев.")
    parser.add_argument("dataset", help="Корень датасета, например ./leaves/images")
    parser.add_argument("--no-balance", action="store_true", help="Не аугментировать train-классы")
    parser.add_argument("--output", default="model.zip", help="Имя итогового ZIP")
    parser.add_argument("--features-csv", default="features.csv", help="Куда сохранить таблицу признаков")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    records = collect_images(args.dataset)
    if not records:
        raise SystemExit("Изображения не найдены. Проверьте структуру папок.")

    print(f"Найдено изображений: {len(records)}")
    print("Классы:", dict(Counter(label for _, label in records)))

    # Split выполняется ДО аугментации: исходные и изменённые копии не пересекаются.
    trainval_records, test_records = train_test_split(
        records, test_size=0.15, random_state=SEED,
        stratify=[label for _, label in records]
    )
    train_records, val_records = train_test_split(
        trainval_records, test_size=0.1765, random_state=SEED,
        stratify=[label for _, label in trainval_records]
    )

    X_train, y_train, train_ids = extract_records(train_records)
    X_val, y_val, _ = extract_records(val_records)
    X_test, y_test, _ = extract_records(test_records)

    if not args.no_balance:
        X_train, y_train = balance_training(X_train, y_train, train_ids)

    # Сравнение двух алгоритмов на одной validation-выборке.
    models = {
        "SVM": make_pipeline(StandardScaler(), SVC(C=5, kernel="rbf",
                                                   class_weight="balanced",
                                                   probability=True, random_state=SEED)),
        "RandomForest": RandomForestClassifier(
            n_estimators=350, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1, min_samples_leaf=1
        )
    }
    scores = {}
    fitted = {}
    for name, model in models.items():
        print(f"\nОбучение {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        scores[name] = f1_score(y_val, pred, average="macro")
        fitted[name] = model
        print(f"{name}: validation accuracy={accuracy_score(y_val, pred):.4f}, "
              f"macro-F1={scores[name]:.4f}")

    best_name = max(scores, key=scores.get)
    print(f"\nВыбрана модель: {best_name}")
    # Переобучаем выбранную модель на train + validation; test не трогаем.
    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    final_model = models[best_name]
    final_model.fit(X_fit, y_fit)

    test_pred = final_model.predict(X_test)
    accuracy = accuracy_score(y_test, test_pred)
    macro_f1 = f1_score(y_test, test_pred, average="macro")
    print("\n=== TEST ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(classification_report(y_test, test_pred, zero_division=0))
    labels = sorted(np.unique(y_test).tolist())
    cm = confusion_matrix(y_test, test_pred, labels=labels)

    # Сохраняем таблицу признаков исходных изображений.
    feature_table = pd.DataFrame(X_train[:len(train_ids)], columns=feature_names())
    feature_table.insert(0, "image_id", train_ids)
    feature_table["label"] = y_train[:len(train_ids)]
    feature_table.to_csv(args.features_csv, index=False, encoding="utf-8-sig")

    artifact = {
        "model": final_model,
        "classes": sorted(np.unique(y_fit).tolist()),
        "feature_names": feature_names(),
        "model_name": best_name,
        "image_size": [256, 256],
        "seed": SEED,
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(macro_f1),
        "validation_scores": scores,
        "confusion_matrix": cm.tolist(),
        "confusion_labels": labels,
    }
    temp_model = Path("_leaf_model.joblib")
    joblib.dump(artifact, temp_model)
    metrics = {
        "model": best_name, "test_accuracy": accuracy, "test_macro_f1": macro_f1,
        "validation_macro_f1": scores, "classes": artifact["classes"],
        "confusion_matrix": cm.tolist(), "confusion_labels": labels
    }
    Path("metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    output = Path(args.output)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(temp_model, "model.joblib")
        archive.write("metrics.json", "metrics.json")
        if Path(args.features_csv).exists():
            archive.write(args.features_csv, "features.csv")
    temp_model.unlink(missing_ok=True)
    print(f"\nМодель и результаты сохранены: {output.resolve()}")


if __name__ == "__main__":
    main()
