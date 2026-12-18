import argparse
import zipfile
import tempfile
from pathlib import Path
import joblib

from cv_features import read_image, extract_features


def main():
    parser = argparse.ArgumentParser(description="Распознавание заболевания по фото листа.")
    parser.add_argument("image", help="Путь к изображению листа")
    parser.add_argument("--model", default="model.zip", help="ZIP-архив, созданный train.py")
    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)
    if not image_path.is_file():
        raise SystemExit(f"Изображение не найдено: {image_path}")
    if not model_path.is_file():
        raise SystemExit(f"Архив модели не найден: {model_path}")

    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(model_path) as archive:
            archive.extract("model.joblib", temp)
        artifact = joblib.load(Path(temp) / "model.joblib")

    rgb = read_image(image_path)
    features = extract_features(rgb).reshape(1, -1)
    model = artifact["model"]
    prediction = model.predict(features)[0]

    print(f"Класс: {prediction}")
    print(f"Алгоритм: {artifact['model_name']}")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities.max())
        print(f"Уверенность модели: {confidence:.3f}")
        top = sorted(zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True)[:3]
        print("Топ-3 вероятности:")
        for label, probability in top:
            print(f"  {label}: {probability:.3f}")


if __name__ == "__main__":
    main()
