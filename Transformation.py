import argparse
from pathlib import Path
import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def transformations(image):
    resized = cv2.resize(image, (256, 256))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    contrast = cv2.convertScaleAbs(resized, alpha=1.35, beta=8)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Маска/ROI: грубое выделение зелёных и жёлто-зелёных областей в HSV.
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([18, 20, 15]), np.array([105, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    roi = cv2.bitwise_and(resized, resized, mask=mask)

    edges = cv2.Canny(gray, 70, 150)
    return {
        "resize": resized,
        "blur": blurred,
        "contrast": contrast,
        "threshold": threshold,
        "mask_roi": roi,
        "edges": edges,
    }


def save_one(path, output_dir):
    image = cv2.imread(str(path))
    if image is None:
        print(f"Не удалось прочитать: {path}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, result in transformations(image).items():
        target = output_dir / f"{path.stem}_{name}.png"
        cv2.imwrite(str(target), result)
        print(target)


def main():
    parser = argparse.ArgumentParser(description="Шесть преобразований изображения листа.")
    parser.add_argument("input", help="Изображение или каталог")
    parser.add_argument("--output", default="transformation_results")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.exists():
        raise SystemExit(f"Путь не найден: {source}")
    output = Path(args.output)
    if source.is_file():
        save_one(source, output)
    else:
        images = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        if not images:
            raise SystemExit("В каталоге не найдены изображения.")
        for path in images:
            save_one(path, output / path.parent.name)
    print(f"Результаты сохранены: {output.resolve()}")


if __name__ == "__main__":
    main()
