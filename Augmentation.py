import argparse
from pathlib import Path
import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def make_augmentations(image):
    h, w = image.shape[:2]
    results = {}

    results["flip"] = cv2.flip(image, 1)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1.0)
    results["rotate"] = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Skew: перспективное смещение верхней стороны.
    src = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    dst = np.float32([[w * .10, h * .04], [w * .90, 0], [0, h - 1], [w - 1, h - 1]])
    results["skew"] = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst),
                                           (w, h), borderMode=cv2.BORDER_REFLECT)

    # Shear: сдвиг по горизонтали.
    shear = 0.20
    matrix = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
    results["shear"] = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Crop центральной области с последующим возвратом к исходному размеру.
    y1, y2 = int(h * .12), int(h * .88)
    x1, x2 = int(w * .12), int(w * .88)
    results["crop"] = cv2.resize(image[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_LINEAR)

    # Плавная локальная деформация.
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    dx = 5 * np.sin(grid_y / max(h, 1) * 2 * np.pi)
    dy = 5 * np.sin(grid_x / max(w, 1) * 2 * np.pi)
    results["distortion"] = cv2.remap(image, (grid_x + dx).astype(np.float32),
                                       (grid_y + dy).astype(np.float32),
                                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return results


def process_one(path, output_dir):
    image = cv2.imread(str(path))
    if image is None:
        print(f"Пропуск повреждённого файла: {path}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, result in make_augmentations(image).items():
        target = output_dir / f"{path.stem}_{name}{path.suffix}"
        cv2.imwrite(str(target), result)
        print(target)


def main():
    parser = argparse.ArgumentParser(description="Создание 6 вариантов аугментации.")
    parser.add_argument("input", help="Путь к изображению или каталогу")
    parser.add_argument("--output", default=None, help="Каталог для результатов")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.exists():
        raise SystemExit(f"Путь не найден: {source}")

    if source.is_file():
        out = Path(args.output) if args.output else source.parent / "augmented"
        process_one(source, out)
    else:
        out_root = Path(args.output) if args.output else source.parent / f"{source.name}_augmented"
        images = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        if not images:
            raise SystemExit("В каталоге не найдены изображения.")
        for path in images:
            relative = path.relative_to(source)
            process_one(path, out_root / relative.parent)
        print(f"Готово. Результаты: {out_root.resolve()}")
        print("Для обучения используйте аугментированные данные только из train-части.")


if __name__ == "__main__":
    main()
