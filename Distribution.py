import argparse
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    parser = argparse.ArgumentParser(description="Анализ распределения классов листьев.")
    parser.add_argument("directory", help="Каталог растения, например ./leaves/images/Apple")
    parser.add_argument("--output", default="distribution_results", help="Каталог для диаграмм")
    args = parser.parse_args()

    root = Path(args.directory)
    if not root.is_dir():
        raise SystemExit(f"Каталог не найден: {root}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    classes = defaultdict(Counter)

    # Поддерживаются оба варианта: root/Plant/Class/image и root/Class/image.
    nested_plants = any(
        child.is_dir() and any(grandchild.is_dir() for grandchild in child.iterdir())
        for child in root.iterdir()
    )
    for image in root.rglob("*"):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTS:
            relative = image.relative_to(root)
            if nested_plants and len(relative.parts) >= 3:
                plant, class_name = relative.parts[0], relative.parts[1]
            elif len(relative.parts) >= 2:
                plant, class_name = root.name, relative.parts[0]
            else:
                plant, class_name = root.name, image.parent.name
            classes[plant][class_name] += 1

    if not classes:
        raise SystemExit("В каталоге не найдены изображения внутри папок классов.")

    for plant, counts in classes.items():
        labels = list(counts.keys())
        values = list(counts.values())
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in plant)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
        ax.set_title(f"{plant}: распределение классов")
        fig.tight_layout()
        fig.savefig(output / f"{safe_name}_pie.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(labels, values)
        ax.bar_label(bars)
        ax.set_title(f"{plant}: количество изображений по классам")
        ax.set_ylabel("Количество изображений")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(output / f"{safe_name}_bar.png", dpi=160)
        plt.close(fig)

        print(f"\n{plant}")
        for label, count in counts.items():
            print(f"  {label}: {count}")
    print(f"\nДиаграммы сохранены в: {output.resolve()}")


if __name__ == "__main__":
    main()
