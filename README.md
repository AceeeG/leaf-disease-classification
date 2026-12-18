# Распознавание поражений листьев

Проект реализует четыре этапа задания: анализ данных, аугментацию, обработку изображений и классификацию.

## 1. Структура датасета

После распаковки `leaves.zip` ожидается структура:

```text
leaves/
└── images/
    ├── Apple/
    │   ├── Apple_healthy/
    │   ├── Apple_Black_rot/
    │   └── ...
    └── Grape/
        ├── Grape_healthy/
        └── ...
```

Имя папки класса используется как метка.

## 2. Установка

Рекомендуется Python 3.10–3.12.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Установка библиотек:

```bash
pip install -r requirements.txt
```

## 3. Анализ распределения классов

```bash
python Distribution.py ./leaves/images/Apple
python Distribution.py ./leaves/images/Grape
```

Диаграммы сохраняются в `distribution_results`.

## 4. Аугментация

Для одного изображения:

```bash
python Augmentation.py "./leaves/images/Apple/Apple_healthy/image (1).JPG"
```

Для каталога:

```bash
python Augmentation.py ./train_images --output ./augmented_train
```

Создаются Flip, Rotate, Skew, Shear, Crop и Distortion.

Важно: не запускайте аугментацию на всём исходном датасете перед разделением. Сначала сделайте split, затем аугментируйте только train. `train.py` соблюдает это правило автоматически.

## 5. Обработка изображений

Одно изображение:

```bash
python Transformation.py "./leaves/images/Apple/Apple_healthy/image (1).JPG"
```

Каталог:

```bash
python Transformation.py ./leaves/images --output ./transformation_results
```

Для каждого изображения сохраняются Resize, Blur, Contrast, Threshold, Mask/ROI и Edges.

## 6. Обучение

Передайте корневую папку, внутри которой находятся папки растений и классов:

```bash
python train.py ./leaves/images
```

Дополнительные параметры:

```bash
python train.py ./leaves/images --output model.zip
python train.py ./leaves/images --no-balance
```

Скрипт:
1. Делит исходные изображения на Train / Validation / Test (70/15/15).
2. Извлекает признаки цвета, формы, поражений и текстуры.
3. Аугментирует только обучающую выборку для балансировки классов.
4. Сравнивает SVM и Random Forest на Validation.
5. Переобучает лучшую модель на Train + Validation.
6. Оценивает её один раз на Test.
7. Сохраняет `model.zip`, `features.csv` и `metrics.json`.

В `model.zip` лежат модель и метрики. Фактическая точность зависит от данных и не гарантируется заранее.

## 7. Предсказание

```bash
python predict.py "./leaves/images/Apple/Apple_healthy/image (1).JPG"
```

Или укажите другой архив:

```bash
python predict.py "./my_leaf.jpg" --model model.zip
```

## 8. Что реализовано в признаках

- Цвет: средние значения и стандартные отклонения RGB, HSV и Lab.
- Форма: площадь маски, периметр, округлость, отношение сторон, solidity.
- Поражения: число компонент, доля поражения, средняя и максимальная площадь пятен, доля пятен у края.
- Текстура: контраст, однородность, энергия и корреляция GLCM-подобной матрицы.
- Дополнительно: доли зелёных и жёлто-коричневых пикселей.

Сегментация листа выполняется приближённо с помощью GrabCut и морфологической очистки. Маска поражений строится по отклонению цвета от медианного цвета листа. Это классический ML-baseline, а не медицинская диагностика растений.

## 9. Важные ограничения

- На фотографиях с неоднородным фоном сегментация может ошибаться.
- «Пятна» выделяются эвристически, поэтому их маска не является ручной разметкой.
- Точность выше 90% — ориентир из задания, а не гарантированный результат.
- Перед защитой проверьте несколько масок и типичных ошибок модели, а также объясните, как вычисляются признаки.
