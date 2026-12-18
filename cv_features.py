from pathlib import Path
import cv2
import numpy as np

IMAGE_SIZE = (256, 256)


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось открыть изображение: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _leaf_mask(rgb):
    """Приближённая сегментация листа: GrabCut + очистка маски."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (max(1, int(w * .025)), max(1, int(h * .025)),
            max(2, int(w * .95)), max(2, int(h * .95)))
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        result = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        result = cv2.inRange(hsv, np.array([15, 20, 15]), np.array([100, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=2)
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(result, 8)
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        result = np.where(labels == largest, 255, 0).astype(np.uint8)
    if cv2.countNonZero(result) < 0.08 * h * w:
        # Fallback for pale leaves / difficult backgrounds.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        fallback = cv2.inRange(hsv, np.array([18, 18, 20]), np.array([105, 255, 255]))
        if cv2.countNonZero(fallback) > cv2.countNonZero(result):
            result = fallback
    return result > 0


def _glcm_features(gray, mask, levels=16):
    pixels = gray[mask]
    if pixels.size < 10:
        return [0.0, 0.0, 0.0, 0.0]
    q = np.clip((gray.astype(np.float32) / 256 * levels).astype(np.int32), 0, levels - 1)
    a, b = q[:, :-1], q[:, 1:]
    valid = mask[:, :-1] & mask[:, 1:]
    i, j = a[valid], b[valid]
    if i.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    mat = np.zeros((levels, levels), np.float64)
    np.add.at(mat, (i, j), 1)
    mat += mat.T
    mat /= max(mat.sum(), 1.0)
    x = np.arange(levels)
    ii, jj = np.meshgrid(x, x, indexing="ij")
    contrast = float(np.sum((ii - jj) ** 2 * mat))
    homogeneity = float(np.sum(mat / (1.0 + (ii - jj) ** 2)))
    energy = float(np.sqrt(np.sum(mat ** 2)))
    mi = float(np.sum(x * mat.sum(axis=1)))
    mj = float(np.sum(x * mat.sum(axis=0)))
    si = float(np.sqrt(np.sum(((x - mi) ** 2) * mat.sum(axis=1))))
    sj = float(np.sqrt(np.sum(((x - mj) ** 2) * mat.sum(axis=0))))
    corr = float(np.sum((ii - mi) * (jj - mj) * mat) / (si * sj + 1e-8))
    return [contrast, homogeneity, energy, corr]


def extract_features(rgb):
    """Возвращает фиксированный вектор признаков: цвет, форма, поражения, текстура."""
    rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    mask = _leaf_mask(rgb)
    if mask.sum() < 20:
        mask[:] = True

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    feats = []
    # Цвет: mean и std для RGB, HSV и Lab (18 признаков).
    for space in (rgb, hsv, lab):
        for c in range(3):
            values = space[:, :, c][mask].astype(np.float32)
            feats.extend([float(values.mean()), float(values.std())])

    # Геометрия листа.
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        x, y, w, h = cv2.boundingRect(cnt)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-8)
        aspect = w / (h + 1e-8)
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / (hull_area + 1e-8)
    else:
        area, perimeter, circularity, aspect, solidity = 0, 0, 0, 0, 0
    feats.extend([area / (256 * 256), perimeter / 1024, circularity, aspect, solidity])

    # Подозрительные участки: цветовое отклонение от медианного цвета листа.
    lab_float = lab.astype(np.float32)
    median = np.median(lab_float[mask], axis=0)
    distance = np.sqrt(np.sum((lab_float - median) ** 2, axis=2))
    # Порог устойчив к небольшим изменениям освещения.
    threshold = max(18.0, float(np.percentile(distance[mask], 72)))
    spots = (distance > threshold) & mask
    spots_u8 = spots.astype(np.uint8)
    spots_u8 = cv2.morphologyEx(spots_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(spots_u8, 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    areas = areas[areas >= 5]
    spot_count = int(len(areas))
    leaf_area = max(int(mask.sum()), 1)
    damage_ratio = float(areas.sum() / leaf_area) if spot_count else 0.0
    mean_spot = float(areas.mean() / leaf_area) if spot_count else 0.0
    max_spot = float(areas.max() / leaf_area) if spot_count else 0.0
    edge_band = cv2.dilate((~mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    edge_spots = int(np.sum((spots_u8 > 0) & edge_band))
    edge_ratio = edge_spots / max(int(spots_u8.sum()), 1)
    feats.extend([spot_count / 100.0, damage_ratio, mean_spot, max_spot, edge_ratio])

    # Текстура: GLCM-подобные характеристики.
    feats.extend(_glcm_features(gray, mask))

    # Доля зелёных и жёлто-коричневых пикселей внутри листа.
    H, S, V = cv2.split(hsv)
    green = ((H >= 25) & (H <= 95) & (S > 35) & mask)
    yellow_brown = ((H >= 5) & (H < 30) & (S > 35) & mask)
    feats.extend([float(green.sum() / leaf_area), float(yellow_brown.sum() / leaf_area)])
    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def feature_names():
    names = []
    for space in ("rgb", "hsv", "lab"):
        for channel in ("c1", "c2", "c3"):
            names += [f"{space}_{channel}_mean", f"{space}_{channel}_std"]
    names += ["leaf_area_ratio", "perimeter_norm", "circularity", "aspect_ratio", "solidity",
              "spots_count_norm", "damage_ratio", "mean_spot_area", "max_spot_area", "edge_spot_ratio",
              "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
              "green_ratio", "yellow_brown_ratio"]
    return names
