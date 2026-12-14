"""Image processing: Unicode I/O, CamScanner 4-point perspective warp, white-paper clarification, and debug stages."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pymupdf
from PySide6.QtGui import QImage


@dataclass
class EnhancementParams:
    preset: str = "original"  # original | white_paper | magic_color | grayscale | bw
    brightness: int = 0  # -100 .. 100
    contrast: int = 0  # -100 .. 100
    sharpen: int = 0  # 0 .. 100
    shadow_removal: int = 0  # 0 .. 100
    white_point: int = 0  # 0 .. 100
    rotation: int = 0  # 0, 90, 180, 270
    deskew: bool = False


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image from disk safely supporting Unicode paths on Windows."""
    p = Path(path)
    raw = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to decode image file: {p}")
    return img


def save_image_bgr(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    """Save BGR image safely supporting Unicode paths on Windows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 10, 100))]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(np.clip(quality, 10, 100))]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Failed to encode image as {ext}")
    p.write_bytes(buf.tobytes())


def load_pdf_pages_bgr(pdf_path: str | Path, dpi: int = 200) -> list[np.ndarray]:
    """Render all pages of a PDF into BGR numpy arrays using PyMuPDF."""
    pages: list[np.ndarray] = []
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif pix.n == 4:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            pages.append(bgr)
    return pages


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    """Convert BGR or grayscale numpy image to a deep-copied QImage."""
    if bgr.ndim == 2:
        h, w = bgr.shape
        qimg = QImage(bgr.data, w, h, w, QImage.Format.Format_Grayscale8)
        return qimg.copy()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return qimg.copy()


def qimage_to_bgr(qimg: QImage) -> np.ndarray:
    """Convert QImage to BGR numpy array."""
    conv = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = conv.width(), conv.height()
    bpl = conv.bytesPerLine()
    ptr = conv.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
    rgb = arr[:, : w * 3].reshape((h, w, 3))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()


def order_quad_points(pts: Iterable[tuple[float, float]] | np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    arr = np.array(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = arr.sum(axis=1)
    rect[0] = arr[np.argmin(s)]  # TL
    rect[2] = arr[np.argmax(s)]  # BR
    diff = np.diff(arr, axis=1)
    rect[1] = arr[np.argmin(diff)]  # TR
    rect[3] = arr[np.argmax(diff)]  # BL
    return rect


def default_inset_corners(w: int, h: int, margin: float = 0.06) -> np.ndarray:
    mx = w * margin
    my = h * margin
    return np.array(
        [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]],
        dtype=np.float32,
    )


def detect_document_corners(bgr: np.ndarray) -> np.ndarray:
    """Auto-detect the 4 corners of a photographed sheet of paper (CamScanner style)."""
    h, w = bgr.shape[:2]
    max_dim = 800.0
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates: list[tuple[float, np.ndarray]] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    edge_maps: list[np.ndarray] = []
    # Strategy 1: Canny edge + morphological close
    edges1 = cv2.Canny(blurred, 40, 140)
    edge_maps.append(cv2.morphologyEx(edges1, cv2.MORPH_CLOSE, kernel, iterations=2))

    # Strategy 2: Lighter Canny for soft paper edges
    edges2 = cv2.Canny(blurred, 20, 80)
    edge_maps.append(cv2.morphologyEx(edges2, cv2.MORPH_CLOSE, kernel, iterations=2))

    # Strategy 3: Otsu threshold on brightness channel (works great for white paper on dark desk)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge_maps.append(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2))

    for em in edge_maps:
        contours, _ = cv2.findContours(em, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.12 or area > img_area * 0.985:
                continue
            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidates.append((area, approx.reshape(4, 2).astype(np.float32)))
                    break

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0][1] / scale
        return order_quad_points(best)

    return default_inset_corners(w, h, margin=0.05)


def warp_perspective_4pt(
    bgr: np.ndarray,
    corners: np.ndarray,
    target_aspect_wh: float | None = None,
) -> np.ndarray:
    """Transform a tilted quadrilateral paper region into a flat top-down rectangle (with optional physical paper aspect correction)."""
    rect = order_quad_points(corners)
    tl, tr, br, bl = rect

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = max(32, int(round(max(width_a, width_b))))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = max(32, int(round(max(height_a, height_b))))

    # Normalize foreshortened perspective dimensions to match exact physical paper ratio while keeping max resolution
    if target_aspect_wh is not None and target_aspect_wh > 0.05:
        cur_aspect = max_w / max(1.0, float(max_h))
        if cur_aspect < target_aspect_wh:
            max_w = max(32, int(round(max_h * target_aspect_wh)))
        else:
            max_h = max(32, int(round(max_w / target_aspect_wh)))

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        bgr,
        matrix,
        (max_w, max_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def rotate_image(bgr: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate image cleanly by 0/90/180/270 or arbitrary degrees."""
    angle = angle_deg % 360
    if angle == 0:
        return bgr.copy()
    if angle == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, -angle, 1.0)
    cos = abs(m[0, 0])
    sin = abs(m[0, 1])
    nw = int((h * sin) + (w * cos))
    nh = int((h * cos) + (w * sin))
    m[0, 2] += (nw / 2.0) - center[0]
    m[1, 2] += (nh / 2.0) - center[1]
    return cv2.warpAffine(bgr, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def estimate_skew_angle(bgr: np.ndarray) -> float:
    """Estimate small document skew angle in degrees (clamped to [-15, 15])."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Use Hough lines to find dominant text line orientation
    lines = cv2.HoughLinesP(inv, 1, math.pi / 180.0, threshold=80, minLineLength=max(40, gray.shape[1] // 8), maxLineGap=15)
    angles: list[float] = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 10:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            if -15.0 <= ang <= 15.0:
                angles.append(ang)
    if not angles:
        return 0.0
    median_ang = float(np.median(angles))
    return median_ang if abs(median_ang) >= 0.35 else 0.0


def auto_deskew(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Deskew a slightly tilted document page and return (deskewed_bgr, angle_deg)."""
    angle = estimate_skew_angle(bgr)
    if abs(angle) < 0.35:
        return bgr.copy(), 0.0
    h, w = bgr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return rotated, angle


def remove_paper_shadows(bgr: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Normalize uneven illumination & shadows on white paper photos while preserving ink & color."""
    if strength <= 0.01:
        return bgr.copy()
    strength = float(np.clip(strength, 0.0, 1.0))
    h, w = bgr.shape[:2]
    # Estimate smooth paper background on downscaled image for speed & smooth illumination field
    ds = max(1, int(max(h, w) / 400))
    small = cv2.resize(bgr, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA) if ds > 1 else bgr
    k = max(15, (min(small.shape[:2]) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    planes = cv2.split(small)
    bg_planes = []
    for p in planes:
        dil = cv2.dilate(p, kernel)
        bg = cv2.GaussianBlur(dil, (k, k), 0)
        bg_up = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_planes.append(bg_up)
    bg_bgr = cv2.merge(bg_planes)

    # Division normalization turns shadowed gray paper into bright crisp white
    normalized = cv2.divide(bgr.astype(np.float32), np.maximum(bg_bgr.astype(np.float32), 1.0)) * 255.0
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)
    return cv2.addWeighted(normalized, strength, bgr, 1.0 - strength, 0)


def apply_white_point(bgr: np.ndarray, amount: float) -> np.ndarray:
    """Lift near-white paper background to pure white (255) while deepening ink legibility."""
    if amount <= 0.01:
        return bgr
    # amount in 0..1 maps white clip threshold from 255 down to 205
    hi = 255.0 - 50.0 * float(np.clip(amount, 0.0, 1.0))
    lo = 12.0 * float(np.clip(amount, 0.0, 1.0))
    arr = bgr.astype(np.float32)
    arr = (arr - lo) * (255.0 / max(1.0, hi - lo))
    return np.clip(arr, 0, 255).astype(np.uint8)


def apply_sharpen(bgr: np.ndarray, amount: float) -> np.ndarray:
    """Apply crisp unsharp mask tailored for document text edges."""
    if amount <= 0.01:
        return bgr
    alpha = 1.6 * float(np.clip(amount, 0.0, 1.0))
    blur = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(bgr, 1.0 + alpha, blur, -alpha, 0)


def enhance_document(
    bgr: np.ndarray,
    params: EnhancementParams,
    max_preview_dim: int | None = None,
) -> np.ndarray:
    """Apply preset + fine-tuned white-paper clarification and text sharpening (supports fast 60fps preview scaling)."""
    src = bgr
    if max_preview_dim is not None and max_preview_dim > 64:
        h, w = bgr.shape[:2]
        sc = min(1.0, float(max_preview_dim) / max(1, max(h, w)))
        if sc < 1.0:
            src = cv2.resize(bgr, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    out = rotate_image(src, params.rotation)
    if params.deskew:
        out, _ = auto_deskew(out)

    preset = (params.preset or "original").lower()
    if preset == "white_paper":
        # Clean white paper: strong illumination normalization + gentle white point + crisp text
        out = remove_paper_shadows(out, strength=0.92)
        out = apply_white_point(out, 0.45)
        out = apply_sharpen(out, 0.35)
    elif preset == "magic_color":
        # CamScanner-style Magic Color: bright white paper + vivid ink/stamps + sharp letters
        out = remove_paper_shadows(out, strength=0.95)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        out = apply_white_point(out, 0.58)
        out = apply_sharpen(out, 0.55)
    elif preset == "grayscale":
        out = remove_paper_shadows(out, strength=0.88)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray = apply_white_point(gray, 0.45)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        out = apply_sharpen(out, 0.45)
    elif preset == "bw":
        out = remove_paper_shadows(out, strength=0.95)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
        )
        out = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    # Apply fine user sliders on top of preset
    if params.shadow_removal > 0:
        out = remove_paper_shadows(out, strength=params.shadow_removal / 100.0)
    if params.white_point > 0:
        out = apply_white_point(out, params.white_point / 100.0)
    if params.brightness != 0 or params.contrast != 0:
        alpha = 1.0 + (params.contrast / 100.0)
        beta = float(params.brightness) * 1.2
        out = cv2.convertScaleAbs(out, alpha=max(0.2, alpha), beta=beta)
    if params.sharpen > 0:
        out = apply_sharpen(out, params.sharpen / 100.0)

    return out


def build_debug_stages(bgr: np.ndarray, params: EnhancementParams | None = None) -> dict[str, np.ndarray]:
    """Generate intermediate pipeline stage images for Author Mode Stage Viewer."""
    p = params or EnhancementParams()
    stage_orig = rotate_image(bgr, p.rotation)
    stage_gray = cv2.cvtColor(stage_orig, cv2.COLOR_BGR2GRAY)
    stage_deskew_bgr, _ = auto_deskew(stage_orig)
    stage_denoise = cv2.fastNlMeansDenoisingColored(stage_deskew_bgr, None, 5, 5, 7, 15) if max(stage_deskew_bgr.shape[:2]) <= 1800 else cv2.bilateralFilter(stage_deskew_bgr, 7, 45, 45)
    shadow_clean = remove_paper_shadows(stage_denoise, strength=0.9)
    gray_clean = cv2.cvtColor(shadow_clean, cv2.COLOR_BGR2GRAY)
    stage_bin = cv2.adaptiveThreshold(gray_clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11)
    stage_final = enhance_document(bgr, p)
    return {
        "Original": stage_orig,
        "Grayscale": cv2.cvtColor(stage_gray, cv2.COLOR_GRAY2BGR),
        "Deskew": stage_deskew_bgr,
        "Denoise": stage_denoise,
        "Binarized": cv2.cvtColor(stage_bin, cv2.COLOR_GRAY2BGR),
        "Final OCR Input": stage_final,
    }
