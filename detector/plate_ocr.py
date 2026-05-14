import re
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

OCR_GPU_MAX_CANDIDATES = 4
OCR_CPU_MAX_CANDIDATES = 6
OCR_GPU_VARIANT_LIMIT = 3
OCR_CPU_VARIANT_LIMIT = 5
OCR_EARLY_ACCEPT_SCORE = 1.30
OCR_EARLY_ACCEPT_CONF = 0.72


def plate_quality_score(plate_roi: Optional[np.ndarray]) -> float:
    if plate_roi is None or plate_roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(gray))
    area = float(plate_roi.shape[0] * plate_roi.shape[1])

    sharpness_score = min(1.0, sharpness / 260.0)
    contrast_score = min(1.0, contrast / 64.0)
    area_score = min(1.0, area / 6400.0)
    return 0.55 * sharpness_score + 0.20 * contrast_score + 0.25 * area_score


def score_plate_result(
    text: Optional[str], conf: Optional[float], plate_roi: Optional[np.ndarray] = None
) -> float:
    if not text:
        return -1.0

    base_conf = float(conf) if conf is not None else 0.35
    length_bonus = min(0.20, len(text) * 0.02)
    digit_count = sum(char.isdigit() for char in text)
    alpha_count = sum(char.isalpha() for char in text)
    mix_bonus = 0.12 if digit_count >= 2 and alpha_count >= 2 else 0.0
    quality_bonus = 0.16 * plate_quality_score(plate_roi)
    return float(base_conf + length_bonus + mix_bonus + quality_bonus)


class PlateRecognizer:
    def __init__(
        self,
        use_gpu: bool = False,
        debug: bool = False,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.backend = "none"
        self.pattern = re.compile(r"[A-Z0-9]{5,10}")
        self.easyocr_reader = None
        self.tesseract_module = None
        self.use_gpu = bool(use_gpu)
        self.debug = bool(debug)
        self.log_fn = log_fn if log_fn is not None else print

        try:
            import easyocr  # type: ignore

            self.easyocr_reader = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
            self.backend = "easyocr"
            self._log(f"[OCR] backend=easyocr gpu={self.use_gpu}")
            return
        except Exception:
            self.easyocr_reader = None

        try:
            import pytesseract  # type: ignore

            self.tesseract_module = pytesseract
            self.backend = "pytesseract"
            self._log("[OCR] backend=pytesseract")
        except Exception:
            self.tesseract_module = None
            self.backend = "none"
            self._log("[OCR] backend=none (easyocr/pytesseract unavailable)")

    def _log(self, message: str) -> None:
        if self.debug:
            self.log_fn(message)

    @staticmethod
    def _bbox_iou(
        a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
    ) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        if inter == 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return float(inter / float(area_a + area_b - inter))

    def _normalize_candidate(self, text: str) -> Optional[str]:
        candidate = re.sub(r"[^A-Z0-9]", "", text.upper())
        matches = self.pattern.findall(candidate)
        if not matches:
            return None

        normalized = max(matches, key=len)
        digit_count = sum(char.isdigit() for char in normalized)
        alpha_count = sum(char.isalpha() for char in normalized)
        if digit_count < 2 or alpha_count < 1:
            return None
        return normalized

    @staticmethod
    def _enhance_gray(gray: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _extract_plate_candidates(self, vehicle_crop: np.ndarray) -> List[np.ndarray]:
        candidates: List[np.ndarray] = []
        if vehicle_crop is None or vehicle_crop.size == 0:
            return candidates

        h, w = vehicle_crop.shape[:2]
        if h < 30 or w < 40:
            return candidates

        y1 = int(h * 0.42)
        y2 = int(h * 0.98)
        x1 = int(w * 0.08)
        x2 = int(w * 0.92)
        search_roi = vehicle_crop[y1:y2, x1:x2]
        if search_roi.size == 0:
            return candidates

        focus_y1 = int(search_roi.shape[0] * 0.35)
        focus_y2 = int(search_roi.shape[0] * 0.98)
        focus_x1 = int(search_roi.shape[1] * 0.08)
        focus_x2 = int(search_roi.shape[1] * 0.94)
        focus_roi = search_roi[focus_y1:focus_y2, focus_x1:focus_x2]
        if focus_roi.size > 0:
            candidates.append(focus_roi.copy())
        candidates.append(search_roi.copy())

        gray = cv2.cvtColor(search_roi, cv2.COLOR_BGR2GRAY)
        gray = self._enhance_gray(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        grad_x = cv2.morphologyEx(
            grad_x,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)),
        )
        _, bw = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(
            bw,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5)),
            iterations=2,
        )

        edges = cv2.Canny(blur, 65, 170)
        mask = cv2.bitwise_or(bw, edges)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_h, roi_w = search_roi.shape[:2]
        roi_area = float(max(1, roi_h * roi_w))
        selected_boxes: List[Tuple[int, int, int, int]] = []

        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if cw < 22 or ch < 8:
                continue

            ratio = cw / float(max(1, ch))
            area = cw * ch
            if ratio < 1.9 or ratio > 8.8:
                continue
            if area < roi_area * 0.003 or area > roi_area * 0.30:
                continue
            if y < int(roi_h * 0.30):
                continue
            if (y + ch) < int(roi_h * 0.54):
                continue

            pad_x = int(cw * 0.16)
            pad_y = int(ch * 0.42)
            x_a = max(0, x - pad_x)
            y_a = max(0, y - pad_y)
            x_b = min(roi_w, x + cw + pad_x)
            y_b = min(roi_h, y + ch + pad_y)
            rect = (x_a, y_a, x_b, y_b)

            if any(self._bbox_iou(rect, other) > 0.68 for other in selected_boxes):
                continue
            selected_boxes.append(rect)
            candidate = search_roi[y_a:y_b, x_a:x_b]
            if candidate.size > 0:
                candidates.append(candidate.copy())

        candidates = sorted(
            candidates, key=lambda image: image.shape[0] * image.shape[1], reverse=True
        )
        max_candidates = OCR_GPU_MAX_CANDIDATES if self.use_gpu else OCR_CPU_MAX_CANDIDATES
        return candidates[:max_candidates]

    def _prepare_ocr_variants(self, plate_crop: np.ndarray) -> List[np.ndarray]:
        if plate_crop is None or plate_crop.size == 0:
            return []

        if len(plate_crop.shape) == 3:
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_crop.copy()

        gray = self._enhance_gray(gray)
        scale = 2.6 if gray.shape[1] < 150 else 2.1
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        blur = cv2.GaussianBlur(gray, (0, 0), 1.1)
        sharp = cv2.addWeighted(gray, 1.45, blur, -0.45, 0)
        adaptive = cv2.adaptiveThreshold(
            sharp,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )
        variants = [gray, sharp, adaptive]
        if not self.use_gpu:
            _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            adaptive_inv = cv2.bitwise_not(adaptive)
            top_hat = cv2.morphologyEx(
                sharp,
                cv2.MORPH_TOPHAT,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
            )
            variants.extend([otsu, adaptive_inv, top_hat])
        variant_limit = OCR_GPU_VARIANT_LIMIT if self.use_gpu else OCR_CPU_VARIANT_LIMIT
        return variants[:variant_limit]

    def _score_hit(self, normalized: str, conf: float, plate_roi: np.ndarray) -> float:
        conf = max(0.0, min(1.0, float(conf)))
        length_bonus = min(0.18, len(normalized) * 0.02)
        digit_count = sum(char.isdigit() for char in normalized)
        alpha_count = sum(char.isalpha() for char in normalized)
        mix_bonus = 0.10 if digit_count >= 2 and alpha_count >= 2 else 0.0
        quality_bonus = 0.20 * plate_quality_score(plate_roi)
        return conf + length_bonus + mix_bonus + quality_bonus

    def _read_easyocr(
        self, image: np.ndarray, debug_tag: str = ""
    ) -> Tuple[List[Tuple[str, float]], List[str]]:
        if self.easyocr_reader is None:
            return [], []

        try:
            results = self.easyocr_reader.readtext(
                image,
                detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                decoder="beamsearch",
                beamWidth=5,
                contrast_ths=0.05,
                adjust_contrast=0.65,
                text_threshold=0.45,
                low_text=0.25,
            )
        except TypeError:
            try:
                results = self.easyocr_reader.readtext(
                    image, detail=1, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                )
            except Exception:
                results = []
        except Exception:
            results = []

        hits: List[Tuple[str, float]] = []
        raw_preview: List[str] = []
        for result in results:
            text = result[1] if len(result) > 1 else ""
            conf = float(result[2]) if len(result) > 2 else 0.0
            if text:
                raw_preview.append(f"{text}:{conf:.2f}")
            normalized = self._normalize_candidate(text)
            if normalized:
                hits.append((normalized, conf))
        if self.debug and raw_preview and not hits:
            self._log(
                f"[OCR][easyocr][{debug_tag}] raw_no_norm={raw_preview[:3]}"
            )
        return hits, raw_preview

    def _read_tesseract(
        self, image: np.ndarray, debug_tag: str = ""
    ) -> Tuple[List[Tuple[str, float]], List[str]]:
        if self.tesseract_module is None:
            return [], []

        config = (
            "--oem 3 --psm 7 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        hits: List[Tuple[str, float]] = []
        raw_preview: List[str] = []

        try:
            output_cls = getattr(self.tesseract_module, "Output", None)
            if output_cls is not None:
                data = self.tesseract_module.image_to_data(
                    image, config=config, output_type=output_cls.DICT
                )
                texts = data.get("text", [])
                confs = data.get("conf", [])
                tokens = []
                token_confs: List[float] = []
                for token, conf_raw in zip(texts, confs):
                    token = str(token).strip()
                    try:
                        conf_value = float(conf_raw)
                    except Exception:
                        conf_value = -1.0
                    if not token or conf_value < 15.0:
                        continue
                    tokens.append(token)
                    token_confs.append(conf_value)
                    raw_preview.append(f"{token}:{conf_value:.1f}")

                if tokens:
                    normalized = self._normalize_candidate("".join(tokens))
                    if normalized:
                        conf = float(np.mean(token_confs) / 100.0)
                        hits.append((normalized, conf))
        except Exception:
            pass

        if hits:
            return hits, raw_preview

        try:
            text = self.tesseract_module.image_to_string(image, config=config)
        except Exception:
            text = ""
        if text.strip():
            raw_preview.append(text.strip())
        normalized = self._normalize_candidate(text)
        if normalized:
            hits.append((normalized, 0.45 + min(0.20, len(normalized) * 0.02)))
        if self.debug and raw_preview and not hits:
            self._log(
                f"[OCR][tesseract][{debug_tag}] raw_no_norm={raw_preview[:3]}"
            )
        return hits, raw_preview

    def recognize(
        self, vehicle_crop: np.ndarray
    ) -> Tuple[Optional[str], Optional[float], Optional[np.ndarray]]:
        crop_h, crop_w = (vehicle_crop.shape[:2] if vehicle_crop is not None else (0, 0))
        candidates = self._extract_plate_candidates(vehicle_crop)
        if not candidates:
            if self.debug:
                self._log(f"[OCR] no_candidates crop={crop_w}x{crop_h}")
            return None, None, None

        best_text = None
        best_conf = 0.0
        best_total = -1.0
        best_plate_roi = candidates[0]
        total_variant_calls = 0
        total_hits = 0
        raw_preview_pool: List[str] = []

        for candidate_idx, plate_candidate in enumerate(candidates):
            variants = self._prepare_ocr_variants(plate_candidate)
            if not variants:
                continue

            for variant_idx, image in enumerate(variants):
                debug_tag = f"cand={candidate_idx} var={variant_idx}"
                if self.backend == "easyocr":
                    hits, raw_preview = self._read_easyocr(image, debug_tag=debug_tag)
                elif self.backend == "pytesseract":
                    hits, raw_preview = self._read_tesseract(image, debug_tag=debug_tag)
                else:
                    hits, raw_preview = [], []

                total_variant_calls += 1
                total_hits += len(hits)
                if raw_preview:
                    raw_preview_pool.extend(raw_preview[:2])

                for normalized, conf in hits:
                    total_score = self._score_hit(normalized, conf, plate_candidate)
                    if total_score > best_total:
                        best_total = total_score
                        best_text = normalized
                        best_conf = float(max(0.0, min(1.0, conf)))
                        best_plate_roi = plate_candidate.copy()

                if best_total >= OCR_EARLY_ACCEPT_SCORE and best_conf >= OCR_EARLY_ACCEPT_CONF:
                    break

            if best_total >= OCR_EARLY_ACCEPT_SCORE and best_conf >= OCR_EARLY_ACCEPT_CONF:
                break

        if self.debug:
            if best_text is not None:
                self._log(
                    f"[OCR] ok crop={crop_w}x{crop_h} candidates={len(candidates)} "
                    f"variant_calls={total_variant_calls} hits={total_hits} "
                    f"best={best_text} conf={best_conf:.2f} total={best_total:.2f}"
                )
            else:
                preview = raw_preview_pool[:4]
                self._log(
                    f"[OCR] fail crop={crop_w}x{crop_h} candidates={len(candidates)} "
                    f"variant_calls={total_variant_calls} hits={total_hits} raw={preview}"
                )

        if best_text is None:
            return None, None, best_plate_roi
        return best_text, best_conf, best_plate_roi
