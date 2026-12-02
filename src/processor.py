"""Núcleo de RetailVision AI: detecta, sigue y cuenta personas en un video.

Lo usan tanto el script de línea de comandos (count_people.py) como la interfaz web (app.py).
Cada análisis se guarda en su propia carpeta dentro de results/runs/.
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolo26n.pt"
RUNS_DIR = ROOT / "results" / "runs"

ProgressCallback = Callable[[float, str], None]


@dataclass
class LineSettings:
    axis: str = "horizontal"  # "horizontal" o "vertical"
    position: float = 0.5  # fracción de la altura (horizontal) o del ancho (vertical)
    direction: str = "top-to-bottom"  # sentido que se registra como entrada


@dataclass
class Settings:
    sample_fps: float = 5.0  # fotogramas analizados por segundo de video (0 = todos)
    confidence: float = 0.35
    imgsz: int = 640
    min_seconds: float = 0.6  # tiempo mínimo que se sigue a alguien para contarlo
    # Si alguien desaparece (por ejemplo, tapado por otra persona) y reaparece dentro de este
    # tiempo, cerca del mismo lugar y con ropa parecida, se le mantiene su número. 0 = desactivado.
    reid_seconds: float = 4.0
    line: LineSettings | None = None
    recording_start: str | None = None  # hora real de inicio del video, ISO 8601 (opcional)


# Reidentificación: una persona "nueva" se une a una que desapareció hace poco si
# reaparece a menos de REID_MAX_DISTANCE alturas de persona y su ropa se parece al menos REID_MIN_SIMILARITY.
REID_MAX_DISTANCE = 1.0
REID_MIN_SIMILARITY = 0.75
CLEAN_IOU = 0.15  # superposición máxima con otra persona para considerar "limpia" una muestra
MAX_APPEARANCE_SAMPLES = 30


@dataclass
class _Photo:
    score: float = -1.0
    conf: float = 0.0
    t: float = 0.0
    crop: np.ndarray | None = field(default=None, repr=False)

    def offer(self, score: float, conf: float, t: float, crop_fn: Callable[[], np.ndarray]) -> None:
        if score > self.score:
            self.score, self.conf, self.t, self.crop = score, conf, t, crop_fn()


@dataclass
class _Appearance:
    """Promedio de histogramas de color (parte de arriba y de abajo del cuerpo)."""
    clean_sum: np.ndarray | None = field(default=None, repr=False)
    clean_n: int = 0
    any_sum: np.ndarray | None = field(default=None, repr=False)
    any_n: int = 0

    def add(self, descriptor: np.ndarray, clean: bool) -> None:
        if clean and self.clean_n < MAX_APPEARANCE_SAMPLES:
            self.clean_sum = descriptor if self.clean_sum is None else self.clean_sum + descriptor
            self.clean_n += 1
        if self.any_n < MAX_APPEARANCE_SAMPLES:
            self.any_sum = descriptor if self.any_sum is None else self.any_sum + descriptor
            self.any_n += 1

    def merge(self, other: "_Appearance") -> None:
        for attr_sum, attr_n in (("clean_sum", "clean_n"), ("any_sum", "any_n")):
            other_sum = getattr(other, attr_sum)
            if other_sum is not None:
                own = getattr(self, attr_sum)
                setattr(self, attr_sum, other_sum.copy() if own is None else own + other_sum)
                setattr(self, attr_n, getattr(self, attr_n) + getattr(other, attr_n))

    def mean(self) -> np.ndarray | None:
        # Prefiere muestras en que la persona no estaba superpuesta con otra.
        if self.clean_n:
            return self.clean_sum / self.clean_n
        if self.any_n:
            return self.any_sum / self.any_n
        return None


@dataclass
class _Person:
    number: int
    first_t: float
    last_t: float
    last_box: tuple[int, int, int, int]
    photo: _Photo
    appearance: _Appearance
    crossed: bool = False


@dataclass
class _Track:
    first_t: float
    first_box: tuple[int, int, int, int]
    person: _Person | None = None  # se asigna al confirmar la persona
    hits: int = 0
    photo: _Photo = field(default_factory=_Photo)  # mejor foto antes de confirmar
    appearance: _Appearance = field(default_factory=_Appearance)
    side: int | None = None


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _appearance_descriptor(crop: np.ndarray) -> np.ndarray | None:
    """Histogramas HSV de la mitad superior e inferior del cuerpo, sin los bordes del recuadro."""
    h, w = crop.shape[:2]
    body = crop[int(h * 0.1):int(h * 0.95), int(w * 0.2):int(w * 0.8)]
    if body.shape[0] < 8 or body.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    middle = hsv.shape[0] // 2
    parts = []
    for part in (hsv[:middle], hsv[middle:]):
        hist = cv2.calcHist([part], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        parts.append(hist / (hist.sum() + 1e-9))
    return np.concatenate(parts)


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Coeficiente de Bhattacharyya promedio de ambas mitades (1 = idénticos)."""
    half = len(a) // 2
    return float((np.sqrt(a[:half] * b[:half]).sum() + np.sqrt(a[half:] * b[half:]).sum()) / 2)


def _center_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Distancia entre centros, medida en alturas de persona."""
    height = max(a[3] - a[1], b[3] - b[1], 1)
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / height


def _find_returning_person(track: _Track, persons: list[_Person], max_gap: float) -> _Person | None:
    descriptor = track.appearance.mean()
    if max_gap <= 0 or descriptor is None:
        return None
    best, best_score = None, -math.inf
    for person in persons:
        gap = track.first_t - person.last_t
        if not 0 < gap <= max_gap:
            continue  # seguía visible cuando apareció la nueva, o desapareció hace mucho
        distance = _center_distance(person.last_box, track.first_box)
        if distance > REID_MAX_DISTANCE:
            continue
        person_descriptor = person.appearance.mean()
        if person_descriptor is None:
            continue
        similarity = _similarity(descriptor, person_descriptor)
        if similarity < REID_MIN_SIMILARITY:
            continue
        score = similarity - 0.2 * distance
        if score > best_score:
            best, best_score = person, score
    return best


def new_run_dir(video_name: str) -> Path:
    stem = re.sub(r"[^\w\-]+", "_", Path(video_name).stem).strip("_") or "video"
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{stem}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{stem}_{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir


def _to_browser_mp4(source: Path, target: Path) -> bool:
    """Convierte a H.264 para que el video se reproduzca en el navegador."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    completed = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(target)],
        capture_output=True, creationflags=flags,
    )
    return completed.returncode == 0 and target.is_file()


def _draw_label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    y = max(th + 6, y)
    cv2.rectangle(image, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(image, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


PHOTO_SIZE = (200, 300)  # ancho x alto de las fotos de la galería


def _fit_photo(crop: np.ndarray) -> np.ndarray:
    """Ajusta el recorte a un tamaño fijo sin deformarlo, rellenando con gris."""
    target_w, target_h = PHOTO_SIZE
    h, w = crop.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)
    canvas = np.full((target_h, target_w, 3), 235, dtype=np.uint8)
    x, y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def process_video(
    video_path: Path,
    run_dir: Path,
    settings: Settings,
    progress: ProgressCallback | None = None,
) -> dict:
    """Procesa un video y guarda en run_dir el video anotado, fotos, CSV y resumen.json."""
    video_path = Path(video_path)
    run_dir = Path(run_dir)
    photos_dir = run_dir / "personas"
    photos_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV no pudo abrir el video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("El video no reporta dimensiones válidas.")
    if fps <= 0:
        fps = 25.0

    step = 1 if settings.sample_fps <= 0 else max(1, round(fps / settings.sample_fps))
    analysis_fps = fps / step
    min_hits = max(2, math.ceil(settings.min_seconds * analysis_fps))

    raw_video = run_dir / "_video_temp.mp4"
    final_video = run_dir / "video_anotado.mp4"
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), analysis_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("OpenCV no pudo crear el video de salida.")

    line = settings.line
    line_position = 0
    direction_sign = 1
    if line is not None:
        line_position = int((height if line.axis == "horizontal" else width) * line.position)
        direction_sign = 1 if line.direction in ("top-to-bottom", "left-to-right") else -1

    model = YOLO(str(MODEL_PATH))
    tracks: dict[int, _Track] = {}
    persons: list[_Person] = []
    reidentified = 0
    entries = exits = 0
    frame_index = -1
    analyzed = 0
    samples: list[tuple[float, int]] = []  # (segundo, personas en escena)
    peak_count = -1
    peak_t = 0.0
    peak_frame: np.ndarray | None = None

    try:
        while True:
            if not cap.grab():
                break
            frame_index += 1
            if frame_index % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            analyzed += 1
            t = frame_index / fps

            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                conf=settings.confidence, imgsz=settings.imgsz, device="cpu", verbose=False,
            )[0]
            annotated = frame.copy()
            if line is not None:
                if line.axis == "horizontal":
                    cv2.line(annotated, (0, line_position), (width, line_position), (0, 220, 255), 2)
                else:
                    cv2.line(annotated, (line_position, 0), (line_position, height), (0, 220, 255), 2)

            in_scene = 0
            boxes = result.boxes
            if boxes is not None and boxes.id is not None and len(boxes) > 0:
                ids = boxes.id.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                frame_boxes = []
                for x1, y1, x2, y2 in boxes.xyxy.cpu().numpy().astype(int):
                    frame_boxes.append((max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2))))
                for index, (box, track_id, conf) in enumerate(zip(frame_boxes, ids, confs)):
                    x1, y1, x2, y2 = box
                    if x2 <= x1 or y2 <= y1:
                        continue
                    in_scene += 1
                    # Una muestra es "limpia" si la persona no se superpone con nadie más.
                    clean = all(_iou(box, other) < CLEAN_IOU for j, other in enumerate(frame_boxes) if j != index)
                    track = tracks.get(int(track_id))
                    if track is None:
                        track = tracks[int(track_id)] = _Track(first_t=t, first_box=box)
                    track.hits += 1

                    descriptor = _appearance_descriptor(frame[y1:y2, x1:x2])
                    if descriptor is not None:
                        (track.person.appearance if track.person else track.appearance).add(descriptor, clean)

                    # Mejor foto: grande, confiable y, de preferencia, sin otras personas encima.
                    score = float(conf) * math.sqrt((x2 - x1) * (y2 - y1)) * (1.0 if clean else 0.4)

                    def crop(x1=x1, y1=y1, x2=x2, y2=y2) -> np.ndarray:
                        pad_x, pad_y = int((x2 - x1) * 0.08), int((y2 - y1) * 0.05)
                        return frame[max(0, y1 - pad_y):min(height, y2 + pad_y),
                                     max(0, x1 - pad_x):min(width, x2 + pad_x)].copy()

                    (track.person.photo if track.person else track.photo).offer(score, float(conf), t, crop)

                    if track.person is None and track.hits >= min_hits:
                        person = _find_returning_person(track, persons, settings.reid_seconds)
                        if person is None:
                            person = _Person(number=len(persons) + 1, first_t=track.first_t, last_t=t,
                                             last_box=box, photo=track.photo, appearance=track.appearance)
                            persons.append(person)
                        else:
                            reidentified += 1
                            person.appearance.merge(track.appearance)
                            if track.photo.score > person.photo.score:
                                person.photo = track.photo
                        track.person = person
                        track.photo, track.appearance = _Photo(), _Appearance()
                    if track.person is not None:
                        track.person.last_t, track.person.last_box = t, box

                    event = ""
                    if line is not None:
                        position = (y1 + y2) // 2 if line.axis == "horizontal" else (x1 + x2) // 2
                        side = -1 if position < line_position else 1
                        if (track.side is not None and side != track.side
                                and track.person is not None and not track.person.crossed):
                            if (1 if track.side < side else -1) == direction_sign:
                                entries += 1
                                event = " entrada"
                            else:
                                exits += 1
                                event = " salida"
                            track.person.crossed = True
                        track.side = side

                    if track.person is not None:
                        color = (90, 215, 110)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        _draw_label(annotated, f"Persona {track.person.number}{event}", x1, y1, color)
                    else:
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (170, 170, 170), 1)

            panel = [f"En escena: {in_scene}", f"Personas unicas: {len(persons)}"]
            if line is not None:
                panel += [f"Entradas: {entries}", f"Salidas: {exits}"]
            panel.append(f"Tiempo: {format_seconds(t)}")
            cv2.rectangle(annotated, (8, 8), (250, 18 + 24 * len(panel)), (25, 25, 25), -1)
            for i, text in enumerate(panel):
                cv2.putText(annotated, text, (18, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255) if i == 0 else (120, 240, 140), 2, cv2.LINE_AA)
            writer.write(annotated)

            samples.append((t, in_scene))
            if in_scene > peak_count:
                peak_count, peak_t, peak_frame = in_scene, t, annotated

            if progress and total_frames:
                progress(min(frame_index / total_frames, 1.0), f"Analizando {format_seconds(t)} de {format_seconds(total_frames / fps)}")
    finally:
        cap.release()
        writer.release()

    if analyzed == 0:
        raise ValueError("No se pudo leer ningún fotograma del video.")

    if progress:
        progress(1.0, "Guardando resultados")

    # Fotos y tabla de personas confirmadas, en orden de número.
    people = []
    for person in persons:
        photo_name = f"persona_{person.number:03d}.jpg"
        if person.photo.crop is not None and person.photo.crop.size:
            cv2.imwrite(str(photos_dir / photo_name), _fit_photo(person.photo.crop))
        people.append({
            "persona": person.number,
            "aparece_s": round(person.first_t, 2),
            "desaparece_s": round(person.last_t, 2),
            "permanencia_s": round(person.last_t - person.first_t, 2),
            "foto_s": round(person.photo.t, 2),
            "confianza": round(person.photo.conf, 3),
            "foto": f"personas/{photo_name}",
        })
    with (run_dir / "personas.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["persona", "aparece_s", "desaparece_s", "permanencia_s", "foto_s", "confianza", "foto"]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(people)

    # Línea de tiempo por segundo: máximo de personas en escena y personas que llegan.
    duration = (frame_index + 1) / fps
    seconds = int(math.ceil(duration)) or 1
    per_second = [0] * seconds
    for t, count in samples:
        index = min(int(t), seconds - 1)
        per_second[index] = max(per_second[index], count)
    arrivals = [0] * seconds
    for person in people:
        arrivals[min(int(person["aparece_s"]), seconds - 1)] += 1
    with (run_dir / "linea_tiempo.csv").open("w", newline="", encoding="utf-8-sig") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["segundo", "personas_en_escena", "llegadas"])
        for second in range(seconds):
            csv_writer.writerow([second, per_second[second], arrivals[second]])

    if peak_frame is not None:
        cv2.imwrite(str(run_dir / "momento_pico.jpg"), peak_frame)

    if _to_browser_mp4(raw_video, final_video):
        raw_video.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_video), final_video)

    stays = [p["permanencia_s"] for p in people]
    summary = {
        "video": video_path.name,
        "procesado": datetime.now().isoformat(timespec="seconds"),
        "modelo": "YOLO26n + ByteTrack (CPU)",
        "ajustes": asdict(settings),
        "resolucion": f"{width}x{height}",
        "fps_video": round(fps, 2),
        "fps_analizados": round(analysis_fps, 2),
        "duracion_s": round(duration, 2),
        "fotogramas_analizados": analyzed,
        "personas_unicas": len(people),
        "reidentificaciones": reidentified,
        "max_en_escena": max(peak_count, 0),
        "promedio_en_escena": round(sum(c for _, c in samples) / len(samples), 2),
        "momento_pico_s": round(peak_t, 2),
        "permanencia_promedio_s": round(sum(stays) / len(stays), 2) if stays else 0.0,
        "entradas": entries if line is not None else None,
        "salidas": exits if line is not None else None,
    }
    (run_dir / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
