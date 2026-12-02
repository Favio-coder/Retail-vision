"""Cuenta personas en un video desde la línea de comandos.

Los resultados se guardan en results/runs/<fecha>_<video>/ (los mismos que muestra la interfaz web).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from processor import LineSettings, Settings, new_run_dir, process_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detecta, sigue y cuenta personas en un video usando YOLO26n + ByteTrack en CPU."
    )
    parser.add_argument("video", type=Path, help="Ruta al archivo de video de entrada")
    parser.add_argument(
        "--sample-fps", type=float, default=5.0,
        help="Fotogramas analizados por segundo de video; 0 analiza todos (predeterminado: 5)",
    )
    parser.add_argument(
        "--min-seconds", type=float, default=0.6,
        help="Segundos mínimos que se debe seguir a una persona para contarla (predeterminado: 0.6)",
    )
    parser.add_argument(
        "--reid-seconds", type=float, default=4.0,
        help="Si alguien desaparece y reaparece dentro de este tiempo, cerca y con ropa parecida, "
             "conserva su número; 0 lo desactiva (predeterminado: 4)",
    )
    parser.add_argument("--confidence", type=float, default=0.35, help="Confianza mínima de detección")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolución de inferencia")
    parser.add_argument(
        "--mode", choices=("personas", "linea"), default="personas",
        help="linea: además cuenta entradas y salidas al cruzar una línea virtual",
    )
    parser.add_argument("--line", type=float, default=0.5, help="Modo linea: posición de la línea (0.05 a 0.95)")
    parser.add_argument("--axis", choices=("horizontal", "vertical"), default="horizontal",
                        help="Modo linea: orientación de la línea")
    parser.add_argument(
        "--direction", choices=("top-to-bottom", "bottom-to-top", "left-to-right", "right-to-left"),
        default="top-to-bottom", help="Modo linea: sentido que se registra como entrada",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = args.video.resolve()
    if not video_path.is_file():
        print(f"No se encontró el video: {video_path}", file=sys.stderr)
        return 2
    if not 0.0 < args.confidence < 1.0:
        print("--confidence debe estar entre 0 y 1", file=sys.stderr)
        return 2
    if args.sample_fps < 0 or args.min_seconds < 0 or args.reid_seconds < 0:
        print("--sample-fps, --min-seconds y --reid-seconds no pueden ser negativos", file=sys.stderr)
        return 2

    line = None
    if args.mode == "linea":
        if not 0.05 <= args.line <= 0.95:
            print("--line debe estar entre 0.05 y 0.95", file=sys.stderr)
            return 2
        valid = {"top-to-bottom", "bottom-to-top"} if args.axis == "horizontal" else {"left-to-right", "right-to-left"}
        if args.direction not in valid:
            print(f"La dirección {args.direction} no corresponde a una línea {args.axis}.", file=sys.stderr)
            return 2
        line = LineSettings(axis=args.axis, position=args.line, direction=args.direction)

    settings = Settings(
        sample_fps=args.sample_fps, confidence=args.confidence, imgsz=args.imgsz,
        min_seconds=args.min_seconds, reid_seconds=args.reid_seconds, line=line,
    )
    run_dir = new_run_dir(video_path.name)

    last_shown = -1

    def show_progress(fraction: float, message: str) -> None:
        nonlocal last_shown
        percent = int(fraction * 100)
        if percent != last_shown:
            last_shown = percent
            print(f"\r{percent:3d}%  {message}   ", end="", flush=True)

    try:
        summary = process_video(video_path, run_dir, settings, show_progress)
    except ValueError as error:
        print(f"\n{error}", file=sys.stderr)
        return 2
    print()
    print(f"Personas únicas: {summary['personas_unicas']} | Máximo en escena: {summary['max_en_escena']}"
          f" | Promedio en escena: {summary['promedio_en_escena']}")
    if line is not None:
        print(f"Entradas: {summary['entradas']} | Salidas: {summary['salidas']}")
    print(f"Resultados: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
