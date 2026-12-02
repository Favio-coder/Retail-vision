"""Interfaz web de RetailVision AI.

Ejecutar con:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from processor import RUNS_DIR, Settings, format_seconds, new_run_dir, process_video  # noqa: E402

VIDEOS_DIR = ROOT / "data" / "videos"

st.set_page_config(page_title="RetailVision AI", page_icon="👥", layout="wide")


# ---------- utilidades ----------

def save_upload(uploaded) -> Path:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    target = VIDEOS_DIR / Path(uploaded.name).name
    data = uploaded.getbuffer()
    counter = 2
    while target.exists():
        if target.stat().st_size == len(data) and target.read_bytes() == bytes(data):
            return target  # el mismo video ya estaba guardado: no se duplica
        target = VIDEOS_DIR / f"{Path(uploaded.name).stem}_{counter}{Path(uploaded.name).suffix}"
        counter += 1
    with target.open("wb") as f:
        f.write(data)
    return target


def list_runs() -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    runs = [p for p in RUNS_DIR.iterdir() if (p / "resumen.json").is_file()]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def clock_label(seconds: float, start: datetime | None) -> str:
    if start is None:
        return format_seconds(seconds)
    return (start + timedelta(seconds=seconds)).strftime("%H:%M:%S")


def photos_zip(run_dir: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for photo in sorted((run_dir / "personas").glob("*.jpg")):
            zf.write(photo, photo.name)
        for extra in ("personas.csv", "linea_tiempo.csv", "resumen.json", "momento_pico.jpg"):
            if (run_dir / extra).is_file():
                zf.write(run_dir / extra, extra)
    return buffer.getvalue()


# ---------- resultados ----------

def show_run(run_dir: Path, context: str) -> None:
    """Muestra un análisis. `context` distingue las pestañas, porque el mismo análisis
    puede aparecer a la vez en "Nuevo análisis" y en "Historial"."""
    key = f"{context}_{run_dir.name}"
    summary = json.loads((run_dir / "resumen.json").read_text(encoding="utf-8"))
    start_text = summary.get("ajustes", {}).get("recording_start")
    start = datetime.fromisoformat(start_text) if start_text else None

    st.subheader(f"Resultados: {summary['video']}")
    st.caption(
        f"Procesado el {summary['procesado'].replace('T', ' ')} · {summary['modelo']} · "
        f"{summary['resolucion']} · {summary['fps_analizados']} fotogramas analizados por segundo"
        + (f" · {summary['reidentificaciones']} reapariciones unidas a la misma persona"
           if summary.get("reidentificaciones") else "")
    )

    cols = st.columns(5)
    cols[0].metric("Personas únicas", summary["personas_unicas"])
    cols[1].metric("Máximo a la vez", summary["max_en_escena"])
    cols[2].metric("Promedio en escena", summary["promedio_en_escena"])
    cols[3].metric("Permanencia promedio", format_seconds(summary["permanencia_promedio_s"]))
    cols[4].metric("Momento pico", clock_label(summary["momento_pico_s"], start))
    if summary.get("entradas") is not None:
        cols = st.columns(5)
        cols[0].metric("Entradas", summary["entradas"])
        cols[1].metric("Salidas", summary["salidas"])

    timeline = pd.read_csv(run_dir / "linea_tiempo.csv", encoding="utf-8-sig")
    people = pd.read_csv(run_dir / "personas.csv", encoding="utf-8-sig")

    st.markdown("#### Personas en escena a lo largo del video")
    chart = timeline.copy()
    if start is not None:
        chart["hora"] = [start + timedelta(seconds=int(s)) for s in chart["segundo"]]
        x_axis = "hora"
    else:
        x_axis = "segundo"
    chart = chart.rename(columns={"personas_en_escena": "Personas en escena", "llegadas": "Llegadas"})
    st.line_chart(chart, x=x_axis, y=["Personas en escena", "Llegadas"], height=280)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Momento con más personas")
        if (run_dir / "momento_pico.jpg").is_file():
            st.image(str(run_dir / "momento_pico.jpg"),
                     caption=f"{summary['max_en_escena']} personas · {clock_label(summary['momento_pico_s'], start)}")
    with right:
        st.markdown("#### Video analizado")
        if (run_dir / "video_anotado.mp4").is_file():
            st.video(str(run_dir / "video_anotado.mp4"))

    st.markdown(f"#### Personas detectadas ({len(people)})")
    if people.empty:
        st.info("No se confirmó ninguna persona en este video.")
    else:
        per_row = 8
        rows = list(people.itertuples(index=False))
        for start_index in range(0, len(rows), per_row):
            columns = st.columns(per_row)
            for column, person in zip(columns, rows[start_index:start_index + per_row]):
                photo = run_dir / person.foto
                with column:
                    if photo.is_file():
                        st.image(str(photo), width="stretch")
                    st.caption(
                        f"**Persona {person.persona}**  \n"
                        f"{clock_label(person.aparece_s, start)} – {clock_label(person.desaparece_s, start)}"
                    )

        with st.expander("Tabla de personas"):
            table = people.drop(columns=["foto"]).copy()
            for column in ("aparece_s", "desaparece_s", "foto_s"):
                table[column] = [clock_label(v, start) for v in table[column]]
            table = table.rename(columns={
                "persona": "Persona", "aparece_s": "Aparece", "desaparece_s": "Desaparece",
                "permanencia_s": "Permanencia (s)", "foto_s": "Momento de la foto", "confianza": "Confianza",
            })
            st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("#### Descargas")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Personas (CSV)", (run_dir / "personas.csv").read_bytes(),
                       f"{run_dir.name}_personas.csv", "text/csv", key=f"p_{key}")
    d2.download_button("Línea de tiempo (CSV)", (run_dir / "linea_tiempo.csv").read_bytes(),
                       f"{run_dir.name}_linea_tiempo.csv", "text/csv", key=f"t_{key}")
    d3.download_button("Fotos y datos (ZIP)", photos_zip(run_dir), f"{run_dir.name}.zip",
                       "application/zip", key=f"z_{key}")
    if (run_dir / "video_anotado.mp4").is_file():
        d4.download_button("Video anotado (MP4)", (run_dir / "video_anotado.mp4").read_bytes(),
                           f"{run_dir.name}.mp4", "video/mp4", key=f"v_{key}")
    st.caption(f"Carpeta de resultados: `{run_dir}`")


# ---------- barra lateral ----------

with st.sidebar:
    st.header("Ajustes del análisis")
    sample_fps = st.slider(
        "Fotogramas analizados por segundo", 1, 25, 5,
        help="Menos fotogramas = más rápido. Para contar personas, 5 suele ser suficiente.",
    )
    confidence = st.slider(
        "Confianza mínima de detección", 0.10, 0.90, 0.35, 0.05,
        help="Más alta = menos detecciones falsas, pero puede omitir personas lejanas o tapadas.",
    )
    min_seconds = st.slider(
        "Tiempo mínimo para contar a alguien (s)", 0.2, 3.0, 0.6, 0.1,
        help="Descarta detecciones muy breves que suelen ser errores.",
    )
    reid_seconds = st.slider(
        "Reconocer a quien reaparece (s)", 0.0, 10.0, 4.0, 0.5,
        help="Si alguien queda tapado y vuelve a aparecer dentro de este tiempo, cerca del mismo lugar "
             "y con ropa parecida, conserva su número en lugar de contarse dos veces. 0 lo desactiva.",
    )
    use_start = st.checkbox("Indicar hora de inicio de la grabación",
                            help="Muestra las horas reales en lugar del tiempo del video.")
    recording_start = None
    if use_start:
        start_date = st.date_input("Fecha", value=date.today())
        start_time = st.time_input("Hora de inicio", value=time(9, 0), step=60)
        recording_start = datetime.combine(start_date, start_time).isoformat()


# ---------- página principal ----------

st.title("👥 RetailVision AI")
st.write("Sube un video de tu cámara para contar personas, ver en qué momentos hubo más gente y obtener una foto de cada persona.")

tab_new, tab_history = st.tabs(["Nuevo análisis", "Historial"])

with tab_new:
    uploaded = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv", "m4v"])
    if uploaded is not None and st.button("Procesar video", type="primary"):
        video_path = save_upload(uploaded)
        run_dir = new_run_dir(video_path.name)
        settings = Settings(sample_fps=sample_fps, confidence=confidence,
                            min_seconds=min_seconds, reid_seconds=reid_seconds,
                            recording_start=recording_start)
        bar = st.progress(0.0, text="Cargando modelo…")
        try:
            process_video(video_path, run_dir, settings,
                          lambda fraction, message: bar.progress(fraction, text=message))
        except ValueError as error:
            bar.empty()
            st.error(str(error))
        else:
            bar.empty()
            st.session_state["last_run"] = str(run_dir)
            st.success("Análisis terminado.")

    if "last_run" in st.session_state and Path(st.session_state["last_run"]).is_dir():
        show_run(Path(st.session_state["last_run"]), "nuevo")

with tab_history:
    runs = list_runs()
    if not runs:
        st.info("Todavía no hay análisis guardados.")
    else:
        def run_label(path: Path) -> str:
            data = json.loads((path / "resumen.json").read_text(encoding="utf-8"))
            return f"{data['procesado'].replace('T', ' ')} · {data['video']} · {data['personas_unicas']} personas"

        selected = st.selectbox("Análisis", runs, format_func=run_label)
        if selected is not None:
            show_run(selected, "historial")
