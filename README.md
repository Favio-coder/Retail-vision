# RetailVision AI

Conteo local de personas en videos con YOLO26n + ByteTrack. Todo se ejecuta en CPU, en tu PC: sube un video y obtienes cuántas personas pasaron, en qué momentos hubo más gente y una foto de cada persona.

## Entorno instalado

- Windows y Python 3.14
- PyTorch CPU y TorchVision
- Ultralytics, OpenCV, lap (ByteTrack), Streamlit, pandas, imageio-ffmpeg
- Pesos `models/yolo26n.pt`

Para reinstalar las dependencias:

```powershell
.\backend\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Interfaz web

```powershell
.\backend\.venv\Scripts\python.exe -m streamlit run app.py
```

Ejecútalo desde la carpeta del proyecto y abre http://localhost:8501 en el navegador. Desde ahí puedes:

- **Subir un video** y procesarlo con una barra de progreso. El video subido se guarda en `data\videos`.
- **Ver las estadísticas:** personas únicas, máximo a la vez, promedio en escena, permanencia promedio y momento pico.
- **Ver el gráfico** de personas en escena y llegadas por segundo.
- **Ver la captura** del momento con más gente y el video anotado.
- **Revisar la galería** con una foto de cada persona y el intervalo en que aparece.
- **Descargar** los CSV, las fotos (ZIP) y el video anotado.
- **Consultar el historial** de análisis anteriores.

En la barra lateral se ajusta:

- **Fotogramas analizados por segundo:** menos es más rápido; 5 suele bastar para contar personas.
- **Confianza mínima de detección.**
- **Tiempo mínimo para contar a alguien:** descarta detecciones muy breves.
- **Reconocer a quien reaparece:** 4 s por defecto. Si alguien queda tapado y vuelve a aparecer dentro de ese tiempo, cerca del mismo lugar y con ropa de colores parecidos, conserva su número en lugar de contarse dos veces. 0 lo desactiva. En la línea de comandos es `--reid-seconds`.
- **Hora de inicio de la grabación** (opcional): muestra horas reales en lugar del tiempo del video.

No toques la página mientras procesa un video: Streamlit reinicia el análisis si cambias algún ajuste a mitad del proceso.

## Línea de comandos

```powershell
.\backend\.venv\Scripts\python.exe .\src\count_people.py .\data\videos\video.mp4
```

Opciones principales: `--sample-fps` (5 por defecto; 0 analiza todos los fotogramas), `--min-seconds`, `--confidence` e `--imgsz`.

### Modo línea (entradas y salidas)

Sirve cuando la cámara ve a la gente cruzar de un lado a otro de la imagen, por ejemplo una puerta vista de lado o desde arriba. No funciona con cámaras que miran un pasillo de frente: la gente se acerca o se aleja, pero su centro casi no se desplaza en la imagen y nunca cruza la línea.

```powershell
.\backend\.venv\Scripts\python.exe .\src\count_people.py .\data\videos\video.mp4 --mode linea --axis horizontal --line 0.5 --direction top-to-bottom
```

`--line` acepta un valor entre 0.05 y 0.95 que indica la posición relativa de la línea. Para una línea vertical, usa `--axis vertical` con `--direction left-to-right` o `right-to-left`.

## Resultados

Cada análisis, tanto de la web como de la línea de comandos, se guarda en `results\runs\<fecha>_<video>\`:

| Archivo | Contenido |
|---|---|
| `resumen.json` | Totales, ajustes usados y datos del video |
| `personas.csv` | Una fila por persona: cuándo aparece y desaparece, permanencia y foto |
| `linea_tiempo.csv` | Personas en escena y llegadas por segundo |
| `personas\persona_NNN.jpg` | La mejor foto de cada persona |
| `momento_pico.jpg` | Captura del momento con más gente |
| `video_anotado.mp4` | Video con recuadros y numeración (H.264, se reproduce en el navegador) |

## Código

- `src/processor.py`: núcleo de detección, seguimiento, conteo y generación de resultados.
- `src/count_people.py`: línea de comandos.
- `app.py`: interfaz web (Streamlit).

## Notas

- YOLO26n es un modelo nano y puede omitir personas pequeñas, lejanas o tapadas.
- La reidentificación compara colores de ropa, posición y tiempo. Si alguien queda tapado más tiempo del configurado o reaparece lejos de donde desapareció, puede contarse dos veces. En escenas con mucha gente vestida parecido, subir mucho ese tiempo puede unir a personas distintas. Revisa la galería y el video anotado antes de usar las cifras como resultado final.
- Las fotos de personas son datos personales: guárdalas con cuidado y revisa qué exige la normativa de tu país sobre videovigilancia (por ejemplo, avisos visibles en la tienda).
