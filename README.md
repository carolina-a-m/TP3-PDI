# TP3 – Procesamiento de Imágenes

Trabajo práctico de procesamiento de video en Python usando OpenCV, NumPy y Matplotlib:

- **Detección de carril** – Detección de las dos líneas que delimitan el carril por el que circula el auto en los videos `ruta_1.mp4` y `ruta_2.mp4`, y generación de un video de salida con esas líneas resaltadas en azul.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── TUIA_PDI_TP3_2026_C2.pdf
├── Informe
├── tp3.py
├── ruta_1.mp4
├── ruta_2.mp4
├── ruta_1_carril.mp4      (se genera al ejecutar tp3.py)
└── ruta_2_carril.mp4      (se genera al ejecutar tp3.py)
```

### Versiones de las librerías

Librerías que usa directamente el script:

| Librería        | Versión    |
|-----------------|------------|
| opencv-python   | 5.1.0.95   |
| numpy           | 2.5.5      |
| matplotlib      | 3.11.2     |

Dependencias que se instalan junto con Matplotlib:

| Librería          | Versión |
|-------------------|---------|
| contourpy         | 1.4.0   |
| cycler            | 0.12.1  |
| fonttools         | 4.69.1  |
| kiwisolver        | 1.5.1   |
| packaging         | 26.4    |
| pillow            | 13.0.0  |
| pyparsing         | 3.3.3   |
| python-dateutil   | 4.0.0   |
| tzdata            | 2026.6  |

Todas las versiones están fijadas en `requirements.txt`.

## Instalación

1. Crear y activar un entorno virtual:

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
```

2. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

Desde la carpeta del repositorio:

```bash
python tp3.py
```

Para cada video, el script:

1. Muestra una figura con las etapas del procesamiento sobre el primer frame: escala de grises, bordes (Canny), región de interés, bordes dentro de la región de interés, segmentos de Hough y carril detectado. Al cerrar la figura comienza el procesamiento del video.
2. Procesa el video frame a frame, mostrándolo en pantalla con las líneas del carril en azul, y lo guarda como `ruta_1_carril.mp4` / `ruta_2_carril.mp4`.
3. Informa por consola la cantidad de frames procesados y el archivo generado.

Mientras se reproduce un video, la tecla `q` (con la ventana del video seleccionada) corta el procesamiento. En ese caso el video de salida queda grabado solo hasta ese frame.
