import cv2
import numpy as np
import matplotlib.pyplot as plt

def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=True, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)

# --- Parametros ---
CANNY_T1, CANNY_T2 = 50, 150

HOUGH_RHO = 1 
HOUGH_THETA = np.pi / 180
HOUGH_UMBRAL = 20
HOUGH_LONG_MIN = 20
HOUGH_SEPARACION_MAX = 100

# Deteccion de segmentos
def mascara_roi(H, W):
    vertices = np.array([[(int(0.10 * W), H),
                          (int(0.46 * W), int(0.59 * H)),
                          (int(0.54 * W), int(0.59 * H)),
                          (int(0.94 * W), H)]], dtype=np.int32)
    mascara = np.zeros((H, W), dtype=np.uint8)
    #AYUDA #2 de la consigna
    cv2.fillPoly(mascara, vertices, 255)
    return mascara, vertices

def detectar_segmentos(frame, mascara):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    #Suavizado y bordes con Canny.
    gris_blur = cv2.GaussianBlur(gris, ksize=(3, 3), sigmaX=2)
    bordes = cv2.Canny(gris_blur, threshold1=CANNY_T1, threshold2=CANNY_T2)
    bordes_roi = cv2.bitwise_and(bordes, mascara)
    #Segmentos de recta con la transformada de Hough.
    lineas = cv2.HoughLinesP(bordes_roi, HOUGH_RHO, HOUGH_THETA, HOUGH_UMBRAL, np.array([]),
                             minLineLength=HOUGH_LONG_MIN, maxLineGap=HOUGH_SEPARACION_MAX)
    if lineas is None:
        segmentos = np.zeros((0, 4), dtype=int)
    else:
        segmentos = lineas.reshape(-1, 4)
    return gris, bordes, bordes_roi, segmentos

# --- Armado del carril (Caro) ---
def lineas_carril(segmentos, alto, ancho, y_tope_frac=0.6, pend_min=0.4):
    """
    Recibe los segmentos de HoughLinesP y devuelve (linea_izq, linea_der).
    Cada línea es (x1, y1, x2, y2), o None si no se encontró.
    """
    if segmentos is None or len(segmentos) == 0:
        return None, None

    segmentos = np.asarray(segmentos).reshape(-1, 4)
    izq, der = [], []  # cada elemento: (pendiente, ordenada, longitud)

    for x1, y1, x2, y2 in segmentos:
        if x1 == x2:
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) < pend_min:  # descarta los casi horizontales
            continue
        b = y1 - m * x1
        largo = np.hypot(x2 - x1, y2 - y1)
        if m < 0 and x1 < ancho / 2 and x2 < ancho / 2:
            izq.append((m, b, largo))
        elif m > 0 and x1 > ancho / 2 and x2 > ancho / 2:
            der.append((m, b, largo))

    y_abajo = alto
    y_tope = int(alto * y_tope_frac)

    def promediar(lista):
        if not lista:
            return None
        m, b, l = np.array(lista).T
        m_prom = np.average(m, weights=l)
        b_prom = np.average(b, weights=l)
        x_abajo = int((y_abajo - b_prom) / m_prom)
        x_tope = int((y_tope - b_prom) / m_prom)
        return (x_abajo, y_abajo, x_tope, y_tope)

    return promediar(izq), promediar(der)


def dibujar_carril(frame, linea_izq, linea_der, color=(255, 0, 0), grosor=8):
    """Dibuja las líneas en azul (BGR = 255, 0, 0)."""
    salida = frame.copy()
    for linea in (linea_izq, linea_der):
        if linea is not None:
            x1, y1, x2, y2 = linea
            cv2.line(salida, (x1, y1), (x2, y2), color, grosor)
    return salida


# --- Lectura y grabación del video (Caro) ---
def procesar_video(ruta_entrada, ruta_salida):
    cap = cv2.VideoCapture(ruta_entrada)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(ruta_salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    mascara, _ = mascara_roi(alto, ancho)

    n = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            _, _, _, segmentos = detectar_segmentos(frame, mascara)
            izq, der = lineas_carril(segmentos, alto, ancho)
            resultado = dibujar_carril(frame, izq, der)
            out.write(resultado)

            cv2.imshow("Carril detectado", cv2.resize(resultado, (int(ancho / 2), int(alto / 2))))
            n += 1
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break
        else:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"{ruta_entrada}: {n} frames procesados -> {ruta_salida}")


if __name__ == "__main__":
    procesar_video("ruta_1.mp4", "ruta_1_carril.mp4")
    procesar_video("ruta_2.mp4", "ruta_2_carril.mp4")