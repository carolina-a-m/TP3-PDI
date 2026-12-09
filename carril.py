# carril.py
import cv2
import numpy as np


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