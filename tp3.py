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
