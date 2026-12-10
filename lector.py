# Lee los caracteres de la patente mediante EasyOCR

from collections import Counter
from math import atan2, ceil, degrees, pi
from os import cpu_count
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageOps
import easyocr
import torch
from ultralytics import YOLO

# usa los modelos ocr guardados dentro del proyecto
CARPETA = Path(__file__).resolve().parent
RUTA_MODELOS_OCR = CARPETA / "modelos" / "easyocr"
RUTA_MODELOS_OCR.mkdir(parents=True, exist_ok=True)

# usa hasta dos hilos de cpu para leer las patentes
torch.set_num_threads(min(2, cpu_count() or 1))
lector = easyocr.Reader(
    ["en"],
    gpu=False,
    model_storage_directory=str(RUTA_MODELOS_OCR),
    user_network_directory=str(RUTA_MODELOS_OCR),
    download_enabled=True
)

FORMATOS = {4: "MODERNA", 2: "ANTIGUA"}
NUMERO_A_LETRA = str.maketrans("0123568", "OIZBSGB")
LETRA_A_NUMERO = str.maketrans("ODQCILTZSBG", "00001112586")
CONFIANZA_MINIMA = 0.75
LETRAS_PATENTE = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUMEROS_PATENTE = "0123456789"
CARACTERES_PATENTE = LETRAS_PATENTE + NUMEROS_PATENTE
SUFIJOS_RUIDO = ("CHILE", "CH1LE", "CHLE", "WILE", "CHIL", "HILE", "CHALE", "CHXLE", "CHLLE")
PALABRAS_RUIDO = set(SUFIJOS_RUIDO + ("CHI", "ILE"))

def cargar_foto(ruta):
    ruta = Path(ruta)
    if ruta.suffix.lower() != ".heic":
        return cv2.imread(str(ruta))

    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        print("Para abrir fotos HEIC, instala las librerias de requirements.txt.")
        return None

    register_heif_opener(thumbnails=False)
    try:
        with Image.open(ruta) as imagen:
            rgb = ImageOps.exif_transpose(imagen).convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError):
        return None

def formatear_patente(patente):
    return f"{patente[:2]} {patente[2:4]}-{patente[4:]}"

def limpiar_texto_ocr(texto):
    bloques = re.findall(r"[A-Z0-9]+", texto.upper())
    bloques_utiles = []
    for bloque in bloques:
        if bloque not in PALABRAS_RUIDO:
            bloques_utiles.append(bloque)

    # el texto bajo la patente puede quedar pegado a los caracteres
    limpio = "".join(bloques_utiles)
    for palabra in SUFIJOS_RUIDO:
        if len(limpio) >= 6 + len(palabra) and limpio.endswith(palabra):
            limpio = limpio[:-len(palabra)]
            break
    return limpio

def interpretar_lectura(texto):
    limpio = limpiar_texto_ocr(texto)

    candidatas = []
    for cantidad_letras, tipo in FORMATOS.items():
        candidata = limpio
        # si hay un caracter extra entre las letras y los numeros puede ser un remache
        if len(candidata) == 7 and candidata[cantidad_letras] in "0OQD":
            candidata = candidata[:cantidad_letras] + candidata[cantidad_letras + 1:]
        if len(candidata) != 6:
            continue

        letras = candidata[:cantidad_letras]
        numeros = candidata[cantidad_letras:]
        if letras.isalpha() and numeros.isdigit():
            return candidata, tipo, True

        letras_corregidas = letras.translate(NUMERO_A_LETRA)
        numeros_corregidos = numeros.translate(LETRA_A_NUMERO)
        corregida = letras_corregidas + numeros_corregidos
        cambios = contar_diferencias(candidata, corregida)
        if cambios == 1 and letras_corregidas.isalpha() and numeros_corregidos.isdigit():
            candidatas.append((corregida, tipo, False))

    if len(candidatas) == 1:
        return candidatas[0]
    return "", "", False

def contar_diferencias(texto_a, texto_b):
    diferencias = 0
    for caracter_a, caracter_b in zip(texto_a, texto_b):
        if caracter_a != caracter_b:
            diferencias += 1
    return diferencias

def ordenar_esquinas(esquinas):
    puntos = esquinas.reshape(4, 2).astype(np.float32)
    lados = []
    for indice in range(4):
        siguiente = (indice + 1) % 4
        lados.append(np.linalg.norm(puntos[indice] - puntos[siguiente]))

    # deja primero el lado largo de arriba y ordena las esquinas de izquierda a derecha
    if lados[1] + lados[3] > lados[0] + lados[2]:
        puntos = np.roll(puntos, -1, axis=0)
        lados = lados[1:] + lados[:1]
    if puntos[:2, 1].mean() > puntos[2:, 1].mean():
        puntos = np.roll(puntos, -2, axis=0)
    if puntos[0, 0] > puntos[1, 0]:
        puntos = puntos[[1, 0, 3, 2]]
    return puntos, max(lados[0], lados[2]), max(lados[1], lados[3])

def buscar_borde_patente(recorte):
    # busca el borde en una copia pequeña y devuelve las esquinas en la imagen original
    if recorte.size == 0:
        return None

    escala = min(1, 600 / max(recorte.shape[:2]))
    vista = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    gris = cv2.GaussianBlur(cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    umbral, clara = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, brillante = cv2.threshold(gris, min(250, umbral * 1.2), 255, cv2.THRESH_BINARY)
    bordes = cv2.Canny(gris, 40, 120)
    cuadro = np.ones((3, 3), np.uint8)
    alto_vista, ancho_vista = gris.shape
    mejor_placa = None
    mejor_area = 0

    for mascara in (clara, bordes, brillante):
        # cierra espacios pequeños para poder encontrar el contorno completo
        cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, cuadro)
        contornos, _ = cv2.findContours(cerrada, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contorno in contornos:
            area = cv2.contourArea(contorno) / gris.size
            if not 0.13 <= area <= 0.85 or area <= mejor_area:
                continue

            borde = cv2.convexHull(contorno)
            esquinas = cv2.approxPolyDP(borde, 0.025 * cv2.arcLength(borde, True), True)
            if len(esquinas) != 4:
                continue

            puntos, ancho, alto = ordenar_esquinas(esquinas)
            if alto < 10 or not 1.3 <= ancho / alto <= 5.5:
                continue
            if (puntos[:, 0].min() <= 0 or puntos[:, 0].max() >= ancho_vista - 1
                    or puntos[:, 1].min() <= 0 or puntos[:, 1].max() >= alto_vista - 1):
                continue

            mejor_placa = (puntos, ancho, alto)
            mejor_area = area

    if mejor_placa is None:
        return None

    puntos, ancho, alto = mejor_placa
    return puntos / escala, round(ancho / escala), round(alto / escala)

def estimar_inclinacion(puntos):
    superior = puntos[1] - puntos[0]
    inferior = puntos[2] - puntos[3]
    angulo_superior = degrees(atan2(superior[1], superior[0]))
    angulo_inferior = degrees(atan2(inferior[1], inferior[0]))
    angulo = (angulo_superior + angulo_inferior) / 2
    # si los bordes tienen angulos muy distintos hace falta corregir la perspectiva
    if abs(angulo_superior - angulo_inferior) <= 10 and 3 <= abs(angulo) <= 45:
        return angulo
    return None

def estimar_inclinacion_por_lineas(recorte):
    if recorte.size == 0:
        return None

    escala = 600 / max(recorte.shape[:2])
    vista = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    gris = cv2.GaussianBlur(cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    alto, ancho = gris.shape
    bordes = cv2.Canny(gris, 40, 120)
    lineas = cv2.HoughLinesP(bordes, 1, pi / 180, max(15, round(ancho * 0.18)),
                            minLineLength=round(ancho * 0.30), maxLineGap=round(ancho * 0.05))
    if lineas is None:
        return None

    superiores = []
    inferiores = []
    centro_x = ancho / 2
    for coordenadas in lineas[:, 0]:
        x1, y1, x2, y2 = map(int, coordenadas)
        if x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x1 == x2 or not x1 <= centro_x <= x2:
            continue

        angulo = degrees(atan2(y2 - y1, x2 - x1))
        if abs(angulo) > 45:
            continue

        # mide la altura de la linea en el centro de la foto para comparar ambos bordes
        centro_y = y1 + (y2 - y1) * (centro_x - x1) / (x2 - x1)
        datos = (x1, x2, centro_y, angulo)
        if alto * 0.18 <= centro_y <= alto * 0.38:
            superiores.append(datos)
        elif alto * 0.60 <= centro_y <= alto * 0.84:
            inferiores.append(datos)

    mejor_angulo = None
    mejor_tramo = 0.0
    for inicio, fin, arriba, angulo in superiores:
        for otro_inicio, otro_fin, abajo, otro_angulo in inferiores:
            tramo_comun = min(fin, otro_fin) - max(inicio, otro_inicio)
            if (tramo_comun >= ancho * 0.28 and tramo_comun > mejor_tramo
                    and alto * 0.23 <= abajo - arriba <= alto * 0.52
                    and abs(angulo - otro_angulo) <= 6):
                # usa el borde superior y comprueba que el inferior siga un angulo parecido
                mejor_tramo = tramo_comun
                mejor_angulo = round(angulo)
    return mejor_angulo

def recortar_patente_por_lineas(recorte):
    angulo = estimar_inclinacion_por_lineas(recorte)
    if angulo is None:
        return None

    girada = girar_recorte(recorte, angulo)
    gris = cv2.cvtColor(girada, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape
    _, zona_clara = cv2.threshold(gris, 160, 255, cv2.THRESH_BINARY)
    cuadro = np.ones((max(1, round(alto * 0.025)), max(1, round(ancho * 0.025))), np.uint8)
    zona_clara = cv2.morphologyEx(zona_clara, cv2.MORPH_CLOSE, cuadro)
    contornos, _ = cv2.findContours(zona_clara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # busca la zona clara que cubre el centro del recorte girado
    mejor_area = 0.0
    mejor_caja = None
    for contorno in contornos:
        x, y, ancho_caja, alto_caja = cv2.boundingRect(contorno)
        if (x < ancho / 2 < x + ancho_caja and y < alto / 2 < y + alto_caja
                and ancho * 0.4 < ancho_caja < ancho * 0.9
                and alto * 0.12 < alto_caja < alto * 0.5
                and 1.3 < ancho_caja / alto_caja < 5.5):
            area = cv2.contourArea(contorno)
            if area > mejor_area:
                mejor_caja = (x, y, ancho_caja, alto_caja)
                mejor_area = area

    if mejor_caja is None:
        return None

    x, y, ancho_caja, alto_caja = mejor_caja
    # quita una franja pequeña arriba para dejar fuera el marco
    arriba = y + round(alto_caja * 0.05)
    return girada[arriba:y + alto_caja, x:x + ancho_caja]

def corregir_perspectiva(recorte, borde=None):
    if borde is None:
        borde = buscar_borde_patente(recorte)
    if borde is None:
        return None

    puntos, ancho, alto = borde
    destino = np.array([[0, 0], [ancho - 1, 0], [ancho - 1, alto - 1], [0, alto - 1]], dtype=np.float32)
    matriz = cv2.getPerspectiveTransform(puntos, destino)
    return cv2.warpPerspective(recorte, matriz, (ancho, alto))

def recortar_con_margen(imagen, caja):
    x1, y1, x2, y2 = caja
    alto, ancho = imagen.shape[:2]
    margen_x = max(4, round((x2 - x1) * 0.15))
    margen_y = max(4, round((y2 - y1) * 0.15))
    izquierda, derecha = max(0, x1 - margen_x), min(ancho, x2 + margen_x)
    arriba, abajo = max(0, y1 - margen_y), min(alto, y2 + margen_y)
    return imagen[arriba:abajo, izquierda:derecha]

def girar_imagen_ampliada(imagen, angulo):
    alto, ancho = imagen.shape[:2]
    matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1)
    coseno, seno = abs(matriz[0, 0]), abs(matriz[0, 1])
    ancho_girado = ceil(ancho * coseno + alto * seno)
    alto_girado = ceil(ancho * seno + alto * coseno)

    # agrega espacio alrededor para conservar toda la imagen al girarla
    matriz[0, 2] += (ancho_girado - ancho) / 2
    matriz[1, 2] += (alto_girado - alto) / 2
    girada = cv2.warpAffine(imagen, matriz, (ancho_girado, alto_girado))
    return girada, matriz

def girar_recorte(recorte, angulo):
    girada, _ = girar_imagen_ampliada(recorte, angulo)
    return girada

def preprocesar_imagen(imagen):
    if imagen is None or imagen.size == 0:
        return None

    alto, ancho = imagen.shape[:2]
    # agranda los recortes pequeños y limita el tamaño de los grandes
    escala = min(max(2.0, 180 / alto), 480 / alto, 1000 / ancho)

    imagen = cv2.resize(
        imagen,
        (max(1, int(ancho * escala)), max(1, int(alto * escala))),
        interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC
    )

    if len(imagen.shape) == 3:
        if imagen.shape[2] == 4:
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGRA2GRAY)
        else:
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    else:
        gris = imagen.copy()

    suavizado = cv2.bilateralFilter(gris, 5, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(suavizado)

def generar_variantes_ocr(imagen, realce_nitidez=False):
    mejorada = preprocesar_imagen(imagen)
    if mejorada is None:
        return []

    if realce_nitidez:
        # refuerza los trazos verticales y horizontales en fotos borrosas
        vertical = cv2.addWeighted(mejorada, 2.5, cv2.GaussianBlur(mejorada, (1, 9), 0), -1.5, 0)
        horizontal = cv2.addWeighted(mejorada, 2.5, cv2.GaussianBlur(mejorada, (9, 1), 0), -1.5, 0)
        _, binaria = cv2.threshold(vertical, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return [vertical, horizontal, binaria]

    _, otsu = cv2.threshold(
        mejorada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, otsu_invertida = cv2.threshold(
        mejorada, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    adaptativa = cv2.adaptiveThreshold(
        mejorada,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    # resta una copia borrosa para que destaquen los bordes de las letras
    borrosa = cv2.GaussianBlur(mejorada, (0, 0), 2.0)
    nitida = cv2.addWeighted(mejorada, 1.8, borrosa, -0.8, 0)

    return [mejorada, otsu, nitida, adaptativa, otsu_invertida]

def _obtener_lecturas_linea(salida_ocr, alto_img=None):
    detecciones = []

    for lectura in salida_ocr:
        if not isinstance(lectura, (list, tuple)) or len(lectura) < 3:
            continue

        caja, texto, confianza = lectura
        texto = str(texto).strip()
        limpio = re.sub(r"[^A-Z0-9]", "", texto.upper())

        if not limpio or limpio in PALABRAS_RUIDO:
            continue

        try:
            posiciones_x = [float(punto[0]) for punto in caja]
            posiciones_y = [float(punto[1]) for punto in caja]
            centro_x = sum(posiciones_x) / len(posiciones_x)
            centro_y = sum(posiciones_y) / len(posiciones_y)
            alto = max(posiciones_y) - min(posiciones_y)
        except (IndexError, TypeError, ValueError):
            continue

        # descarta el texto pequeño de abajo como chile o la marca del marco
        if alto_img is not None and alto_img > 0:
            posicion_vertical = centro_y / float(alto_img)
            alto_relativo = alto / float(alto_img)
            if posicion_vertical > 0.68 and alto_relativo < 0.35:
                continue

        detecciones.append({
            "x": centro_x,
            "y": centro_y,
            "alto": max(alto, 1.0),
            "texto": texto,
            "confianza": float(confianza)
        })

    if not detecciones:
        return []

    # junta los textos que estan a una altura parecida
    detecciones.sort(key=lambda fragmento: fragmento["y"])
    lineas = []

    for deteccion in detecciones:
        linea_encontrada = None

        for linea in lineas:
            centro_linea = sum(d["y"] for d in linea) / len(linea)
            alto_medio = sum(d["alto"] for d in linea) / len(linea)

            if abs(deteccion["y"] - centro_linea) <= alto_medio * 0.6:
                linea_encontrada = linea
                break

        if linea_encontrada is None:
            lineas.append([deteccion])
        else:
            linea_encontrada.append(deteccion)

    lecturas = []

    for linea in lineas:
        linea.sort(key=lambda d: d["x"])
        texto = " ".join(d["texto"] for d in linea)
        confianza = sum(d["confianza"] for d in linea) / len(linea)

        if texto:
            lecturas.append((texto, confianza))

    return lecturas

def leer_lineas_ocr(variante):
    salida = lector.readtext(
        variante,
        allowlist=CARACTERES_PATENTE,
        detail=1,
        paragraph=False
    )
    return _obtener_lecturas_linea(salida, variante.shape[0])

def leer_fila_ocr(variante, caracteres=CARACTERES_PATENTE):
    # lee una sola linea completa sin volver a buscar cajas de texto
    salida = lector.recognize(variante, allowlist=caracteres, detail=1)
    return [(texto, float(confianza)) for _, texto, confianza in salida]

def contar_alternativas_largas(lecturas, votos):
    # un caracter extra al principio o al final puede esconder otra patente posible
    candidatas = set()
    for texto, confianza in lecturas:
        limpio = limpiar_texto_ocr(texto)
        if confianza < CONFIANZA_MINIMA or len(limpio) != 7:
            continue
        if interpretar_lectura(limpio)[0]:
            continue
        for fragmento in (limpio[:-1], limpio[1:]):
            patente, _, directa = interpretar_lectura(fragmento)
            if directa:
                candidatas.add(patente)
    votos.update(candidatas)

def patente_en_texto(patente, texto):
    # busca cada caracter despues del anterior y permite caracteres extra entre ellos
    inicio = 0
    for caracter in patente:
        posicion = texto.find(caracter, inicio)
        if posicion == -1:
            return False
        inicio = posicion + 1
    return True

def recuperar_lectura_larga(imagen, textos_largos, patente_directa="", votos_largos=None):
    if patente_directa and not any(patente_en_texto(patente_directa, texto) for texto in textos_largos):
        return None

    alto, ancho = imagen.shape[:2]
    lecturas = {}
    # prueba dos recortes mas ajustados para quitar el texto cercano a los bordes
    margenes = ((0.12, 0.16, 0.06), (0.20, 0.23, 0.05))
    for margen_superior, margen_inferior, margen_lateral in margenes:
        arriba = int(alto * margen_superior)
        abajo = round(alto * (1 - margen_inferior))
        izquierda = int(ancho * margen_lateral)
        derecha = round(ancho * (1 - margen_lateral))
        recorte = imagen[arriba:abajo, izquierda:derecha]
        for variante in generar_variantes_ocr(recorte)[:3]:
            candidatas = {}
            lecturas_variante = leer_lineas_ocr(variante)
            if votos_largos is not None:
                contar_alternativas_largas(lecturas_variante, votos_largos)
            for texto, confianza in lecturas_variante:
                patente, tipo, directa = interpretar_lectura(texto)
                if confianza < CONFIANZA_MINIMA or not directa or patente != limpiar_texto_ocr(texto):
                    continue
                if any(patente_en_texto(patente, original) for original in textos_largos):
                    if patente_directa and patente != patente_directa:
                        return None
                    candidatas[patente] = max(candidatas.get(patente, (0, tipo)), (confianza, tipo))

            for patente, (confianza, tipo) in candidatas.items():
                if patente not in lecturas:
                    lecturas[patente] = {
                        "patente": patente, "tipo": tipo, "confianza": 0,
                        "votos": 0, "directa": True
                    }
                datos = lecturas[patente]
                datos["votos"] += 1
                datos["confianza"] = max(datos["confianza"], confianza)
                if len(lecturas) > 1:
                    return None

    if len(lecturas) == 1:
        datos = next(iter(lecturas.values()))
        if datos["votos"] >= 2:
            return datos
    return None

def leer_patente(imagen, solo_fila=False, realce_nitidez=False):
    lecturas = {}
    textos_largos = {}
    votos_largos: Counter[str] = Counter()
    texto_original = ""
    confianza_original = 0
    leer_variante = leer_fila_ocr if solo_fila else leer_lineas_ocr

    for variante in generar_variantes_ocr(imagen, realce_nitidez):
        mejor = None
        mejor_prioridad = None
        lecturas_variante = leer_variante(variante)
        contar_alternativas_largas(lecturas_variante, votos_largos)
        for texto, confianza in lecturas_variante:
            if confianza > confianza_original:
                texto_original, confianza_original = texto, confianza
            if confianza < 0.35:
                continue

            patente, tipo, directa = interpretar_lectura(texto)
            if not patente:
                limpio = limpiar_texto_ocr(texto)
                if len(limpio) > 6 and confianza > textos_largos.get(limpio, (0, ""))[0]:
                    textos_largos[limpio] = (confianza, texto)
                continue

            # cada variante aporta un voto y se prefiere la lectura sin cambios
            prioridad = (directa, confianza)
            if mejor_prioridad is None or prioridad > mejor_prioridad:
                mejor = (texto, confianza, patente, tipo, directa)
                mejor_prioridad = prioridad

        if mejor is None:
            continue

        texto, confianza, patente, tipo, directa = mejor
        if patente not in lecturas:
            lecturas[patente] = {
                "patente": patente, "tipo": tipo, "texto_ocr": texto,
                "confianza": confianza, "votos": 0, "directa": False
            }
        datos = lecturas[patente]
        datos["votos"] += 1
        datos["directa"] = datos["directa"] or directa
        if confianza > datos["confianza"]:
            datos["texto_ocr"], datos["confianza"] = texto, confianza

        if (len(lecturas) == 1 and datos["votos"] >= 2 and datos["directa"]
                and datos["confianza"] >= CONFIANZA_MINIMA):
            break

    datos = max(lecturas.values(), key=lambda item: (item["votos"], item["directa"], item["confianza"]), default=None)
    if datos is None:
        datos = {"patente": "", "tipo": "", "texto_ocr": texto_original, "confianza": confianza_original}
        motivo = "El OCR no entrego una patente completa y valida"
    elif len(lecturas) > 1:
        motivo = "Las variantes de OCR discrepan"
    elif not datos["directa"]:
        motivo = "La lectura necesita corregir un caracter"
    elif datos["votos"] < 2 or datos["confianza"] < CONFIANZA_MINIMA:
        motivo = "La lectura tiene poco respaldo o confianza"
    else:
        motivo = ""

    if motivo and textos_largos and not (solo_fila or realce_nitidez):
        directas = [patente for patente, datos_lectura in lecturas.items() if datos_lectura["directa"]]
        # si dos lecturas directas discrepan se conserva la duda
        recuperada = None
        if len(directas) <= 1:
            recuperada = recuperar_lectura_larga(imagen, textos_largos, directas[0] if directas else "", votos_largos)
        if recuperada:
            textos_compatibles = []
            for original, datos_texto in textos_largos.items():
                if patente_en_texto(recuperada["patente"], original):
                    textos_compatibles.append(datos_texto)
            _, texto = max(textos_compatibles)
            recuperada.update({
                "texto_ocr": texto, "estado": "LEIDA",
                "motivo": "Patente confirmada al releer el recorte con caracteres sobrantes"
            })
            return recuperada
        motivo += ". La relectura de caracteres sobrantes no confirmo la patente"

    if motivo:
        datos["estado"] = "LECTURA NO CONFIRMADA" if datos["patente"] else "ILEGIBLE"
        datos["alternativas_largas"] = [patente for patente, votos in votos_largos.items() if votos >= 2]
    else:
        datos["estado"] = "LEIDA"
    datos["motivo"] = motivo
    return datos

def buscar_separacion(trazos_por_columna, proporcion):
    ancho = len(trazos_por_columna)
    centro = ancho * proporcion
    columnas = range(round(centro - ancho * 0.09), round(centro + ancho * 0.09))
    return min(columnas, key=lambda columna: (trazos_por_columna[columna], abs(columna - centro)))

def leer_patente_por_grupos(imagen, tipo, separar_letras=False, con_lineas=False, agregar_borde=True):
    cantidad_letras = 0
    for cantidad, formato in FORMATOS.items():
        if formato == tipo:
            cantidad_letras = cantidad
            break
    if not cantidad_letras:
        return None
    if separar_letras and cantidad_letras != 4:
        return None

    alto, ancho = imagen.shape[:2]
    arriba, abajo = round(alto * 0.06), round(alto * 0.8)
    izquierda, derecha = round(ancho * 0.025), round(ancho * 0.975)
    fila = imagen[arriba:abajo, izquierda:derecha]
    variantes = generar_variantes_ocr(fila)[:3]
    if not variantes or variantes[0].shape[1] < 30:
        return None

    # busca una columna con pocos trazos cerca de la separacion entre letras y numeros
    gris = variantes[0]
    ancho = gris.shape[1]
    _, trazos = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    trazos_por_columna = np.count_nonzero(trazos, axis=0).astype(np.float32)
    trazos_por_columna = cv2.blur(trazos_por_columna.reshape(1, -1), (5, 1))[0]
    if con_lineas:
        # corta antes del remache que separa las letras de los numeros
        corte = round(ancho * 0.65)
    else:
        corte = buscar_separacion(trazos_por_columna, cantidad_letras / 6)
    # deja un margen para saltar el punto o remache entre ambos grupos
    espacio = round(ancho * 0.0375)
    grupos = [(0, corte, LETRAS_PATENTE, cantidad_letras)]
    if separar_letras:
        corte_letras = buscar_separacion(trazos_por_columna, 1 / 3)
        grupos = [(0, corte_letras, LETRAS_PATENTE, 2), (corte_letras + espacio, corte, LETRAS_PATENTE, 2)]
    grupos.append((corte + espacio, ancho, NUMEROS_PATENTE, 6 - cantidad_letras))

    votos: Counter[str] = Counter()
    confianza = 0.0
    texto_ocr = ""
    for variante in variantes:
        partes = []
        confianza_grupos = 1.0
        for inicio, fin, caracteres, largo in grupos:
            recorte = variante[:, inicio:fin]
            if separar_letras and agregar_borde and (not con_lineas or inicio == 0):
                # deja un borde blanco para que el ocr separe mejor los trazos
                margen = round(recorte.shape[0] * 0.1)
                recorte = cv2.copyMakeBorder(recorte, margen, margen, margen, margen,
                                             cv2.BORDER_CONSTANT, value=255)
            lecturas = leer_fila_ocr(recorte, caracteres)
            if not lecturas:
                break
            texto, confianza_grupo = lecturas[0]
            if (len(texto) != largo or confianza_grupo < CONFIANZA_MINIMA
                    or any(caracter not in caracteres for caracter in texto)):
                break
            partes.append(texto)
            confianza_grupos = min(confianza_grupos, confianza_grupo)

        if len(partes) == len(grupos):
            votos["".join(partes)] += 1
            texto_ocr = " ".join(partes)
            confianza = max(confianza, confianza_grupos)

    if len(votos) != 1:
        return None
    patente, repeticiones = next(iter(votos.items()))
    if repeticiones < 2:
        return None
    motivo = "Patente confirmada al leer letras y numeros por separado"
    if separar_letras:
        motivo = "Patente confirmada al leer los dos pares de letras y los numeros"
    return {
        "patente": patente, "tipo": tipo, "texto_ocr": texto_ocr,
        "confianza": confianza, "votos": repeticiones, "directa": True, "estado": "LEIDA",
        "motivo": motivo
    }

def leer_patente_rectificada(imagen):
    lectura = leer_patente(imagen)
    if lectura["estado"] == "LEIDA":
        return lectura

    # corta la parte de abajo donde suele decir chile
    alto = imagen.shape[0]
    fila = leer_patente(imagen[:round(alto * 0.8), :], solo_fila=True)
    contradice = (lectura["patente"] and lectura["patente"] != fila["patente"]
                  and lectura["confianza"] >= CONFIANZA_MINIMA)
    if fila["estado"] == "LEIDA" and not contradice:
        fila["motivo"] = "Patente confirmada al releer solo la fila principal"
        return fila

    # la lectura por grupos debe coincidir con una lectura completa
    candidatas = {}
    votos_completos = 0
    for datos in (lectura, fila):
        if datos.get("directa") and datos["confianza"] >= CONFIANZA_MINIMA:
            candidatas[datos["patente"]] = datos["tipo"]
            votos_completos += datos.get("votos", 0)
    if len(candidatas) == 1:
        patente, tipo = next(iter(candidatas.items()))
        grupos = leer_patente_por_grupos(imagen, tipo)
        if grupos is not None and grupos["patente"] == patente:
            return grupos
        if tipo == "MODERNA":
            pares = leer_patente_por_grupos(imagen, tipo, separar_letras=True)
            if pares is not None:
                # permite aclarar una letra si la lectura completa solo tuvo un voto
                misma_patente = pares["patente"] == patente
                aclara_letra = (votos_completos == 1 and pares["patente"][4:] == patente[4:]
                                and contar_diferencias(pares["patente"], patente) == 1)
                if misma_patente or aclara_letra:
                    return pares
    return lectura

def aclarar_giros_por_pares(rectificada, lectura_original, patentes):
    original = lectura_original["patente"]
    if (rectificada is None or lectura_original["tipo"] != "MODERNA" or not lectura_original.get("directa")
            or lectura_original["confianza"] < CONFIANZA_MINIMA or original not in patentes):
        return None

    # intenta aclarar una sola letra cuando los giros coinciden en los numeros
    primera, segunda = patentes
    if primera[4:] != segunda[4:] or contar_diferencias(primera, segunda) != 1:
        return None

    pares = leer_patente_por_grupos(rectificada, "MODERNA", separar_letras=True, agregar_borde=False)
    if pares is None or pares["patente"] != original:
        return None

    pares["numeros_confirmados_en_giros"] = True
    pares["motivo"] = "Giros discrepantes. La lectura por pares coincide con el recorte original"
    return pares

def releer_recorte(recorte, recorte_ampliado, lectura_original):
    confirmadas = []
    variantes = []
    borde = buscar_borde_patente(recorte_ampliado)
    if borde is not None:
        estimada = estimar_inclinacion(borde[0])
        # evita repetir un giro parecido al de 15 grados
        if estimada is not None and abs(abs(estimada) - 15) > 2:
            grados = f"{estimada:+.1f}".replace(".", ",")
            motivo = f"Recorte enderezado {grados} grados segun sus bordes"
            variantes.append((girar_recorte(recorte, estimada), motivo, False))
    for angulo in (-15, 15):
        variantes.append((girar_recorte(recorte, angulo), f"Recorte girado {angulo:+d} grados", False))
    rectificada = None
    if borde is not None:
        rectificada = corregir_perspectiva(recorte_ampliado, borde)
        if rectificada is not None:
            variantes.append((rectificada, "Recorte corregido por perspectiva", True))

    for variante, metodo, corregida in variantes:
        lectura = leer_patente_rectificada(variante) if corregida else leer_patente(variante)
        if lectura["estado"] == "LEIDA":
            if confirmadas and confirmadas[0][0]["patente"] != lectura["patente"]:
                if not corregida:
                    patentes = (confirmadas[0][0]["patente"], lectura["patente"])
                    return aclarar_giros_por_pares(rectificada, lectura_original, patentes)
                return None
            confirmadas.append((lectura, metodo))

    if confirmadas:
        lectura, metodo = max(confirmadas, key=lambda intento: intento[0]["confianza"])
        lectura["motivo"] = ". ".join(filter(None, (metodo, lectura["motivo"])))
        return lectura
    patente_original = lectura_original["patente"]
    if borde is None and patente_original and lectura_original["tipo"] == "MODERNA":
        alineada = recortar_patente_por_lineas(recorte_ampliado)
        if alineada is not None:
            pares = leer_patente_por_grupos(alineada, "MODERNA", separar_letras=True, con_lineas=True)
            if (pares is not None and pares["patente"][4:] == patente_original[4:]
                    and contar_diferencias(pares["patente"], patente_original) <= 1):
                # una lectura completa que discrepa deja la patente sin confirmar
                completa = leer_patente(alineada, solo_fila=True)
                if completa["estado"] != "LEIDA" or completa["patente"] == pares["patente"]:
                    pares["motivo"] = "Recorte enderezado por dos bordes. " + pares["motivo"]
                    return pares
    if lectura_original["estado"] == "ILEGIBLE":
        lectura = leer_patente(recorte, realce_nitidez=True)
        if lectura["estado"] == "LEIDA":
            lectura["motivo"] = "Patente confirmada tras realzar la nitidez del recorte"
            return lectura
    return None

def elegir_lectura(recortes, imagen=None, rectificados=False):
    mejor = None
    mejor_prioridad = None
    mejor_recorte = None
    for recorte, caja, confianza_yolo in recortes:
        if recorte.size == 0:
            continue
        lectura = leer_patente_rectificada(recorte) if rectificados else leer_patente(recorte)
        tiene_patente = bool(lectura["patente"])
        # primero importa si la lectura se confirmo y luego cuantos votos tiene
        prioridad = (
            lectura["estado"] == "LEIDA",
            tiene_patente,
            lectura.get("votos", 0),
            lectura.get("directa", False),
            lectura["confianza"] if tiene_patente else 0,
            confianza_yolo,
        )
        if mejor_prioridad is None or prioridad > mejor_prioridad:
            mejor = (lectura, caja, confianza_yolo)
            mejor_prioridad = prioridad
            mejor_recorte = recorte

    if imagen is None or mejor is None or mejor_recorte is None:
        return mejor

    lectura, caja, confianza_yolo = mejor
    if lectura["estado"] == "LEIDA":
        return mejor

    recorte_ampliado = recortar_con_margen(imagen, caja)
    recuperada = releer_recorte(mejor_recorte, recorte_ampliado, lectura)
    if recuperada is None:
        return mejor

    # conserva la duda si el recorte original respalda otra patente parecida
    patente_recuperada = recuperada["patente"]
    for alternativa in lectura.get("alternativas_largas", []):
        if recuperada.get("numeros_confirmados_en_giros") and alternativa[4:] != patente_recuperada[4:]:
            # el recorte original, los giros y los pares ya coinciden en los numeros
            continue
        if contar_diferencias(alternativa, patente_recuperada) == 1:
            recuperada["estado"] = "LECTURA NO CONFIRMADA"
            recuperada["motivo"] += (
                f". La relectura discrepa de {formatear_patente(alternativa)}, "
                "otra candidata repetida en el recorte original"
            )
            break
    return recuperada, caja, confianza_yolo

def probar_con_foto():
    ruta_modelo = CARPETA / "modelos" / "best.pt"
    if not ruta_modelo.is_file():
        print(f"Error: No se encontro el modelo en {ruta_modelo}")
        return

    ventana = tk.Tk()
    ventana.withdraw()
    try:
        archivo = filedialog.askopenfilename(
            parent=ventana,
            title="Selecciona una foto de un auto para probar el lector",
            filetypes=[
                ("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp *.heic"),
                ("Todos los archivos", "*.*")
            ]
        )
    finally:
        ventana.destroy()

    if not archivo:
        print("Seleccion cancelada.")
        return

    print(f"\nArchivo seleccionado: {archivo}")
    imagen = cargar_foto(archivo)
    if imagen is None:
        print("Error: No se pudo cargar la imagen seleccionada.")
        return

    print("Cargando modelo YOLO (best.pt)...")
    modelo = YOLO(str(ruta_modelo))

    print("Detectando patente en la imagen...")
    predicciones = modelo.predict(source=imagen, conf=0.25, verbose=False)
    resultado = next(iter(predicciones), None)

    cajas_xyxy = []
    confianzas_yolo = []

    cajas = getattr(resultado, "boxes", None)
    if cajas is not None and len(cajas) > 0:
        cajas_xyxy = cajas.xyxy.tolist()
        confianzas_yolo = cajas.conf.tolist()

    imagen_anotada = imagen.copy()
    alto_img, ancho_img = imagen.shape[:2]

    if len(cajas_xyxy) == 0:
        print("\nYOLO no detecto patentes con umbral conf=0.25.")
        print("Intentando leer la imagen completa por si era un recorte directo...")
        lectura = leer_patente(imagen)
        texto = lectura["patente"]
        conf = lectura["confianza"]
        if texto:
            texto_formato = formatear_patente(texto)
            porcentaje_ocr = f"{conf * 100:.1f}".replace(".", ",")
            print(f"-> Patente leida: {texto_formato} (Confianza OCR: {porcentaje_ocr} %)")
        else:
            print("-> No se pudo extraer texto alfanumerico.")
    else:
        recortes = []
        for coords, confianza in zip(cajas_xyxy, confianzas_yolo):
            x1, y1, x2, y2 = map(int, coords)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(ancho_img, x2), min(alto_img, y2)
            recortes.append((imagen[y1:y2, x1:x2], (x1, y1, x2, y2), confianza))

        seleccion = elegir_lectura(recortes, imagen)
        if seleccion is None:
            print("No quedaron recortes de patente.")
            return
        lectura, (x1, y1, x2, y2), conf_yolo = seleccion
        texto = lectura["patente"]
        conf_ocr = lectura["confianza"]

        print("\n--- Patente seleccionada ---")
        print(f"Coordenadas: ({x1}, {y1}) a ({x2}, {y2})")
        porcentaje_yolo = f"{conf_yolo * 100:.1f}".replace(".", ",")
        print(f"Confianza YOLO: {porcentaje_yolo} %")
        if texto:
            texto_formato = formatear_patente(texto)
            print(f"Texto reconocido (OCR): {texto_formato}")
            porcentaje_ocr = f"{conf_ocr * 100:.1f}".replace(".", ",")
            print(f"Confianza promedio OCR: {porcentaje_ocr} %")
            etiqueta = f"{texto_formato} ({conf_ocr * 100:.0f}%)"
        else:
            print("Texto reconocido (OCR): No se reconocio texto legible.")
            etiqueta = f"Patente ({conf_yolo * 100:.0f}%)"

        cv2.rectangle(imagen_anotada, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            imagen_anotada,
            etiqueta,
            (x1, max(y1 - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    carpeta_runs = CARPETA / "runs" / "pruebas"
    carpeta_runs.mkdir(parents=True, exist_ok=True)
    nombre = Path(archivo).name
    if Path(archivo).suffix.lower() == ".heic":
        nombre += ".png"
    ruta_guardado = carpeta_runs / f"resultado_{nombre}"
    cv2.imwrite(str(ruta_guardado), imagen_anotada)
    print(f"\nResultado guardado en: {ruta_guardado}")

    try:
        titulo_ventana = "Prueba de Lector - Presiona cualquier tecla para cerrar"
        cv2.namedWindow(titulo_ventana, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(titulo_ventana, 1024, 680)
        cv2.imshow(titulo_ventana, imagen_anotada)
        print("Mostrando ventana de resultado. Haz clic en la ventana y presiona cualquier tecla para cerrarla...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Aviso al mostrar ventana interactiva: {e}")

if __name__ == "__main__":
    print("Iniciando prueba interactiva con modelos/best.pt...")
    probar_con_foto()
