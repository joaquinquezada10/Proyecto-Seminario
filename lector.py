# Lee los caracteres de la patente mediante EasyOCR

from collections import Counter
from math import atan2, ceil, degrees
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

# Directorio local para almacenar y cargar los modelos de EasyOCR sin problemas de permisos
CARPETA = Path(__file__).resolve().parent
RUTA_MODELOS_OCR = CARPETA / "modelos" / "easyocr"
RUTA_MODELOS_OCR.mkdir(parents=True, exist_ok=True)

# Usar hasta dos hilos de CPU para el OCR.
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
PALABRAS_RUIDO = set(SUFIJOS_RUIDO) | {"CHI", "ILE"}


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
    limpio = "".join(bloque for bloque in bloques if bloque not in PALABRAS_RUIDO)
    for palabra in SUFIJOS_RUIDO:
        if len(limpio) >= 6 + len(palabra) and limpio.endswith(palabra):
            limpio = limpio[:-len(palabra)]
            break
    return limpio


def interpretar_lectura(texto):
    # Un remache puede aparecer entre los bloques de la patente.
    limpio = limpiar_texto_ocr(texto)

    candidatas = []
    for letras, tipo in FORMATOS.items():
        candidata = limpio
        if len(candidata) == 7 and candidata[letras] in "0OQD":
            candidata = candidata[:letras] + candidata[letras + 1:]
        if len(candidata) != 6:
            continue
        prefijo, sufijo = candidata[:letras], candidata[letras:]
        if prefijo.isalpha() and sufijo.isdigit():
            return candidata, tipo, True

        corregida = prefijo.translate(NUMERO_A_LETRA) + sufijo.translate(LETRA_A_NUMERO)
        cambios = sum(a != b for a, b in zip(candidata, corregida))
        if cambios == 1 and corregida[:letras].isalpha() and corregida[letras:].isdigit():
            candidatas.append((corregida, tipo, False))

    if len(candidatas) == 1:
        return candidatas[0]
    return "", "", False


def ordenar_esquinas(esquinas):
    # El contorno ya viene en orden circular. Ubicar primero el lado largo superior.
    puntos = esquinas.reshape(4, 2).astype(np.float32)
    lados = [np.linalg.norm(puntos[i] - puntos[(i + 1) % 4]) for i in range(4)]
    if lados[1] + lados[3] > lados[0] + lados[2]:
        puntos = np.roll(puntos, -1, axis=0)
        lados = lados[1:] + lados[:1]
    if puntos[:2, 1].mean() > puntos[2:, 1].mean():
        puntos = np.roll(puntos, -2, axis=0)
    if puntos[0, 0] > puntos[1, 0]:
        puntos = puntos[[1, 0, 3, 2]]
    return puntos, max(lados[0], lados[2]), max(lados[1], lados[3])


def buscar_borde_patente(recorte):
    # Buscar el borde en una copia pequena y devolverlo en coordenadas originales.
    if recorte.size == 0:
        return None

    escala = min(1, 600 / max(recorte.shape[:2]))
    vista = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    gris = cv2.GaussianBlur(cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    umbral, clara = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, brillante = cv2.threshold(gris, min(250, umbral * 1.2), 255, cv2.THRESH_BINARY)
    bordes = cv2.Canny(gris, 40, 120)
    kernel = np.ones((3, 3), np.uint8)
    alto_vista, ancho_vista = gris.shape
    mejor_placa = None
    mejor_area = 0

    for mascara in (clara, bordes, brillante):
        cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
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
    # Una diferencia grande entre los bordes requiere corregir perspectiva.
    if abs(angulo_superior - angulo_inferior) <= 10 and 3 <= abs(angulo) <= 45:
        return angulo
    return None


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

    # Ampliar el lienzo para conservar la imagen completa al girarla.
    matriz[0, 2] += (ancho_girado - ancho) / 2
    matriz[1, 2] += (alto_girado - alto) / 2
    girada = cv2.warpAffine(imagen, matriz, (ancho_girado, alto_girado))
    return girada, matriz


def girar_recorte(recorte, angulo):
    girada, _ = girar_imagen_ampliada(recorte, angulo)
    return girada


def preprocesar_imagen(imagen):
    """
    Amplia el recorte y mejora el contraste para facilitar la lectura.
    """
    if imagen is None or imagen.size == 0:
        return None

    alto, ancho = imagen.shape[:2]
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
    """
    Genera versiones con diferentes niveles de contraste y umbralizacion.
    """
    mejorada = preprocesar_imagen(imagen)
    if mejorada is None:
        return []

    if realce_nitidez:
        # Resaltar trazos en ambos ejes para fotos con desenfoque de movimiento.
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

    # Variante 5: imagen CLAHE con realce de nitidez (unsharp mask)
    # Ayuda a distinguir caracteres con trazos finos como W vs H
    suavizado_gs = cv2.GaussianBlur(mejorada, (0, 0), 2.0)
    nitida = cv2.addWeighted(mejorada, 1.8, suavizado_gs, -0.8, 0)

    return [mejorada, otsu, nitida, adaptativa, otsu_invertida]


def _obtener_lecturas_linea(salida_ocr, alto_img=None):
    """
    Une fragmentos que pertenecen a una misma linea, sin mezclar
    detecciones que EasyOCR ubico en alturas diferentes.
    Descarta palabras de ruido (CHILE, marcas de portapatente) y
    detecciones situadas en el tercio inferior del recorte.
    """
    detecciones = []

    for item in salida_ocr:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue

        bbox, texto_item, confianza = item
        texto_item = str(texto_item).strip()
        limpio = re.sub(r"[^A-Z0-9]", "", texto_item.upper())

        if not limpio or limpio in PALABRAS_RUIDO:
            continue

        try:
            centro_x = sum(float(p[0]) for p in bbox) / len(bbox)
            centro_y = sum(float(p[1]) for p in bbox) / len(bbox)
            alto = max(float(p[1]) for p in bbox) - min(float(p[1]) for p in bbox)
        except (IndexError, TypeError, ValueError):
            continue

        # Si tenemos la altura del recorte, descartar textos que esten en la parte inferior
        # y de baja altura (texto 'CHILE' o marcas del portapatente)
        if alto_img is not None and alto_img > 0:
            rel_y = centro_y / float(alto_img)
            rel_h = alto / float(alto_img)
            if rel_y > 0.68 and rel_h < 0.35:
                continue

        detecciones.append({
            "x": centro_x,
            "y": centro_y,
            "alto": max(alto, 1.0),
            "texto": texto_item,
            "confianza": float(confianza)
        })

    if not detecciones:
        return []

    detecciones.sort(key=lambda d: d["y"])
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
    # La imagen ya contiene una sola linea. Leerla completa sin buscar cajas de texto.
    salida = lector.recognize(variante, allowlist=caracteres, detail=1)
    return [(texto, float(confianza)) for _, texto, confianza in salida]


def contar_alternativas_largas(lecturas, votos):
    # Un texto con un caracter extra puede revelar una discrepancia.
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


def recuperar_lectura_larga(imagen, textos_largos, patente_directa="", votos_largos=None):
    if patente_directa:
        patron = ".*".join(patente_directa)
        if not any(re.search(patron, original) for original in textos_largos):
            return None

    alto, ancho = imagen.shape[:2]
    lecturas = {}
    # Centrar el OCR en los caracteres y reducir el ruido de los bordes.
    for margen_superior, margen_inferior, margen_lateral in ((0.12, 0.16, 0.06), (0.20, 0.23, 0.05)):
        recorte = imagen[
            int(alto * margen_superior):round(alto * (1 - margen_inferior)),
            int(ancho * margen_lateral):round(ancho * (1 - margen_lateral))
        ]
        for variante in generar_variantes_ocr(recorte)[:3]:
            candidatas = {}
            lecturas_variante = leer_lineas_ocr(variante)
            if votos_largos is not None:
                contar_alternativas_largas(lecturas_variante, votos_largos)
            for texto, confianza in lecturas_variante:
                patente, tipo, directa = interpretar_lectura(texto)
                if confianza < CONFIANZA_MINIMA or not directa or patente != limpiar_texto_ocr(texto):
                    continue
                # Solo aceptar caracteres que ya estaban en una lectura larga, en el mismo orden.
                patron = ".*".join(patente)
                if any(re.search(patron, original) for original in textos_largos):
                    if patente_directa and patente != patente_directa:
                        return None
                    candidatas[patente] = max(candidatas.get(patente, (0, tipo)), (confianza, tipo))

            for patente, (confianza, tipo) in candidatas.items():
                datos = lecturas.setdefault(patente, {
                    "patente": patente, "tipo": tipo, "confianza": 0,
                    "votos": 0, "directa": True
                })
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
    # Cada variante aporta como maximo un voto. Las dos primeras suelen bastar.
    lecturas = {}
    textos_largos = {}
    votos_largos: Counter[str] = Counter()
    texto_original = ""
    confianza_original = 0
    leer_variante = leer_fila_ocr if solo_fila else leer_lineas_ocr

    for variante in generar_variantes_ocr(imagen, realce_nitidez):
        mejor = None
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
            if patente and (mejor is None or (directa, confianza) > (mejor[4], mejor[1])):
                mejor = (texto, confianza, patente, tipo, directa)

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

        if len(lecturas) == 1 and datos["votos"] >= 2 and datos["directa"] and datos["confianza"] >= CONFIANZA_MINIMA:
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
        # La relectura no puede confirmar una patente si ya hay dos lecturas directas distintas.
        recuperada = None
        if len(directas) <= 1:
            recuperada = recuperar_lectura_larga(imagen, textos_largos, directas[0] if directas else "", votos_largos)
        if recuperada:
            patron = ".*".join(recuperada["patente"])
            _, texto = max(datos_texto for original, datos_texto in textos_largos.items() if re.search(patron, original))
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


def leer_patente_por_grupos(imagen, tipo):
    cantidad_letras = next((cantidad for cantidad, formato in FORMATOS.items() if formato == tipo), 0)
    if not cantidad_letras:
        return None

    alto, ancho = imagen.shape[:2]
    fila = imagen[round(alto * 0.06):round(alto * 0.8), round(ancho * 0.025):round(ancho * 0.975)]
    variantes = generar_variantes_ocr(fila)[:3]
    if not variantes or variantes[0].shape[1] < 30:
        return None

    # Buscar una columna con pocos trazos cerca del limite esperado entre letras y numeros.
    gris = variantes[0]
    ancho = gris.shape[1]
    _, trazos = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    perfil = np.count_nonzero(trazos, axis=0).astype(np.float32)
    perfil = cv2.blur(perfil.reshape(1, -1), (5, 1))[0]
    centro = ancho * cantidad_letras / 6
    columnas = range(round(centro - ancho * 0.09), round(centro + ancho * 0.09))
    corte = min(columnas, key=lambda columna: (perfil[columna], abs(columna - centro)))
    # Saltar el remache o el punto que suele separar los dos grupos.
    inicio_numeros = corte + round(ancho * 0.0375)

    votos: Counter[str] = Counter()
    confianza = 0.0
    for variante in variantes:
        letras = leer_fila_ocr(variante[:, :corte], LETRAS_PATENTE)
        numeros = leer_fila_ocr(variante[:, inicio_numeros:], NUMEROS_PATENTE)
        if not letras or not numeros:
            continue
        prefijo, confianza_letras = letras[0]
        sufijo, confianza_numeros = numeros[0]
        confianza_grupos = min(confianza_letras, confianza_numeros)
        if (len(prefijo) == cantidad_letras and prefijo.isalpha()
                and len(sufijo) == 6 - cantidad_letras and sufijo.isdigit()
                and confianza_grupos >= CONFIANZA_MINIMA):
            votos[prefijo + sufijo] += 1
            confianza = max(confianza, confianza_grupos)

    if len(votos) != 1:
        return None
    patente, repeticiones = next(iter(votos.items()))
    if repeticiones < 2:
        return None
    return {
        "patente": patente, "tipo": tipo, "texto_ocr": f"{patente[:cantidad_letras]} {patente[cantidad_letras:]}",
        "confianza": confianza, "votos": repeticiones, "directa": True, "estado": "LEIDA",
        "motivo": "Patente confirmada al leer letras y numeros por separado"
    }


def leer_patente_rectificada(imagen):
    lectura = leer_patente(imagen)
    if lectura["estado"] == "LEIDA":
        return lectura

    # Conservar todo el ancho y quitar la banda inferior donde suele decir CHILE.
    alto = imagen.shape[0]
    fila = leer_patente(imagen[:round(alto * 0.8), :], solo_fila=True)
    contradice = (lectura["patente"] and lectura["patente"] != fila["patente"]
                  and lectura["confianza"] >= CONFIANZA_MINIMA)
    if fila["estado"] == "LEIDA" and not contradice:
        fila["motivo"] = "Patente confirmada al releer solo la fila principal"
        return fila

    # Los grupos deben respaldar una lectura completa con confianza suficiente.
    candidatas = {datos["patente"]: datos["tipo"] for datos in (lectura, fila)
                  if datos.get("directa") and datos["confianza"] >= CONFIANZA_MINIMA}
    if len(candidatas) == 1:
        patente, tipo = next(iter(candidatas.items()))
        grupos = leer_patente_por_grupos(imagen, tipo)
        if grupos is not None and grupos["patente"] == patente:
            return grupos
    return lectura


def releer_recorte(recorte, recorte_ampliado, intentar_nitidez=False):
    confirmadas = []
    variantes = []
    borde = buscar_borde_patente(recorte_ampliado)
    if borde is not None:
        estimada = estimar_inclinacion(borde[0])
        if estimada is not None and abs(abs(estimada) - 15) > 2:
            grados = f"{estimada:+.1f}".replace(".", ",")
            variantes.append((girar_recorte(recorte, estimada), f"Recorte enderezado {grados} grados segun sus bordes", False))
    for angulo in (-15, 15):
        variantes.append((girar_recorte(recorte, angulo), f"Recorte girado {angulo:+d} grados", False))
    if borde is not None:
        rectificada = corregir_perspectiva(recorte_ampliado, borde)
        variantes.append((rectificada, "Recorte corregido por perspectiva", True))

    for variante, metodo, corregida in variantes:
        lectura = leer_patente_rectificada(variante) if corregida else leer_patente(variante)
        if lectura["estado"] == "LEIDA":
            if confirmadas and confirmadas[0][0]["patente"] != lectura["patente"]:
                return None
            confirmadas.append((lectura, metodo))

    if confirmadas:
        lectura, metodo = max(confirmadas, key=lambda intento: intento[0]["confianza"])
        lectura["motivo"] = ". ".join(filter(None, (metodo, lectura["motivo"])))
        return lectura
    if intentar_nitidez:
        lectura = leer_patente(recorte, realce_nitidez=True)
        if lectura["estado"] == "LEIDA":
            lectura["motivo"] = "Patente confirmada tras realzar la nitidez del recorte"
            return lectura
    return None


def elegir_lectura(recortes, imagen=None, rectificados=False):
    """Devuelve la mejor lectura entre los recortes de una foto."""
    mejor = None
    mejor_prioridad = None
    mejor_recorte = None
    for recorte, caja, confianza_yolo in recortes:
        if recorte.size == 0:
            continue
        lectura = leer_patente_rectificada(recorte) if rectificados else leer_patente(recorte)
        tiene_patente = bool(lectura["patente"])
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

    if imagen is not None and mejor is not None and mejor_recorte is not None:
        lectura, caja, confianza_yolo = mejor
        if lectura["estado"] != "LEIDA":
            recuperada = releer_recorte(
                mejor_recorte, recortar_con_margen(imagen, caja),
                intentar_nitidez=lectura["estado"] == "ILEGIBLE"
            )
            if recuperada is not None:
                alternativa = next((patente for patente in lectura.get("alternativas_largas", [])
                                    if sum(a != b for a, b in zip(patente, recuperada["patente"])) == 1), "")
                if alternativa:
                    recuperada["estado"] = "LECTURA NO CONFIRMADA"
                    recuperada["motivo"] += (
                        f". La relectura discrepa de {formatear_patente(alternativa)}, "
                        "otra candidata repetida en el recorte original"
                    )
                return recuperada, caja, confianza_yolo
    return mejor


def probar_con_foto():
    """
    Permite seleccionar una foto desde el PC, detecta la patente con best.pt,
    la recorta y la lee con EasyOCR.
    """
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

    boxes = getattr(resultado, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        cajas_xyxy = boxes.xyxy.tolist()
        confianzas_yolo = boxes.conf.tolist()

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
            print(f"-> Patente leida: {texto_formato} (Confianza OCR: {conf * 100:.1f}%)")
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
        print(f"Confianza YOLO: {conf_yolo * 100:.1f}%")
        if texto:
            texto_formato = formatear_patente(texto)
            print(f"Texto reconocido (OCR): {texto_formato}")
            print(f"Confianza promedio OCR: {conf_ocr * 100:.1f}%")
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

    # Guardar copia con las anotaciones en runs/pruebas
    carpeta_runs = CARPETA / "runs" / "pruebas"
    carpeta_runs.mkdir(parents=True, exist_ok=True)
    nombre = Path(archivo).name
    if Path(archivo).suffix.lower() == ".heic":
        nombre += ".png"
    ruta_guardado = carpeta_runs / f"resultado_{nombre}"
    cv2.imwrite(str(ruta_guardado), imagen_anotada)
    print(f"\nResultado guardado en: {ruta_guardado}")

    # Mostrar ventana interactiva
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
