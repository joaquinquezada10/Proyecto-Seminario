# Lee los caracteres de la patente mediante EasyOCR

from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageOps
import easyocr
from ultralytics import YOLO

# Directorio local para almacenar y cargar los modelos de EasyOCR sin problemas de permisos
CARPETA = Path(__file__).resolve().parent
RUTA_MODELOS_OCR = CARPETA / "modelos" / "easyocr"
RUTA_MODELOS_OCR.mkdir(parents=True, exist_ok=True)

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
PALABRAS_RUIDO = {"CHILE", "WILE", "CHLE", "CHI", "ILE", "CHIL", "HILE", "CHALE", "CHXLE", "CHLLE"}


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
    for palabra in ("CHILE", "CHLE", "WILE", "CHIL", "HILE", "CHALE", "CHXLE", "CHLLE"):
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


def generar_variantes_ocr(imagen):
    """
    Genera versiones con diferentes niveles de contraste y umbralizacion.
    """
    mejorada = preprocesar_imagen(imagen)
    if mejorada is None:
        return []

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
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        detail=1,
        paragraph=False
    )
    return _obtener_lecturas_linea(salida, variante.shape[0])


def recuperar_lectura_larga(imagen, textos_largos):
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
            for texto, confianza in leer_lineas_ocr(variante):
                patente, tipo, directa = interpretar_lectura(texto)
                if confianza < CONFIANZA_MINIMA or not directa or patente != limpiar_texto_ocr(texto):
                    continue
                # Solo aceptar caracteres que ya estaban en una lectura larga, en el mismo orden.
                patron = ".*".join(patente)
                if any(re.search(patron, original) for original in textos_largos):
                    candidatas[patente] = max(candidatas.get(patente, (0, tipo)), (confianza, tipo))

            for patente, (confianza, tipo) in candidatas.items():
                datos = lecturas.setdefault(patente, {
                    "patente": patente, "tipo": tipo, "confianza": 0,
                    "votos": 0, "directa": True
                })
                datos["votos"] += 1
                datos["confianza"] = max(datos["confianza"], confianza)

    if len(lecturas) == 1:
        datos = next(iter(lecturas.values()))
        if datos["votos"] >= 2:
            return datos
    return None


def leer_patente(imagen):
    # Cada variante aporta como maximo un voto. Las dos primeras suelen bastar.
    lecturas = {}
    textos_largos = {}
    texto_original = ""
    confianza_original = 0

    for variante in generar_variantes_ocr(imagen):
        mejor = None
        for texto, confianza in leer_lineas_ocr(variante):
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

    if motivo and textos_largos:
        recuperada = recuperar_lectura_larga(imagen, textos_largos)
        if recuperada and all(p == recuperada["patente"] or not d["directa"] for p, d in lecturas.items()):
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
    else:
        datos["estado"] = "LEIDA"
    datos["motivo"] = motivo
    return datos


def elegir_lectura(imagen, cajas):
    """Devuelve la mejor lectura entre las cajas de una foto. Requiere al menos una caja."""
    mejor = None
    mejor_prioridad = None
    for caja, confianza_yolo in cajas:
        x1, y1, x2, y2 = caja
        lectura = leer_patente(imagen[y1:y2, x1:x2])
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
    if mejor is None:
        raise ValueError("Se necesita al menos una caja para elegir una lectura")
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
    resultado = predicciones[0] if isinstance(predicciones, list) else next(iter(predicciones))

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
        cajas = []
        for coords, confianza in zip(cajas_xyxy, confianzas_yolo):
            x1, y1, x2, y2 = map(int, coords)
            caja = (max(0, x1), max(0, y1), min(ancho_img, x2), min(alto_img, y2))
            cajas.append((caja, confianza))

        lectura, (x1, y1, x2, y2), conf_yolo = elegir_lectura(imagen, cajas)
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
