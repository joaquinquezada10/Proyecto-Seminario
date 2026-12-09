# Detecta patentes en fotos, lee sus caracteres y verifica autorizacion

import csv
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import cv2
import numpy as np
from ultralytics import YOLO

from lector import (
    cargar_foto, corregir_perspectiva, elegir_lectura, formatear_patente,
    girar_imagen_ampliada, recortar_con_margen
)
from registro import cargar_registro, verificar_patente

CARPETA_PROYECTO = Path(__file__).resolve().parent
RUTA_MODELO = CARPETA_PROYECTO / "modelos" / "best.pt"
CARPETA_VEHICULOS = CARPETA_PROYECTO / "Registro de vehiculos"
CARPETA_SALIDAS = CARPETA_VEHICULOS / "Resultados"
RUTA_LOG_ACCESOS = CARPETA_SALIDAS / "registro_accesos.csv"

EXTENSIONES_FOTOS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}


# None revisa toda la imagen. Para una camara fija se puede indicar
# (izquierda, arriba, derecha, abajo) como fracciones entre 0 y 1.
ZONA_ACCESO: tuple[float, float, float, float] | None = None
COLUMNAS_LOG = [
    "Archivo", "Texto_OCR",
    "Patente_Detectada", "Patente_Registrada", "Conductor", "Tipo_Patente",
    "Estado"
]


def guardar_bitacora(filas):
    CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
    temporal = RUTA_LOG_ACCESOS.with_name(f"registro_accesos_{uuid4().hex}.tmp")

    # Reemplazar el CSV completo cuando la nueva bitacora ya esta escrita.
    try:
        with temporal.open("w", encoding="utf-8-sig", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_LOG)
            escritor.writeheader()
            escritor.writerows(filas)
        temporal.replace(RUTA_LOG_ACCESOS)
    finally:
        if temporal.exists():
            temporal.unlink()


def fila_bitacora(nombre, resultado):
    return {
        "Archivo": nombre,
        "Texto_OCR": resultado.get("texto_ocr", ""),
        "Patente_Detectada": resultado.get("patente_detectada", ""),
        "Patente_Registrada": resultado.get("patente_registrada", ""),
        "Conductor": resultado.get("conductor", ""),
        "Tipo_Patente": resultado.get("tipo_patente", ""),
        "Estado": resultado["estado"]
    }


def filtrar_y_unificar_cajas(
    cajas_xyxy: List[List[float]],
    confianzas: List[float],
    ancho_img: int,
    alto_img: int,
    cajas_inclinadas: List[Tuple[List[int], float]] | None = None
) -> List[Tuple[List[int], float]]:
    """
    Descarta falsos positivos por proporcion (aspect ratio) o baja confianza,
    y unifica cajas solapadas que pertenecen a una misma patente.
    """
    cajas_filtradas: List[Tuple[List[int], float]] = []

    for box, conf in zip(cajas_xyxy, confianzas):
        conf_val = float(conf)
        if conf_val < 0.35:
            continue

        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(ancho_img, int(box[2]))
        y2 = min(alto_img, int(box[3]))

        w = x2 - x1
        h = y2 - y1

        if w < 35 or h < 15:
            continue

        # Descartar recortes muy pequeños en terminos de area absoluta (falsos positivos lejanos)
        if w * h < 1200:
            continue

        # Descartar recortes que son demasiado pequenos respecto a la imagen completa.
        area_img = ancho_img * alto_img
        if area_img > 0 and (w * h) / area_img < 0.00025:
            continue

        proporcion = w / h
        if 1.3 <= proporcion <= 5.5:
            cajas_filtradas.append(([x1, y1, x2, y2], conf_val))
        elif proporcion < 1.3 and conf_val >= 0.8 and cajas_inclinadas is not None:
            # Solo intentar corregir cajas altas con suficiente respaldo de YOLO.
            cajas_inclinadas.append(([x1, y1, x2, y2], conf_val))

    if not cajas_filtradas:
        return []

    # Unificar cajas fuertemente solapadas (mismo vehiculo / patente detectada en fragmentos)
    cajas_unificadas: List[Tuple[List[int], float]] = []
    usadas = [False] * len(cajas_filtradas)

    for i in range(len(cajas_filtradas)):
        if usadas[i]:
            continue

        caja_a, conf_a = cajas_filtradas[i]
        xa1, ya1, xa2, ya2 = caja_a
        conf_max = conf_a
        usadas[i] = True

        for j in range(i + 1, len(cajas_filtradas)):
            if usadas[j]:
                continue

            caja_b, conf_b = cajas_filtradas[j]
            xb1, yb1, xb2, yb2 = caja_b

            inter_x1 = max(xa1, xb1)
            inter_y1 = max(ya1, yb1)
            inter_x2 = min(xa2, xb2)
            inter_y2 = min(ya2, yb2)

            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            area_inter = inter_w * inter_h

            area_a = (xa2 - xa1) * (ya2 - ya1)
            area_b = (xb2 - xb1) * (yb2 - yb1)
            area_union = area_a + area_b - area_inter

            iou = area_inter / float(max(area_union, 1))
            solape_min = area_inter / float(max(min(area_a, area_b), 1))

            if iou > 0.30 or solape_min > 0.45:
                xa1 = min(xa1, xb1)
                ya1 = min(ya1, yb1)
                xa2 = max(xa2, xb2)
                ya2 = max(ya2, yb2)
                conf_max = max(conf_max, conf_b)
                usadas[j] = True

        cajas_unificadas.append(([xa1, ya1, xa2, ya2], conf_max))

    return cajas_unificadas


def dibujar_recuadro_con_etiqueta(
    imagen: Any,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    texto_linea1: str,
    texto_linea2: str,
    color_bgr: Tuple[int, int, int]
) -> None:
    """
    Dibuja un rectangulo alrededor de la patente y una pancarta con texto de alta legibilidad.
    """
    alto, ancho = imagen.shape[:2]
    # Conservar el grosor y la altura del texto al reducir la imagen en pantalla.
    factor = max(0.45, ancho / 1200, alto / 700)
    cv2.rectangle(imagen, (x1, y1), (x2, y2), color_bgr, max(2, round(5 * factor)))

    fuente = cv2.FONT_HERSHEY_SIMPLEX
    textos = [(texto_linea1, 0.90, 2.0)]
    if texto_linea2:
        textos.append((texto_linea2, 0.72, 1.6))

    # Medir la etiqueta antes de dibujarla, especialmente en fotos verticales.
    ancho_maximo = ancho * 0.8
    while True:
        margen = max(2, round(7 * factor))
        lineas = []
        for texto, escala_base, grosor_base in textos:
            escala = escala_base * factor
            grosor = max(1, round(grosor_base * factor))
            (ancho_texto, alto_texto), base = cv2.getTextSize(texto, fuente, escala, grosor)
            lineas.append((texto, escala, grosor, ancho_texto, alto_texto, base))

        ancho_fondo = max(linea[3] for linea in lineas) + 2 * margen
        alto_fondo = sum(h + base + margen for _, _, _, _, h, base in lineas) + margen
        ajuste = min(ancho_maximo / ancho_fondo, (alto - 1) / alto_fondo)
        if ajuste >= 1:
            break
        factor *= ajuste * 0.98
        if factor < 0.1:
            return

    bx = max(0, min(x1, ancho - ancho_fondo - 1))
    by = y1 - alto_fondo if y1 >= alto_fondo else y2
    by = max(0, min(by, alto - alto_fondo - 1))
    cv2.rectangle(imagen, (bx, by), (bx + ancho_fondo, by + alto_fondo), color_bgr, -1)

    y = by + margen
    for texto, escala, grosor, _, alto_texto, base in lineas:
        cv2.putText(imagen, texto, (bx + margen, y + alto_texto), fuente,
                    escala, (255, 255, 255), grosor, cv2.LINE_AA)
        y += alto_texto + base + margen


def detectar_cajas(imagen, modelo, cajas_inclinadas=None):
    alto, ancho = imagen.shape[:2]
    resultado = modelo.predict(source=imagen, conf=0.25, verbose=False)[0]
    cajas = resultado.boxes
    if cajas is None or len(cajas) == 0:
        return []
    return filtrar_y_unificar_cajas(cajas.xyxy.tolist(), cajas.conf.tolist(), ancho, alto, cajas_inclinadas)


def detectar_con_giro(imagen, modelo):
    alto, ancho = imagen.shape[:2]
    inclinadas = []
    cajas = detectar_cajas(imagen, modelo, inclinadas)
    if cajas:
        return imagen, cajas, None, inclinadas

    # Si la foto esta muy inclinada, intentar de nuevo en los dos sentidos.
    for angulo in (-40, 40):
        giro = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1)
        girada = cv2.warpAffine(imagen, giro, (ancho, alto))
        cajas = detectar_cajas(girada, modelo)
        if cajas:
            return girada, cajas, cv2.invertAffineTransform(giro), inclinadas
    return imagen, [], None, inclinadas


def preparar_recortes(imagen, cajas):
    alto, ancho = imagen.shape[:2]
    recortes = []
    for (x1, y1, x2, y2), confianza in cajas:
        margen_x = int((x2 - x1) * 0.06)
        margen_y = int((y2 - y1) * 0.04)
        x1, y1 = max(0, x1 - margen_x), max(0, y1 - margen_y)
        x2, y2 = min(ancho, x2 + margen_x), min(alto, y2 + margen_y)
        recortes.append((imagen[y1:y2, x1:x2], (x1, y1, x2, y2), confianza))
    return recortes


def preparar_recortes_inclinados(imagen, cajas):
    recortes = []
    for caja, confianza in cajas:
        rectificada = corregir_perspectiva(recortar_con_margen(imagen, caja))
        if rectificada is not None:
            recortes.append((rectificada, caja, confianza))
    return recortes


def verificar_lectura(lectura, caja, confianza_yolo):
    patente = lectura["patente"]
    resultado = {
        "caja": caja,
        "texto_ocr": lectura["texto_ocr"],
        "patente_limpia": patente,
        "patente_detectada": formatear_patente(patente) if patente else "",
        "tipo_patente": lectura["tipo"],
        "confianza_ocr": lectura["confianza"] if lectura["texto_ocr"] else None,
        "confianza_yolo": confianza_yolo,
        "estado": lectura["estado"],
        "motivo": lectura["motivo"],
        "autorizado": False,
        "patente_registrada": "",
        "coincidencia": "",
        "conductor": ""
    }

    # La lista de autorizados se consulta solo despues de decidir la lectura.
    if resultado["estado"] == "LEIDA":
        autorizado, detalle = verificar_patente(patente)
        estado = "AUTORIZADO" if autorizado else "NO AUTORIZADO"
        motivo_registro = detalle.get("motivo", detalle["estado"])
        resultado.update({
            "autorizado": autorizado,
            "estado": estado,
            "patente_registrada": detalle["patente_registrada"],
            "coincidencia": detalle["coincidencia"],
            "conductor": detalle["conductor"] if autorizado else "",
            "motivo": ". ".join(filter(None, (lectura["motivo"], motivo_registro)))
        })

    return resultado


def reconocer_patentes(imagen, modelo):
    alto, ancho = imagen.shape[:2]
    anotada = imagen.copy()
    x0, y0 = 0, 0
    zona = imagen
    if ZONA_ACCESO is not None:
        izquierda, arriba, derecha, abajo = ZONA_ACCESO
        x0, y0 = int(izquierda * ancho), int(arriba * alto)
        zona = imagen[y0:int(abajo * alto), x0:int(derecha * ancho)]

    base, cajas, inversa, inclinadas = detectar_con_giro(zona, modelo)
    seleccion = elegir_lectura(preparar_recortes(base, cajas), base)
    if inclinadas and (seleccion is None or seleccion[0]["estado"] != "LEIDA"):
        corregida = elegir_lectura(preparar_recortes_inclinados(zona, inclinadas), rectificados=True)
        if corregida and (seleccion is None or corregida[0]["estado"] == "LEIDA"
                          or (corregida[0]["patente"] and not seleccion[0]["patente"])):
            seleccion = corregida
            inversa = None
            lectura = seleccion[0]
            lectura["motivo"] = ". ".join(filter(None, ("Recorte corregido por perspectiva", lectura["motivo"])))

    if seleccion is None:
        # Ultimo intento, con espacio extra para que el giro no corte la patente.
        for angulo in (-45, 45):
            girada, giro = girar_imagen_ampliada(zona, angulo)
            cajas = detectar_cajas(girada, modelo)
            seleccion = elegir_lectura(preparar_recortes(girada, cajas), girada)
            if seleccion is not None:
                inversa = cv2.invertAffineTransform(giro)
                lectura = seleccion[0]
                motivo = f"Deteccion con giro de {angulo:+d} grados en lienzo ampliado"
                lectura["motivo"] = ". ".join(filter(None, (motivo, lectura["motivo"])))
                break

    if seleccion is None:
        texto = "SIN PATENTE DETECTADA"
        fuente = cv2.FONT_HERSHEY_SIMPLEX
        escala = ancho / 650
        grosor = max(1, round(2 * escala))
        margen = max(3, round(12 * escala))
        (ancho_texto, alto_texto), linea_base = cv2.getTextSize(texto, fuente, escala, grosor)
        cv2.rectangle(anotada, (margen, margen),
                      (ancho_texto + 3 * margen, alto_texto + linea_base + 3 * margen),
                      (30, 30, 30), -1)
        cv2.putText(anotada, texto, (2 * margen, alto_texto + 2 * margen),
                    fuente, escala, (255, 255, 255), grosor, cv2.LINE_AA)
        return anotada, {"estado": "SIN DETECCION", "motivo": "No quedaron cajas de patente"}

    lectura, (x1, y1, x2, y2), confianza = seleccion
    if inversa is not None:
        esquinas = np.array([[(x1, y1), (x2, y1), (x1, y2), (x2, y2)]], dtype=float)
        puntos = cv2.transform(esquinas, inversa)[0]
        x1, y1 = puntos.min(axis=0).astype(int)
        x2, y2 = puntos.max(axis=0).astype(int)
    caja = (max(0, x1 + x0), max(0, y1 + y0), min(ancho, x2 + x0), min(alto, y2 + y0))
    resultado = verificar_lectura(lectura, caja, confianza)

    estado = resultado["estado"]
    colores = {
        "AUTORIZADO": (0, 180, 0), "NO AUTORIZADO": (0, 0, 220),
        "LECTURA NO CONFIRMADA": (0, 160, 230), "ILEGIBLE": (100, 100, 100)
    }
    patente = resultado["patente_detectada"]
    titulo = f"{estado}: {patente}" if patente else estado
    subtitulo = resultado["conductor"] or resultado["texto_ocr"]
    dibujar_recuadro_con_etiqueta(anotada, *caja, titulo, subtitulo, colores[estado])

    return anotada, resultado


def procesar_archivo_foto(ruta_archivo, modelo):
    imagen = cargar_foto(ruta_archivo)
    if imagen is None:
        return None, {"estado": "ERROR ARCHIVO", "motivo": "No se pudo abrir la foto"}

    anotada, resultado = reconocer_patentes(imagen, modelo)
    nombre = ruta_archivo.name
    if ruta_archivo.suffix.lower() == ".heic":
        nombre += ".png"
    salida = CARPETA_SALIDAS / f"resultado_{nombre}"
    try:
        guardada = cv2.imwrite(str(salida), anotada)
    except cv2.error:
        guardada = False
    if not guardada:
        aviso = "No se pudo guardar la foto anotada"
        print(f"  -> [ERROR SALIDA] {aviso}")
        resultado["motivo"] = ". ".join(filter(None, (resultado["motivo"], aviso)))
    return anotada, resultado


def mostrar_galeria(lista_galeria: List[Dict[str, Any]]) -> None:
    """
    Abre una galeria visual interactiva al final del procesamiento por lotes:
    - Tecla [A] o [Flecha Izquierda]: Imagen anterior
    - Tecla [D] o [Flecha Derecha]: Imagen siguiente
    - Tecla [Q] o [ESC]: Cerrar galeria
    """
    if not lista_galeria:
        print("\nNo hay imagenes procesadas para mostrar en la galeria.")
        return

    total = len(lista_galeria)
    idx = 0
    nombre_ventana = "Galeria de control de acceso"

    cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(nombre_ventana, 1200, 750)

    print("\n" + "=" * 60)
    print(" MOSTRANDO GALERIA INTERACTIVA ")
    print(" Controles:")
    print("   [A] o [<-]  : Imagen anterior")
    print("   [D] o [->]  : Imagen siguiente")
    print("   [Q] o [ESC] : Cerrar galeria")
    print("=" * 60)

    while True:
        item = lista_galeria[idx]
        imagen = item["imagen"]
        alto, ancho = imagen.shape[:2]
        escala = min(1200 / ancho, 700 / alto)
        interpolacion = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
        vista = cv2.resize(imagen, (max(1, round(ancho * escala)), max(1, round(alto * escala))),
                           interpolation=interpolacion)

        # Agregar el banner a la vista ya escalada, debajo de la foto.
        vista = cv2.copyMakeBorder(vista, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        texto = f"[{idx + 1}/{total}] {item['nombre_archivo']}"
        cv2.putText(vista, texto, (15, vista.shape[0] - 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(nombre_ventana, vista)

        tecla = cv2.waitKeyEx(50)

        # Si el usuario cerro la ventana con la 'X'
        try:
            if cv2.getWindowProperty(nombre_ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

        if tecla in (ord("q"), ord("Q"), 27):
            break
        # Flecha izquierda (Windows: 2424832, Linux: 81) o tecla 'A'
        elif tecla in (ord("a"), ord("A"), 2424832, 81):
            idx = (idx - 1) % total
        # Flecha derecha (Windows: 2555904, Linux: 83) o tecla 'D'
        elif tecla in (ord("d"), ord("D"), 2555904, 83):
            idx = (idx + 1) % total

    cv2.destroyAllWindows()
    print("Galeria cerrada correctamente.")


def main() -> None:
    print("=" * 60)
    print(" SISTEMA DE CONTROL DE ACCESO VEHICULAR - OBRA ")
    print("=" * 60)

    if not RUTA_MODELO.is_file():
        print(f"Error: No se encontro el modelo entrenado en {RUTA_MODELO}")
        return

    CARPETA_VEHICULOS.mkdir(parents=True, exist_ok=True)
    archivos = [
        f for f in sorted(CARPETA_VEHICULOS.iterdir())
        if f.is_file() and f.suffix.lower() in EXTENSIONES_FOTOS
    ]

    if not archivos:
        print(f"\nNo se encontraron fotos en la carpeta:")
        print(f"  {CARPETA_VEHICULOS}")
        print("Agrega archivos a esa carpeta y vuelve a ejecutar el programa.")
        return

    print(f"\nCargando modelo YOLO ({RUTA_MODELO.name})...")
    modelo = YOLO(str(RUTA_MODELO))

    print(f"Archivos encontrados en 'Registro de vehiculos': {len(archivos)}")
    print("Iniciando procesamiento por lotes...\n")

    cargar_registro(forzar_recarga=True)
    CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
    filas_log = []
    lista_galeria = []

    inicio_lote = perf_counter()
    for i, archivo in enumerate(archivos, start=1):
        print(f"[{i}/{len(archivos)}] Procesando: {archivo.name}")

        inicio_foto = perf_counter()
        anotada, resultado = procesar_archivo_foto(archivo, modelo)
        estado = resultado["estado"]
        patente = resultado.get("patente_detectada", "") or resultado.get("texto_ocr", "")
        duracion = f"{perf_counter() - inicio_foto:.2f}".replace(".", ",")
        print(f"  -> [{estado}] {patente} ({duracion} s)")
        filas_log.append(fila_bitacora(archivo.name, resultado))
        if anotada is not None:
            lista_galeria.append({
                "nombre_archivo": archivo.name,
                "imagen": anotada
            })

    try:
        guardar_bitacora(filas_log)
    except PermissionError:
        print(f"No se pudo reemplazar {RUTA_LOG_ACCESOS}. Si esta abierto en Excel, cierralo y vuelve a correr el programa.")
        return

    print("\n" + "=" * 60)
    print(" PROCESAMIENTO POR LOTES COMPLETADO ")
    duracion = f"{perf_counter() - inicio_lote:.2f}".replace(".", ",")
    print(f"Tiempo de procesamiento: {duracion} s")
    print(f"• Resultados guardados en: {CARPETA_SALIDAS}")
    print(f"• Registro de auditoria CSV: {RUTA_LOG_ACCESOS}")
    print("=" * 60)

    # Abrir la galeria interactiva al final con todas las imagenes procesadas
    if lista_galeria:
        mostrar_galeria(lista_galeria)


if __name__ == "__main__":
    main()
