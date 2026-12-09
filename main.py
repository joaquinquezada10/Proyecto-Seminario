# detecta patentes en fotos, lee sus caracteres y verifica la autorizacion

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


# por defecto se revisa toda la foto
# para una camara fija se puede indicar izquierda, arriba, derecha y abajo entre 0 y 1
ZONA_ACCESO: tuple[float, float, float, float] | None = None
COLUMNAS_LOG = [
    "Archivo", "Texto_OCR",
    "Patente_Detectada", "Patente_Registrada", "Conductor", "Tipo_Patente",
    "Estado"
]

def guardar_bitacora(filas):
    CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
    temporal = RUTA_LOG_ACCESOS.with_name(f"registro_accesos_{uuid4().hex}.tmp")

    # escribe primero un archivo temporal para evitar dejar un csv a medias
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
    cajas_filtradas: List[Tuple[List[int], float]] = []
    area_imagen = ancho_img * alto_img

    for coordenadas, confianza in zip(cajas_xyxy, confianzas):
        confianza = float(confianza)
        if confianza < 0.35:
            continue

        x1 = max(0, int(coordenadas[0]))
        y1 = max(0, int(coordenadas[1]))
        x2 = min(ancho_img, int(coordenadas[2]))
        y2 = min(alto_img, int(coordenadas[3]))

        ancho_caja = x2 - x1
        alto_caja = y2 - y1

        if ancho_caja < 35 or alto_caja < 15:
            continue

        # descarta cajas pequeñas por su area y por el espacio que ocupan en la foto
        area_caja = ancho_caja * alto_caja
        if area_caja < 1200:
            continue
        if area_imagen > 0 and area_caja / area_imagen < 0.00025:
            continue

        proporcion = ancho_caja / alto_caja
        caja = [x1, y1, x2, y2]
        if 1.3 <= proporcion <= 5.5:
            cajas_filtradas.append((caja, confianza))
        elif proporcion < 1.3 and confianza >= 0.8 and cajas_inclinadas is not None:
            # una caja alta con buena confianza puede corresponder a una patente inclinada
            cajas_inclinadas.append((caja, confianza))

    return unificar_cajas(cajas_filtradas)

def unificar_cajas(cajas):
    cajas_unificadas: List[Tuple[List[int], float]] = []
    usadas = [False] * len(cajas)

    for indice, (caja, confianza) in enumerate(cajas):
        if usadas[indice]:
            continue

        x1, y1, x2, y2 = caja
        confianza_maxima = confianza
        usadas[indice] = True

        for otro_indice in range(indice + 1, len(cajas)):
            if usadas[otro_indice]:
                continue

            otra_caja, otra_confianza = cajas[otro_indice]
            otro_x1, otro_y1, otro_x2, otro_y2 = otra_caja
            ancho_comun = max(0, min(x2, otro_x2) - max(x1, otro_x1))
            alto_comun = max(0, min(y2, otro_y2) - max(y1, otro_y1))
            area_comun = ancho_comun * alto_comun

            # compara la parte compartida con el area total y con la caja mas pequeña
            area_caja = (x2 - x1) * (y2 - y1)
            area_otra_caja = (otro_x2 - otro_x1) * (otro_y2 - otro_y1)
            area_total = area_caja + area_otra_caja - area_comun
            area_menor = min(area_caja, area_otra_caja)
            parte_del_total = area_comun / max(area_total, 1)
            parte_de_la_menor = area_comun / max(area_menor, 1)

            if parte_del_total > 0.30 or parte_de_la_menor > 0.45:
                x1 = min(x1, otro_x1)
                y1 = min(y1, otro_y1)
                x2 = max(x2, otro_x2)
                y2 = max(y2, otro_y2)
                confianza_maxima = max(confianza_maxima, otra_confianza)
                usadas[otro_indice] = True

        cajas_unificadas.append(([x1, y1, x2, y2], confianza_maxima))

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
    alto, ancho = imagen.shape[:2]
    # adapta el grosor y el tamaño del texto a la resolucion de la foto
    factor = max(0.45, ancho / 1200, alto / 700)
    cv2.rectangle(imagen, (x1, y1), (x2, y2), color_bgr, max(2, round(5 * factor)))

    fuente = cv2.FONT_HERSHEY_SIMPLEX
    textos = [(texto_linea1, 0.90, 2.0)]
    if texto_linea2:
        textos.append((texto_linea2, 0.72, 1.6))

    # reduce el texto si la etiqueta no cabe dentro de la foto
    ancho_maximo = ancho * 0.8
    while True:
        margen = max(2, round(7 * factor))
        lineas = []
        ancho_fondo = 0
        alto_fondo = margen
        for texto, escala_base, grosor_base in textos:
            escala = escala_base * factor
            grosor = max(1, round(grosor_base * factor))
            (ancho_texto, alto_texto), base = cv2.getTextSize(texto, fuente, escala, grosor)
            lineas.append((texto, escala, grosor, alto_texto, base))
            ancho_fondo = max(ancho_fondo, ancho_texto)
            alto_fondo += alto_texto + base + margen

        ancho_fondo += 2 * margen
        ajuste = min(ancho_maximo / ancho_fondo, (alto - 1) / alto_fondo)
        if ajuste >= 1:
            break
        factor *= ajuste * 0.98
        if factor < 0.1:
            return

    x_etiqueta = max(0, min(x1, ancho - ancho_fondo - 1))
    # usa el espacio de abajo si la etiqueta no cabe arriba de la patente
    y_etiqueta = y1 - alto_fondo if y1 >= alto_fondo else y2
    y_etiqueta = max(0, min(y_etiqueta, alto - alto_fondo - 1))
    esquina_etiqueta = (x_etiqueta + ancho_fondo, y_etiqueta + alto_fondo)
    cv2.rectangle(imagen, (x_etiqueta, y_etiqueta), esquina_etiqueta, color_bgr, -1)

    y = y_etiqueta + margen
    for texto, escala, grosor, alto_texto, base in lineas:
        cv2.putText(imagen, texto, (x_etiqueta + margen, y + alto_texto), fuente,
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

    # si es necesario se prueba un giro en cada sentido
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

    # el acceso solo se revisa cuando la lectura esta confirmada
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
    inicio_x, inicio_y = 0, 0
    zona = imagen
    if ZONA_ACCESO is not None:
        izquierda, arriba, derecha, abajo = ZONA_ACCESO
        inicio_x, inicio_y = int(izquierda * ancho), int(arriba * alto)
        zona = imagen[inicio_y:int(abajo * alto), inicio_x:int(derecha * ancho)]

    base, cajas, inversa, inclinadas = detectar_con_giro(zona, modelo)
    recortes = preparar_recortes(base, cajas)
    seleccion = elegir_lectura(recortes, base)
    if inclinadas and (seleccion is None or seleccion[0]["estado"] != "LEIDA"):
        recortes_inclinados = preparar_recortes_inclinados(zona, inclinadas)
        corregida = elegir_lectura(recortes_inclinados, rectificados=True)
        if corregida is not None:
            lectura_corregida = corregida[0]
            tiene_patente = bool(lectura_corregida["patente"])
            if (seleccion is None or lectura_corregida["estado"] == "LEIDA"
                    or (tiene_patente and not seleccion[0]["patente"])):
                seleccion = corregida
                inversa = None
                motivos = ("Recorte corregido por perspectiva", lectura_corregida["motivo"])
                lectura_corregida["motivo"] = ". ".join(filter(None, motivos))

    if seleccion is None:
        # el ultimo intento deja espacio extra para que el giro no corte la patente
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
        # devuelve las esquinas a la posicion que tenian antes del giro
        esquinas = np.array([[(x1, y1), (x2, y1), (x1, y2), (x2, y2)]], dtype=float)
        puntos = cv2.transform(esquinas, inversa)[0]
        x1, y1 = puntos.min(axis=0).astype(int)
        x2, y2 = puntos.max(axis=0).astype(int)
    # desplaza la caja si solo se reviso una zona de la foto
    caja = (
        max(0, x1 + inicio_x), max(0, y1 + inicio_y),
        min(ancho, x2 + inicio_x), min(alto, y2 + inicio_y)
    )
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
    if not lista_galeria:
        print("\nNo hay imagenes procesadas para mostrar en la galeria.")
        return

    total = len(lista_galeria)
    indice = 0
    nombre_ventana = "Galeria de control de acceso"

    # las flechas tienen codigos distintos en windows y linux
    teclas_anterior = (ord("a"), ord("A"), 2424832, 81)
    teclas_siguiente = (ord("d"), ord("D"), 2555904, 83)
    teclas_cerrar = (ord("q"), ord("Q"), 27)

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
        foto = lista_galeria[indice]
        imagen = foto["imagen"]
        alto, ancho = imagen.shape[:2]
        escala = min(1200 / ancho, 700 / alto)
        interpolacion = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
        medidas_vista = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
        vista = cv2.resize(imagen, medidas_vista, interpolation=interpolacion)

        vista = cv2.copyMakeBorder(vista, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        texto = f"[{indice + 1}/{total}] {foto['nombre_archivo']}"
        cv2.putText(vista, texto, (15, vista.shape[0] - 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(nombre_ventana, vista)

        tecla = cv2.waitKeyEx(50)

        # termina el ciclo si se cierra la ventana
        try:
            if cv2.getWindowProperty(nombre_ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

        if tecla in teclas_cerrar:
            break
        # al llegar a un extremo de la lista se vuelve al otro
        elif tecla in teclas_anterior:
            indice = (indice - 1) % total
        elif tecla in teclas_siguiente:
            indice = (indice + 1) % total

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
    archivos = []
    for archivo in sorted(CARPETA_VEHICULOS.iterdir()):
        if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES_FOTOS:
            archivos.append(archivo)

    if not archivos:
        print("\nNo se encontraron fotos en la carpeta:")
        print(f"  {CARPETA_VEHICULOS}")
        print("Agrega archivos a esa carpeta y vuelve a ejecutar el programa.")
        return

    print(f"\nCargando modelo YOLO ({RUTA_MODELO.name})...")
    modelo = YOLO(str(RUTA_MODELO))

    print(f"Archivos encontrados en 'Registro de vehiculos': {len(archivos)}")
    print("Iniciando procesamiento por lotes...\n")

    cargar_registro(forzar_recarga=True)
    CARPETA_SALIDAS.mkdir(parents=True, exist_ok=True)
    filas_bitacora = []
    lista_galeria = []

    inicio_lote = perf_counter()
    for numero, archivo in enumerate(archivos, start=1):
        print(f"[{numero}/{len(archivos)}] Procesando: {archivo.name}")

        inicio_foto = perf_counter()
        anotada, resultado = procesar_archivo_foto(archivo, modelo)
        estado = resultado["estado"]
        patente = resultado.get("patente_detectada", "") or resultado.get("texto_ocr", "")
        duracion = f"{perf_counter() - inicio_foto:.2f}".replace(".", ",")
        print(f"  -> [{estado}] {patente} ({duracion} s)")
        filas_bitacora.append(fila_bitacora(archivo.name, resultado))
        if anotada is not None:
            lista_galeria.append({
                "nombre_archivo": archivo.name,
                "imagen": anotada
            })

    try:
        guardar_bitacora(filas_bitacora)
    except PermissionError:
        print(f"No se pudo reemplazar {RUTA_LOG_ACCESOS}. Si esta abierto en Excel, cierralo y vuelve a correr el programa.")
        return

    print("\n" + "=" * 60)
    print(" PROCESAMIENTO POR LOTES COMPLETADO ")
    duracion = f"{perf_counter() - inicio_lote:.2f}".replace(".", ",")
    print(f"Tiempo de procesamiento: {duracion} s")
    print(f"Resultados guardados en: {CARPETA_SALIDAS}")
    print(f"Registro de accesos: {RUTA_LOG_ACCESOS}")
    print("=" * 60)

    if lista_galeria:
        mostrar_galeria(lista_galeria)

if __name__ == "__main__":
    main()
