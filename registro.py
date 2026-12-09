# consulta si la patente esta en el csv de la empresa

import csv
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

CARPETA = Path(__file__).resolve().parent
RUTA_CSV_DEFECTO = CARPETA / "patentes_autorizadas.csv"

# guarda el registro en memoria para leer el csv una sola vez
_cache_registro: Optional[Dict[str, Dict[str, Any]]] = None

# caracteres que el ocr suele confundir
CONFUSIONES_OCR = {
    "0": {"O", "D", "Q", "U"},
    "O": {"0", "D", "Q", "U"},
    "1": {"I", "L", "T"},
    "I": {"1", "L", "T"},
    "8": {"B", "3"},
    "B": {"8", "3"},
    "3": {"8", "B"},
    "5": {"S"},
    "S": {"5"},
    "2": {"Z"},
    "Z": {"2"},
    "W": {"H", "M", "V"},
    "H": {"W", "M", "N"},
    "V": {"W", "U"},
    "U": {"V", "0", "O"},
}

def limpiar_patente(texto: str) -> str:
    if not texto:
        return ""

    # conserva solo las letras y los numeros usados en las patentes
    caracteres = []
    for caracter in str(texto).upper():
        if "A" <= caracter <= "Z" or "0" <= caracter <= "9":
            caracteres.append(caracter)
    return "".join(caracteres)

def cargar_registro(ruta_csv: Optional[Path] = None, forzar_recarga: bool = False) -> Dict[str, Dict[str, Any]]:
    global _cache_registro

    if _cache_registro is not None and not forzar_recarga and ruta_csv is None:
        return _cache_registro

    archivo = ruta_csv if ruta_csv is not None else RUTA_CSV_DEFECTO

    if not archivo.is_file():
        print(f"Aviso: No se encontro el archivo de registro en {archivo}")
        return {}

    # prueba otras codificaciones para poder leer csv guardados con excel
    codificaciones = ["utf-8-sig", "utf-8", "latin-1"]

    for codificacion in codificaciones:
        registro: Dict[str, Dict[str, Any]] = {}
        try:
            with archivo.open(encoding=codificacion) as documento:
                filas = csv.DictReader(documento)
                for fila in filas:
                    if not fila:
                        continue

                    # limpia los encabezados y conserva las columnas del csv
                    fila_limpia = {}
                    for columna, valor in fila.items():
                        if columna is not None:
                            nombre_columna = columna.strip().lower()
                            fila_limpia[nombre_columna] = str(valor).strip()

                    patente = limpiar_patente(fila_limpia.get("patente", ""))
                    if patente:
                        registro[patente] = fila_limpia
        except UnicodeDecodeError:
            continue

        if ruta_csv is None:
            _cache_registro = registro
        return registro

    print(f"Error: No se pudo leer el archivo CSV {archivo} con las codificaciones habituales.")
    return {}

def _buscar_patente_similar(patente_limpia: str, registro: Dict[str, Dict[str, Any]]) -> Optional[str]:
    if len(patente_limpia) != 6:
        return None

    for patente_registrada in registro:
        if len(patente_registrada) != 6:
            continue

        diferencias = 0
        for leido, registrado in zip(patente_limpia, patente_registrada):
            if leido == registrado:
                continue

            # solo se admite una diferencia y debe ser una confusion conocida
            diferencias += 1
            if registrado not in CONFUSIONES_OCR.get(leido, set()):
                diferencias = 2
                break

        if diferencias <= 1:
            return patente_registrada

    return None

def verificar_patente(patente: str, ruta_csv: Optional[Path] = None) -> Tuple[bool, Dict[str, Any]]:
    patente_limpia = limpiar_patente(patente)
    if not patente_limpia:
        return False, {
            "patente_consultada": patente,
            "patente_registrada": "",
            "conductor": "No especificado",
            "estado": "NO AUTORIZADO",
            "motivo": "Patente vacia o invalida",
            "coincidencia": "INVALIDA"
        }

    registro = cargar_registro(ruta_csv)

    # solo una coincidencia exacta puede autorizar el acceso
    if patente_limpia in registro:
        datos = registro[patente_limpia].copy()
        estado = datos.get("estado", "").upper()
        es_autorizado = estado == "AUTORIZADO"

        return es_autorizado, {
            "patente_consultada": patente_limpia,
            "patente_registrada": patente_limpia,
            "conductor": datos.get("conductor", "Sin asignar"),
            "estado": estado or "SIN ESTADO",
            "datos_completos": datos,
            "coincidencia": "EXACTA"
        }

    # una patente similar sirve para revisar posibles errores de lectura
    patente_similar = _buscar_patente_similar(patente_limpia, registro)
    if patente_similar is not None:
        datos = registro[patente_similar].copy()
        return False, {
            "patente_consultada": patente_limpia,
            "patente_registrada": patente_similar,
            "conductor": datos.get("conductor", "Sin asignar"),
            "estado": "NO AUTORIZADO",
            "datos_completos": datos,
            "coincidencia": "APROXIMADA",
            "motivo": "La lectura OCR no coincide exactamente con la patente registrada"
        }

    return False, {
        "patente_consultada": patente_limpia,
        "patente_registrada": "",
        "conductor": "Desconocido",
        "estado": "NO AUTORIZADO",
        "datos_completos": {},
        "coincidencia": "NO_ENCONTRADA"
    }

if __name__ == "__main__":
    print("=== Prueba del modulo registro.py ===")
    datos_cargados = cargar_registro(forzar_recarga=True)
    print(f"Patentes cargadas en registro: {len(datos_cargados)}\n")

    pruebas = ["PTKX93", "PT KX-93", "PTKX9B", "BBCL12", "XXYY99"]
    for patente in pruebas:
        autorizado, detalle = verificar_patente(patente)
        print(f"Consulta: '{patente}' -> Autorizado: {autorizado}")
        print(f"   Conductor: {detalle['conductor']} | Estado: {detalle['estado']} | Tipo: {detalle['coincidencia']}")
        print("-" * 50)
