# Guarda los graficos de cada analisis en una version numerada

import csv
from pathlib import Path

import matplotlib

# guarda los graficos como imagnes sin abrir ventanas
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


CARPETA_FOTOS = Path(__file__).resolve().parent / "Registro de vehiculos"
BITACORA = CARPETA_FOTOS / "Resultados" / "registro_accesos.csv"
CARPETA_ANALISIS = BITACORA.parent / "Analisis"
ESTADOS = ("Confirmada", "No confirmada", "Ilegible", "Sin deteccion", "Error de archivo")
ESTADOS_ACCESO = ("AUTORIZADO", "NO AUTORIZADO")
CLASIFICACION = {
    "AUTORIZADO": "Confirmada",
    "NO AUTORIZADO": "Confirmada",
    "LECTURA NO CONFIRMADA": "No confirmada",
    "ILEGIBLE": "Ilegible",
    "SIN DETECCION": "Sin deteccion",
    "ERROR ARCHIVO": "Error de archivo",
}

def leer_corrida():
    resultados = {}
    with BITACORA.open(encoding="utf-8-sig", newline="") as archivo:
        # usa los encabezados del csv como nombres de las columnas
        filas = csv.DictReader(archivo)
        columnas = filas.fieldnames or []
        if "Archivo" not in columnas or "Estado" not in columnas:
            raise ValueError("La bitacora debe tener las columnas Archivo y Estado.")
        for fila in filas:
            nombre = (fila["Archivo"] or "").strip()
            estado = (fila["Estado"] or "").strip().upper()
            # cada foto debe aparecer una sola vez y llevar solo su nombre
            if not nombre or Path(nombre).name != nombre or nombre in resultados:
                raise ValueError(f"Nombre de foto invalido o repetido: {nombre}")
            if estado not in CLASIFICACION:
                raise ValueError(f"Estado desconocido en {nombre}: {estado}")
            resultados[nombre] = {
                "estado": CLASIFICACION[estado],
                "estado_bitacora": estado,
                # la columna motivo solo aparece en archivos anteriores
                "motivo": fila.get("Motivo") or "",
            }
    if not resultados:
        raise ValueError("La bitacora no contiene fotos procesadas.")
    return resultados

def resumir(resultados):
    conteo = {}
    for estado in ESTADOS + ESTADOS_ACCESO:
        conteo[estado] = 0

    for datos in resultados.values():
        conteo[datos["estado"]] += 1
        # una lectura confirmada puede ser autorizada o no autorizada
        estado_bitacora = datos["estado_bitacora"]
        if estado_bitacora in ESTADOS_ACCESO:
            conteo[estado_bitacora] += 1

    conteo["Total"] = len(resultados)
    # una patente detectada cuenta aunque el texto quede ilegible o sin confirmar
    conteo["Detectada"] = conteo["Confirmada"] + conteo["No confirmada"] + conteo["Ilegible"]
    return conteo

def porcentaje(cantidad, total):
    valor = 100 * cantidad / total
    return f"{valor:.1f}".replace(".", ",") + " %"

def mostrar_resumen(conteo, version):
    total = conteo["Total"]
    detectadas = conteo["Detectada"]
    confirmadas = conteo["Confirmada"]
    print(f"\nVersion {version} ({total} fotos)")
    print(f"  Detecciones: {detectadas}/{total} ({porcentaje(detectadas, total)})")
    print(f"  Lecturas confirmadas: {confirmadas}/{total} ({porcentaje(confirmadas, total)})")
    for estado in ESTADOS[1:]:
        print(f"  {estado}: {conteo[estado]}")

def graficar_deteccion(conteo, version, ruta):
    figura, eje = plt.subplots(figsize=(7, 4), layout="constrained")
    total = conteo["Total"]
    cantidades = [conteo["Detectada"], conteo["Confirmada"]]
    valores = []
    etiquetas = []
    for cantidad in cantidades:
        valores.append(100 * cantidad / total)
        etiquetas.append(porcentaje(cantidad, total))

    barras = eje.bar(["Patentes detectadas", "Lecturas confirmadas"], valores, 0.55,
                     color="#176a91")
    eje.bar_label(barras, labels=etiquetas, padding=3)
    # dejar espacio sobre el 100 por ciento para el texto de las barras
    eje.set_ylim(0, 110)
    eje.set_yticks(range(0, 101, 20))
    eje.set_ylabel("Porcentaje de fotos")
    eje.set_title(f"Version {version} - Deteccion y lectura ({total} fotos)")
    eje.grid(axis="y", alpha=0.25)
    eje.set_axisbelow(True)
    figura.savefig(ruta, dpi=160)
    plt.close(figura)

def graficar_estados(conteo, version, ruta):
    figura, eje = plt.subplots(figsize=(7, 4), layout="constrained")
    colores = ("#287b61", "#d49b39", "#68788d", "#ad5b55", "#56505d")
    cantidades = [conteo[estado] for estado in ESTADOS]
    barras = eje.barh(ESTADOS, cantidades, color=colores)
    eje.bar_label(barras, padding=4)
    eje.set_xlim(0, max(cantidades) * 1.15)
    eje.invert_yaxis()
    # el eje muestra cantidades de fotos, por eso se usan valores enteros
    eje.xaxis.set_major_locator(MaxNLocator(integer=True))
    eje.set_xlabel("Cantidad de fotos")
    eje.set_title(f"Version {version} - Estados de la corrida ({conteo['Total']} fotos)")
    figura.savefig(ruta, dpi=160)
    plt.close(figura)

def graficar_autorizacion(conteo, version, ruta):
    figura, eje = plt.subplots(figsize=(7, 4), layout="constrained")
    cantidades = [conteo[estado] for estado in ESTADOS_ACCESO]
    barras = eje.bar(["Autorizadas", "No autorizadas"], cantidades, 0.55,
                     color=["#287b61", "#ad5b55"])
    eje.bar_label(barras, padding=4)
    eje.set_ylim(0, max(1, max(cantidades) * 1.15))
    eje.yaxis.set_major_locator(MaxNLocator(integer=True))
    eje.set_ylabel("Cantidad de lecturas")
    eje.set_title(f"Version {version} - Autorizacion ({sum(cantidades)} lecturas confirmadas)")
    eje.grid(axis="y", alpha=0.25)
    eje.set_axisbelow(True)
    figura.savefig(ruta, dpi=160)
    plt.close(figura)

def crear_carpeta_version():
    CARPETA_ANALISIS.mkdir(parents=True, exist_ok=True)
    versiones = []
    for ruta in CARPETA_ANALISIS.iterdir():
        if ruta.name.startswith("version_"):
            numero = ruta.name.removeprefix("version_")
            if numero.isdecimal():
                versiones.append(int(numero))

    version = max(versiones, default=0) + 1
    while True:
        carpeta = CARPETA_ANALISIS / f"version_{version}"
        try:
            carpeta.mkdir()
        except FileExistsError:
            # probar el numero sigiente si otra corrida ya creo esta carpeta
            version += 1
        else:
            return version, carpeta

def analizar():
    resultados = leer_corrida()
    conteo = resumir(resultados)
    version, carpeta = crear_carpeta_version()
    # cada nombre de archivo va junto a la funcion que guarda su grafico
    graficos = (
        ("deteccion_lectura.png", graficar_deteccion),
        ("estados_corrida.png", graficar_estados),
        ("autorizacion_patentes.png", graficar_autorizacion),
    )
    try:
        for nombre, graficar in graficos:
            graficar(conteo, version, carpeta / nombre)
    except Exception:
        # descartar una version incompleta si falla la escritura de los graficos
        for nombre, _ in graficos:
            (carpeta / nombre).unlink(missing_ok=True)
        carpeta.rmdir()
        raise

    mostrar_resumen(conteo, version)
    print("\nFotos sin lectura confirmada:")
    for nombre, datos in resultados.items():
        if datos["estado"] != "Confirmada":
            motivo = datos["motivo"] or datos["estado"]
            print(f"  {nombre}: {motivo}")

    print(f"\nGraficos guardados en {carpeta}")
    for nombre, _ in graficos:
        print(f"  {nombre}")
    print("Los conteos representan estados del programa. La exactitud requiere patentes de referencia.")

if __name__ == "__main__":
    try:
        analizar()
    except (OSError, ValueError) as error:
        raise SystemExit(f"No se pudo completar el analisis: {error}") from None
