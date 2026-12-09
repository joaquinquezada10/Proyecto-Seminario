# Guarda los graficos de cada analisis en una version numerada

import csv
from pathlib import Path

import matplotlib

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
        lector = csv.DictReader(archivo)
        if not {"Archivo", "Estado"}.issubset(lector.fieldnames or []):
            raise ValueError("La bitacora debe tener las columnas Archivo y Estado.")
        for fila in lector:
            nombre = (fila["Archivo"] or "").strip()
            estado = (fila["Estado"] or "").strip().upper()
            if not nombre or Path(nombre).name != nombre or nombre in resultados:
                raise ValueError(f"Nombre de foto invalido o repetido: {nombre}")
            if estado not in CLASIFICACION:
                raise ValueError(f"Estado desconocido en {nombre}: {estado}")
            resultados[nombre] = {
                "estado": CLASIFICACION[estado],
                "estado_bitacora": estado,
                "motivo": fila.get("Motivo") or "",
            }
    if not resultados:
        raise ValueError("La bitacora no contiene fotos procesadas.")
    return resultados


def resumir(resultados):
    conteo: dict[str, int] = dict.fromkeys(ESTADOS + ESTADOS_ACCESO, 0)
    for datos in resultados.values():
        conteo[datos["estado"]] += 1
        estado_bitacora = datos["estado_bitacora"]
        if estado_bitacora in ESTADOS_ACCESO:
            conteo[estado_bitacora] += 1

    conteo["Total"] = len(resultados)
    # Incluso una caja ilegible cuenta como deteccion.
    conteo["Detectada"] = conteo["Confirmada"] + conteo["No confirmada"] + conteo["Ilegible"]
    return conteo


def porcentaje(cantidad, total):
    return f"{100 * cantidad / total:.1f}".replace(".", ",") + " %"


def mostrar_resumen(conteo, version):
    total = conteo["Total"]
    print(f"\nVersion {version} ({total} fotos)")
    for indicador, etiqueta in (("Detectada", "Detecciones"), ("Confirmada", "Lecturas confirmadas")):
        cantidad = conteo[indicador]
        print(f"  {etiqueta}: {cantidad}/{total} ({porcentaje(cantidad, total)})")
    for estado in ESTADOS[1:]:
        print(f"  {estado}: {conteo[estado]}")


def graficar_deteccion(conteo, version, ruta):
    figura, eje = plt.subplots(figsize=(7, 4), layout="constrained")
    total = conteo["Total"]
    cantidades = [conteo["Detectada"], conteo["Confirmada"]]
    tasas = [100 * cantidad / total for cantidad in cantidades]
    barras = eje.bar(["Patentes detectadas", "Lecturas confirmadas"], tasas, 0.55,
                     color="#176a91")
    eje.bar_label(barras, labels=[porcentaje(c, total) for c in cantidades], padding=3)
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
            version += 1
        else:
            return version, carpeta


def analizar():
    resultados = leer_corrida()
    conteo = resumir(resultados)
    version, carpeta = crear_carpeta_version()
    graficos = (
        ("deteccion_lectura.png", graficar_deteccion),
        ("estados_corrida.png", graficar_estados),
        ("autorizacion_patentes.png", graficar_autorizacion),
    )
    try:
        for nombre, graficar in graficos:
            graficar(conteo, version, carpeta / nombre)
    except Exception:
        # Descartar una version incompleta si falla la escritura de los graficos.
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
