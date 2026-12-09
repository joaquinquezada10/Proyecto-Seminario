# Entrena yolo con las imagenes etiquetadas y guarda los resultados en runs

from pathlib import Path
from ultralytics import YOLO

def main():
    carpeta_proyecto = Path(__file__).resolve().parent
    ruta_modelo = carpeta_proyecto / "yolov8n.pt"
    ruta_datos = carpeta_proyecto / "dataset" / "data.yaml"
    carpeta_resultados = carpeta_proyecto / "runs"

    modelo = YOLO(str(ruta_modelo))

    modelo.train(
        data=str(ruta_datos),
        epochs=50,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project=str(carpeta_resultados),
        name="patentes_50epocas"
    )

if __name__ == "__main__":
    main()
