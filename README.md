# Deteccion de patentes en una obra de construccion

Proyecto del ramo Seminario CS. Ingenieria.

El objetivo es detectar patentes en fotografias de vehiculos, leer sus
caracteres y verificar si estan registradas en los datos de la empresa.

## Herramientas

Python, YOLOv8, OpenCV y EasyOCR.

## Archivos principales

- entrenar.py: entrenamiento del modelo.
- main.py: procesamiento de fotos y escritura de la bitacora.
- lector.py: preprocesamiento y lectura con EasyOCR.
- registro.py: consulta del CSV de autorizados.
- requirements.txt: librerias necesarias.
- Modelo entrenado best.pt esta en la carpeta modelos.

## Descargas

- Dataset: https://drive.google.com/drive/folders/1nivlN_p1vRTM9kgUdG4DvNLWOuUNUjei?usp=sharing

## Uso

Crear un entorno virtual e instalar las librerias de `requirements.txt`.
Para usar el modelo incluido en `modelos/best.pt` basta con poner las fotos
en `Registro de vehiculos` y ejecutar `python main.py`. El dataset se
usa al entrenar de nuevo con `python entrenar.py`. Las fotos `.heic` se abren
directamente y su resultado anotado se guarda como PNG.

El programa revisa la imagen completa. Para una camara fija se puede ajustar
`ZONA_ACCESO` en `main.py` con cuatro fracciones del ancho y alto de la imagen.
Por ejemplo, `(0.25, 0.25, 0.75, 0.75)` selecciona la zona central.

`Registro de vehiculos/Resultados/registro_accesos.csv` se reemplaza al finalizar cada
corrida con archivos. Incluye el texto OCR, la patente interpretada, las
confianzas y el motivo de la decision. Las lecturas dudosas quedan como
`REVISAR`. La hora del CSV corresponde al procesamiento.
