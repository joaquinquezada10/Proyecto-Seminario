# Deteccion de patentes en una obra de construccion

Proyecto del ramo Seminario en Ciencias de la Ingenieria. El prototipo apoya
el control de acceso vehicular a una obra. Recibe fotografias, reconoce
patentes chilenas y comprueba si figuran en el registro de autorizados.

## Como funciona

1. YOLOv8 propone zonas donde podria haber una patente.
2. OpenCV recorta y prepara las zonas detectadas.
3. EasyOCR lee los caracteres. Si sobran caracteres, el programa intenta una
   relectura automatica con recortes mas ajustados. La recuperacion exige que
   dos variantes coincidan en una patente completa.
4. El programa consulta `patentes_autorizadas.csv` y guarda el resultado en
   una imagen anotada y en la bitacora.

El repositorio incluye el detector entrenado en `modelos/best.pt` y los
modelos de EasyOCR en `modelos/easyocr/`.

## Como usarlo

1. Crear una carpeta llamada `Registro de vehiculos`. Se admiten `.jpg`, `.jpeg`,
   `.png`, `.bmp`, `.webp` y `.heic`.
2. Completar `patentes_autorizadas.csv` con los vehiculos de prueba.
   Conserva los encabezados. Este es un ejemplo ficticio.

   ```csv
   patente,conductor,estado
   ABCD12,Conductor de prueba,AUTORIZADO
   ```

3. Ejecuta el programa en el `main.py`

Al terminar se abre la galeria. Usa A o la flecha izquierda para retroceder,
D o la flecha derecha para avanzar y Esc para cerrar.

## Resultados

Las fotos anotadas y el archivo `registro_accesos.csv` se guardan en
`Registro de vehiculos/Resultados`. Las salidas de fotos HEIC se guardan
como PNG. La bitacora se reemplaza al finalizar cada corrida con fotos y
guarda una fila por imagen con el nombre del archivo, el texto que leyo el
OCR, la patente interpretada, las confianzas, el estado y el motivo de la
decision.

| Estado | Significado |
| --- | --- |
| `AUTORIZADO` | La lectura coincide con una patente cuyo estado en el CSV es `AUTORIZADO`. |
| `NO AUTORIZADO` | La lectura confirmada no tiene una coincidencia exacta autorizada. |
| `LECTURA NO CONFIRMADA` | El OCR obtuvo una patente candidata, pero las lecturas discreparon o tuvieron poco respaldo. El sistema no autoriza el acceso. |
| `ILEGIBLE` | El programa encontro una caja, pero no obtuvo una lectura valida. |
| `SIN DETECCION` | El programa no encontro una caja de patente que superara los filtros. |

Por defecto se analiza toda la imagen. Con una camara fija puedes limitar la
deteccion a una zona ajustando `ZONA_ACCESO` en `main.py`. El valor
`(0.25, 0.25, 0.75, 0.75)` selecciona la zona central con cuatro fracciones
en el orden izquierda, arriba, derecha y abajo.

## Archivos principales

- `main.py` procesa las fotos, guarda la bitacora y abre la galeria.
- `lector.py` abre y prepara las fotos, y reconoce los caracteres.
- `registro.py` consulta las patentes en el CSV de autorizados.
- `entrenar.py` entrena el detector de patentes.
