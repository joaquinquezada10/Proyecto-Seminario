# Detección de patentes en una obra

Proyecto del ramo Seminario en Ciencias de la Ingeniería. El programa busca
patentes chilenas en fotos, lee sus caracteres y revisa si el vehículo está
autorizado para entrar a la obra.

## Cómo usarlo

1. Instalar Python.
2. Poner las fotos en la carpeta `Registro de vehiculos`.
3. Completar `patentes_autorizadas.csv` con la patente, el conductor y el estado.
4. Ejecutar el `main.py`.

El modelo `modelos/best.pt` ya viene incluido. Al terminar se abre una galería.
Se puede cambiar de foto con las flechas y cerrar con Esc.

## Resultados

Las fotos anotadas y `registro_accesos.csv` quedan en
`Registro de vehiculos/Resultados`. El CSV se reemplaza en cada corrida.

Para guardar los gráficos de detección, lectura y autorización, se ejecuta `analisis.py`. Los gráficos quedan en una nueva carpeta numerada dentro de `Resultados/Analisis`.
