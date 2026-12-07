# Clasificación del riesgo de homicidio en los municipios de Colombia

Código del Trabajo Fin de Máster *Modelo de aprendizaje automático para el análisis predictivo y espacial de la seguridad ciudadana* (Máster Universitario en Inteligencia Artificial, UNIR). Autor: Luis Alberto Castillo González.

La herramienta clasifica cada municipio de Colombia en riesgo **bajo, medio o alto** de homicidio para el año siguiente (terciles anuales de la tasa suavizada por 100.000 habitantes), explica cada estimación con valores SHAP, agrupa los municipios en tipologías socioeconómicas y presenta los resultados en un tablero Streamlit. Usa solo datos públicos agregados por municipio y **no tiene interpretación causal**.

## Estructura

```
src/                      pipeline (ejecutar en este orden)
  config.py               rutas, semilla, particiones y nombres de variables
  huellas_datos.py        fuente, fecha y huella SHA-256 de los archivos originales
  auditoria_datos.py      SIEDCO y Ministerio de Defensa: agregación y contraste
  terridata.py            conversión e inventario de TerriData (DNP)
  variable_objetivo.py    tasa, suavizado bayesiano empírico, terciles y persistencia
  comparar_etiquetas.py   comparación de definiciones de la etiqueta (A, B, C)
  cartografia.py          MGN del DANE: geometría, vecindad y regiones
  panel_predictores.py    embudo de selección, auditoría de variables y diccionario
  tipologias.py           K-Means y Ward, índices internos, perfiles y Moran
  modelado.py             persistencia, referencia logística, L1, Random Forest, XGBoost
  explicabilidad.py       SHAP global, local y estabilidad
  figuras.py              figuras de la memoria
app/app.py                tablero Streamlit
docs/diccionario_datos.csv
data/README.md            origen, condiciones de uso y huellas de los datos
requirements.txt          dependencias con versión fijada
```

## Instalación

Requiere Python 3.11 o superior.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Datos

Los archivos originales no se incluyen en el repositorio por su tamaño. Descárguelos de los enlaces de `data/README.md`, guárdelos **sin modificar** en una carpeta `Datos/` en la raíz del repositorio (o indique otra carpeta con la variable de entorno `TFM_DATOS`) y compruebe sus huellas con `python src/huellas_datos.py`.

## Ejecución

```bash
python src/huellas_datos.py
python src/auditoria_datos.py
python src/terridata.py
python src/variable_objetivo.py
python src/comparar_etiquetas.py
python src/cartografia.py
python src/panel_predictores.py
python src/tipologias.py
python src/modelado.py
python src/explicabilidad.py
python src/figuras.py
streamlit run app/app.py
```

Todas las salidas se escriben en `Datos/procesados`, `Datos/auditoria`, `Datos/modelos` y `Datos/figuras`. La semilla es fija (`SEMILLA = 42` en `src/config.py`), de modo que una ejecución limpia reproduce las tablas de la memoria.

## Licencia y uso responsable

Código bajo licencia MIT. Las estimaciones son un apoyo al análisis de planeación territorial: no deben usarse para decisiones automáticas ni para focalizar acciones policiales sobre personas o poblaciones concretas.
