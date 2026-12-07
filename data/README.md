# Datos del proyecto

Los archivos originales no se incluyen en el repositorio por su tamaño. Descárguelos de los enlaces siguientes y guárdelos **sin modificar ni descomprimir** en la carpeta `Datos/` de la raíz del repositorio (o en la carpeta indicada por la variable de entorno `TFM_DATOS`). Después ejecute `python src/huellas_datos.py` y compare las huellas con la tabla.

## Archivos, fuentes y condiciones de uso

| Archivo | Fuente | Fecha de descarga | Condiciones de uso | SHA-256 (inicio) |
|---|---|---|---|---|
| `Homicidios SIEDCO.xlsx` | Policía Nacional de Colombia - SIEDCO | 2026-11-08 | Información pública (Ley 1712 de 2014) | `13bb48b56f1179fd…` |
| `HOMICIDIO INTENCIONAL.xlsx` | Ministerio de Defensa Nacional | 2026-11-08 | Información pública (Ley 1712 de 2014) | `9162084e2bb9276b…` |
| `PPED-AreaMun-2018-2042_VP.xlsx` | DANE - Proyecciones de población municipal por área 2018-2042 | 2026-11-08 | Información pública; citar al DANE como fuente | `1ea83594ad308bec…` |
| `TerriData_Dim6_Convivenci y seguridad ciudadana.xlsx` | DNP - TerriData, dimensión 6 | 2026-11-08 o antes (versión DNP del 2026-08-07) | Datos abiertos; citar al DNP como fuente | `45c6256526d536f3…` |
| `TerriData_Dim12_ECONOMIA.xlsx` | DNP - TerriData, dimensión 12 | 2026-11-08 o antes (versión DNP del 2026-08-07) | Datos abiertos; citar al DNP como fuente | `347ea01288778629…` |
| `TerriData_Dim14_Pobreza.xlsx` | DNP - TerriData, dimensión 14 | 2026-11-08 o antes (versión DNP del 2026-08-07) | Datos abiertos; citar al DNP como fuente | `234154c2f3628b0f…` |
| `TerriData_Dim2.xlsx.zip` | DNP - TerriData, dimensión 2 (Demografía y población) | 2026-12-01 | Datos abiertos; citar al DNP como fuente | pendiente |
| `TerriData_Dim7.xlsx.zip` | DNP - TerriData, dimensión 7 (Finanzas públicas) | 2026-12-01 | Datos abiertos; citar al DNP como fuente | pendiente |
| `MGN2024_MPIO_POLITICO.zip` | DANE - Marco Geoestadístico Nacional 2024, nivel municipal | 2026-12-01 | Información pública; citar al DANE como fuente | pendiente |

La huella completa de cada archivo está en `data/huellas_datos.csv`.

## Enlaces de descarga

- `Homicidios SIEDCO.xlsx`: https://portalsiedco.policia.gov.co:4443/extensions/PortalPublico/index.html
- `HOMICIDIO INTENCIONAL.xlsx`: https://www.mindefensa.gov.co/defensa-y-seguridad/datos-y-cifras/informacion-estadistica
- `PPED-AreaMun-2018-2042_VP.xlsx`: https://www.dane.gov.co/index.php/estadisticas-por-tema/demografia-y-poblacion/proyecciones-de-poblacion
- `TerriData_Dim6_Convivenci y seguridad ciudadana.xlsx`: https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim6.xlsx.zip
- `TerriData_Dim12_ECONOMIA.xlsx`: https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim12.xlsx.zip
- `TerriData_Dim14_Pobreza.xlsx`: https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim14.xlsx.zip
- `TerriData_Dim2.xlsx.zip`: https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim2.xlsx.zip
- `TerriData_Dim7.xlsx.zip`: https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim7.xlsx.zip
- `MGN2024_MPIO_POLITICO.zip`: https://geoportal.dane.gov.co/descargas/mgn_2024/MGN2024_MPIO_POLITICO.zip

Los archivos de SIEDCO y del Ministerio de Defensa se obtienen desde los portales indicados filtrando el delito *homicidio* (SIEDCO) y *homicidio intencional* (Ministerio de Defensa) para todo el país y todo el periodo disponible, y exportando a Excel.

## Uso responsable

Todas las fuentes son información pública de entidades oficiales colombianas (Ley 1712 de 2014). Cite a la entidad como fuente. Los datos son agregados por municipio y no contienen datos personales.
