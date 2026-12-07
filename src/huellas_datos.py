"""
Registro de los archivos originales: fuente, enlace de descarga, fecha de descarga,
tamaño y huella SHA-256 (Anexo A; RNF03 y trazabilidad del apartado 4.5).

Las fechas de descarga se registran a mano en FUENTES cuando se descarga un archivo.
El script verifica que los archivos de Datos/ coinciden con los registrados.

Uso:  python src/huellas_datos.py
Salida: Datos/huellas_datos.csv (y copia en data/huellas_datos.csv del repositorio)
"""
import hashlib

import pandas as pd

from config import DATOS, REPO

FUENTES = [
    ("Homicidios SIEDCO.xlsx", "Policía Nacional de Colombia - SIEDCO",
     "https://portalsiedco.policia.gov.co:4443/extensions/PortalPublico/index.html", "2026-11-08",
     "Información pública (Ley 1712 de 2014)"),
    ("HOMICIDIO INTENCIONAL.xlsx", "Ministerio de Defensa Nacional",
     "https://www.mindefensa.gov.co/defensa-y-seguridad/datos-y-cifras/informacion-estadistica", "2026-11-08",
     "Información pública (Ley 1712 de 2014)"),
    ("PPED-AreaMun-2018-2042_VP.xlsx", "DANE - Proyecciones de población municipal por área 2018-2042",
     "https://www.dane.gov.co/index.php/estadisticas-por-tema/demografia-y-poblacion/proyecciones-de-poblacion",
     "2026-11-08", "Información pública; citar al DANE como fuente"),
    ("TerriData_Dim6_Convivenci y seguridad ciudadana.xlsx", "DNP - TerriData, dimensión 6",
     "https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim6.xlsx.zip",
     "2026-11-08 o antes (versión DNP del 2026-08-07)", "Datos abiertos; citar al DNP como fuente"),
    ("TerriData_Dim12_ECONOMIA.xlsx", "DNP - TerriData, dimensión 12",
     "https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim12.xlsx.zip",
     "2026-11-08 o antes (versión DNP del 2026-08-07)", "Datos abiertos; citar al DNP como fuente"),
    ("TerriData_Dim14_Pobreza.xlsx", "DNP - TerriData, dimensión 14",
     "https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim14.xlsx.zip",
     "2026-11-08 o antes (versión DNP del 2026-08-07)", "Datos abiertos; citar al DNP como fuente"),
    ("TerriData_Dim2.xlsx.zip", "DNP - TerriData, dimensión 2 (Demografía y población)",
     "https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim2.xlsx.zip",
     "2026-12-01", "Datos abiertos; citar al DNP como fuente"),
    ("TerriData_Dim7.xlsx.zip", "DNP - TerriData, dimensión 7 (Finanzas públicas)",
     "https://terridata.dnp.gov.co/shared-assets/docs/descargas/excel/dimensiones/TerriData_Dim7.xlsx.zip",
     "2026-12-01", "Datos abiertos; citar al DNP como fuente"),
    ("MGN2024_MPIO_POLITICO.zip", "DANE - Marco Geoestadístico Nacional 2024, nivel municipal",
     "https://geoportal.dane.gov.co/descargas/mgn_2024/MGN2024_MPIO_POLITICO.zip", "2026-12-01",
     "Información pública; citar al DANE como fuente"),
]


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> None:
    filas = []
    for archivo, fuente, url, fecha, uso in FUENTES:
        ruta = DATOS / archivo
        existe = ruta.exists()
        filas.append({"archivo": archivo, "fuente": fuente, "url": url, "fecha_descarga": fecha,
                      "condiciones_uso": uso, "presente": existe,
                      "bytes": ruta.stat().st_size if existe else None,
                      "sha256": sha256(ruta) if existe else None})
    df = pd.DataFrame(filas)
    df.to_csv(DATOS / "huellas_datos.csv", index=False)
    (REPO / "data").mkdir(exist_ok=True)
    df.to_csv(REPO / "data" / "huellas_datos.csv", index=False)
    print(df[["archivo", "presente", "bytes", "sha256"]].to_string(index=False))


if __name__ == "__main__":
    main()
