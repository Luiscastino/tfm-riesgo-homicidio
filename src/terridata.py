"""
Lectura e inventario de los archivos de TerriData (DNP).

Los archivos de TerriData vienen en formato largo: una fila por entidad,
indicador y año. Este script:
  1. Convierte cada Excel (o .xlsx.zip descargado) a CSV, conservando solo las filas municipales
     (códigos DIVIPOLA de 5 dígitos que no terminan en 000).
  2. Genera un inventario por indicador con años disponibles y número de
     municipios con dato, que alimenta la auditoría del apartado 5.2.

Uso (desde la raíz del repositorio):
    python src/terridata.py

Salidas:
    Datos/procesados/terridata/<archivo>.csv   (formato largo, solo municipios)
    Datos/auditoria/terridata_inventario.csv
"""
import csv
import shutil
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd

from config import AUD, DATOS, PROC

SALIDA = PROC / "terridata"

COLUMNAS = ["cod_mpio", "dimension", "subcategoria", "indicador", "valor", "anio", "fuente", "unidad"]


def es_municipio(codigo: str) -> bool:
    """Códigos municipales: 5 dígitos, sin '000' final (departamento) ni 01001 (Colombia)."""
    return (codigo is not None and len(codigo) == 5 and codigo.isdigit()
            and not codigo.endswith("000") and codigo != "01001")


def a_numero(valor):
    """TerriData usa coma decimal y punto de miles en texto."""
    if valor is None:
        return None
    if isinstance(valor, (int, float)):
        return float(valor)
    try:
        return float(str(valor).replace(".", "").replace(",", "."))
    except ValueError:
        return None


def extraer_zip(ruta: Path) -> Path:
    """Los archivos descargados de TerriData vienen como .xlsx.zip: se extrae el Excel a la caché."""
    with zipfile.ZipFile(ruta) as z:
        xlsx = [n for n in z.namelist() if n.lower().endswith(".xlsx")]
        if len(xlsx) != 1:
            raise ValueError(f"Se esperaba un .xlsx en {ruta.name}: {xlsx}")
        destino = PROC / "cache" / Path(xlsx[0]).name
        if not destino.exists() or destino.stat().st_mtime < ruta.stat().st_mtime:
            destino.parent.mkdir(parents=True, exist_ok=True)
            with z.open(xlsx[0]) as origen, open(destino, "wb") as f:
                shutil.copyfileobj(origen, f)
    return destino


def convertir(ruta: Path) -> Path:
    """Recorre el Excel en modo streaming (los archivos son grandes) y escribe un CSV."""
    nombre = ruta.name.replace(".xlsx.zip", "").replace(".xlsx", "")
    destino = SALIDA / (nombre + ".csv")
    if destino.exists() and destino.stat().st_mtime > ruta.stat().st_mtime:
        return destino
    excel = extraer_zip(ruta) if ruta.suffix == ".zip" else ruta
    wb = openpyxl.load_workbook(excel, read_only=True)
    with open(destino, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNAS)
        for ws in wb.worksheets:  # algunos archivos superan el millón de filas y usan varias hojas
            filas = ws.iter_rows(values_only=True)
            enc = list(next(filas))
            i = {c: enc.index(c) for c in enc if c}
            for r in filas:
                cod = r[i["Código Entidad"]]
                if not es_municipio(cod):
                    continue
                w.writerow([cod, r[i["Dimensión"]], r[i["Subcategoría"]], r[i["Indicador"]],
                            a_numero(r[i["Dato Numérico"]]), r[i["Año"]], r[i["Fuente"]],
                            r[i["Unidad de Medida"]]])
    return destino


def inventario(csvs: list[Path]) -> pd.DataFrame:
    """Años disponibles y municipios con dato por indicador."""
    partes = []
    for c in csvs:
        df = pd.read_csv(c, dtype={"cod_mpio": str})
        df = df[df["valor"].notna()]
        g = df.groupby(["dimension", "subcategoria", "indicador", "unidad"])
        partes.append(pd.DataFrame({
            "anio_min": g["anio"].min(),
            "anio_max": g["anio"].max(),
            "n_anios": g["anio"].nunique(),
            "municipios_max_anio": df.groupby(["dimension", "subcategoria", "indicador", "unidad", "anio"])["cod_mpio"]
                                     .nunique().groupby(level=[0, 1, 2, 3]).max(),
            "anios_2015_2025": df[df["anio"].between(2015, 2025)].groupby(
                ["dimension", "subcategoria", "indicador", "unidad"])["anio"].nunique(),
        }).reset_index())
    return pd.concat(partes).fillna({"anios_2015_2025": 0})


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    AUD.mkdir(parents=True, exist_ok=True)
    csvs = []
    for ruta in sorted(list(DATOS.glob("TerriData_*.xlsx")) + list(DATOS.glob("TerriData_*.xlsx.zip"))):
        print("Convirtiendo", ruta.name, flush=True)
        csvs.append(convertir(ruta))
    inv = inventario(csvs)
    inv.to_csv(AUD / "terridata_inventario.csv", index=False)
    print("Inventario:", len(inv), "indicadores ->", AUD / "terridata_inventario.csv")


if __name__ == "__main__":
    main()
