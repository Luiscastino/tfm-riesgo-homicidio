"""
Auditoría de las fuentes de homicidio del TFM (apartado 5.2 de la memoria).

Lee los archivos originales descargados de SIEDCO (Policía Nacional) y del
Ministerio de Defensa Nacional, los agrega a nivel municipio-año y genera las
tablas de auditoría: cobertura temporal, municipios con registros, calidad de
códigos y comparación de totales entre fuentes.

Uso (desde la raíz del repositorio):
    python src/auditoria_datos.py

Entradas  : Datos/*.xlsx (archivos originales, no se modifican)
Salidas   : Datos/procesados/*.csv  y  Datos/auditoria/*.csv
"""
from pathlib import Path

import pandas as pd

from config import AUD, DATOS, PROC

ARCHIVO_SIEDCO = DATOS / "Homicidios SIEDCO.xlsx"
ARCHIVO_MINDEFENSA = DATOS / "HOMICIDIO INTENCIONAL.xlsx"


# ---------------------------------------------------------------------------
# Lectura (con caché CSV para no releer los Excel en cada ejecución)
# ---------------------------------------------------------------------------
def _leer_excel_con_cache(ruta: Path, fila_encabezado: int) -> pd.DataFrame:
    """Lee un Excel y guarda una copia CSV en Datos/procesados/cache."""
    cache = PROC / "cache" / (ruta.stem + ".csv")
    if cache.exists() and cache.stat().st_mtime > ruta.stat().st_mtime:
        return pd.read_csv(cache, dtype=str)
    df = pd.read_excel(ruta, header=fila_encabezado, dtype=str, engine="openpyxl")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def leer_siedco() -> pd.DataFrame:
    """Registros de homicidio de SIEDCO con código DIVIPOLA de 5 dígitos."""
    df = _leer_excel_con_cache(ARCHIVO_SIEDCO, fila_encabezado=0)
    out = pd.DataFrame({
        "anio": pd.to_numeric(df["Año"], errors="coerce"),
        "cod_dane_original": df["Código Dane"].str.strip(),
        "departamento": df["Departamento"].str.strip(),
        "municipio": df["Municipio"].str.strip(),
        "tematica": df["Temática"].str.strip(),
        "casos": pd.to_numeric(df["Cantidad"], errors="coerce"),
    })
    # SIEDCO usa 8 dígitos (municipio + 000); los 5 primeros son el DIVIPOLA
    out["cod_mpio"] = out["cod_dane_original"].str[:5]
    return out


def leer_mindefensa() -> pd.DataFrame:
    """Víctimas de homicidio intencional publicadas por el Ministerio de Defensa."""
    df = _leer_excel_con_cache(ARCHIVO_MINDEFENSA, fila_encabezado=5)
    fecha = pd.to_datetime(df["FECHA_HECHO"], errors="coerce")
    return pd.DataFrame({
        "anio": fecha.dt.year,
        "cod_mpio": df["COD_MUNI"].str.strip().str.zfill(5),
        "departamento": df["DEPARTAMENTO"].str.strip(),
        "municipio": df["MUNICIPIO"].str.strip(),
        "caracterizacion": df["SPOA_CARACTERIZACION"].str.strip(),
        "casos": pd.to_numeric(df["VICTIMAS"], errors="coerce"),
    })


# ---------------------------------------------------------------------------
# Transformación
# ---------------------------------------------------------------------------
def codigo_valido(cod: pd.Series) -> pd.Series:
    return cod.fillna("").str.fullmatch(r"\d{5}")


def agregar_municipio_anio(df: pd.DataFrame) -> pd.DataFrame:
    """Suma de casos por municipio y año (solo códigos DIVIPOLA válidos)."""
    ok = df[codigo_valido(df["cod_mpio"]) & df["anio"].notna()]
    return (ok.groupby(["cod_mpio", "anio"], as_index=False)["casos"].sum()
              .astype({"anio": int}))


# ---------------------------------------------------------------------------
# Auditoría
# ---------------------------------------------------------------------------
def resumen_por_anio(df: pd.DataFrame, fuente: str) -> pd.DataFrame:
    valido = codigo_valido(df["cod_mpio"])
    g = df.groupby("anio")
    return pd.DataFrame({
        "fuente": fuente,
        "registros": g.size(),
        "casos": g["casos"].sum(),
        "casos_codigo_invalido": df[~valido].groupby("anio")["casos"].sum(),
        "municipios_con_casos": df[valido].groupby("anio")["cod_mpio"].nunique(),
    }).fillna(0).reset_index()


def comparar_fuentes(a: pd.DataFrame, b: pd.DataFrame, nivel: str) -> pd.DataFrame:
    """Compara totales SIEDCO vs MinDefensa por año (nivel='nacional') o
    por departamento-año (nivel='departamental')."""
    claves = ["anio"] if nivel == "nacional" else ["cod_depto", "anio"]
    def tot(df):
        d = df.assign(cod_depto=df["cod_mpio"].str[:2])
        return d.groupby(claves)["casos"].sum()
    comp = pd.concat({"siedco": tot(a), "mindefensa": tot(b)}, axis=1).fillna(0)
    comp["diferencia"] = comp["siedco"] - comp["mindefensa"]
    comp["dif_pct"] = (100 * comp["diferencia"] / comp["mindefensa"].where(comp["mindefensa"] > 0)).round(2)
    return comp.reset_index()


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    AUD.mkdir(parents=True, exist_ok=True)

    siedco = leer_siedco()
    mdn = leer_mindefensa()

    # Valores de control de categorías (para documentar qué incluye cada fuente)
    siedco["tematica"].value_counts().to_csv(AUD / "siedco_tematicas.csv")
    mdn["caracterizacion"].value_counts().to_csv(AUD / "mindefensa_caracterizacion.csv")

    # Panel de conteos municipio-año
    agregar_municipio_anio(siedco).to_csv(PROC / "homicidios_siedco_municipio_anio.csv", index=False)
    agregar_municipio_anio(mdn).to_csv(PROC / "homicidios_mindefensa_municipio_anio.csv", index=False)

    # Tablas de auditoría
    pd.concat([resumen_por_anio(siedco, "SIEDCO"), resumen_por_anio(mdn, "MinDefensa")]) \
        .to_csv(AUD / "resumen_por_anio.csv", index=False)
    comparar_fuentes(siedco, mdn, "nacional").to_csv(AUD / "comparacion_nacional.csv", index=False)
    comparar_fuentes(siedco, mdn, "departamental").to_csv(AUD / "comparacion_departamental.csv", index=False)

    # Códigos no válidos (para revisión manual)
    inval = siedco.loc[~codigo_valido(siedco["cod_mpio"]), ["cod_dane_original", "departamento", "municipio"]]
    inval.value_counts().to_csv(AUD / "siedco_codigos_invalidos.csv")
    print("Auditoría terminada. Resultados en", AUD)


if __name__ == "__main__":
    main()
