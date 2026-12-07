"""
Construcción y validación de la variable objetivo del TFM (apartado 5.4).

Pasos:
  1. Lee las proyecciones municipales de población del DANE y valida el archivo.
     La unidad de análisis son los municipios: se excluyen las áreas no municipalizadas.
  2. Cruza la población con los homicidios de SIEDCO (salida de auditoria_datos.py).
     Los municipios sin homicidios registrados en un año quedan con 0 casos.
  3. Calcula la tasa bruta por 100.000 habitantes y la suaviza con el estimador
     bayesiano empírico global de Marshall (1991), año por año.
  4. Asigna el nivel de riesgo (0 = bajo, 1 = medio, 2 = alto) con los terciles
     de la tasa suavizada de cada año.
  5. Evalúa el modelo de referencia de persistencia (nivel t+1 = nivel t).
  6. Contrasta la tasa bruta con la tasa de homicidio intencional de TerriData.

Requiere haber ejecutado antes:
    python src/auditoria_datos.py
    python src/terridata.py

Uso (desde la raíz del repositorio):
    python src/variable_objetivo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import ANIO_FIN, ANIO_INICIO, AUD, DATOS, NIVELES, PROC

ARCHIVO_POBLACION = DATOS / "PPED-AreaMun-2018-2042_VP.xlsx"
HOJA_POBLACION = "PobMunicipalxÁrea"


# ---------------------------------------------------------------------------
# 1. Población DANE
# ---------------------------------------------------------------------------
def leer_poblacion() -> pd.DataFrame:
    """Población por municipio, año y área (formato largo del DANE)."""
    cache = PROC / "cache" / "poblacion_dane_municipal.csv"
    if cache.exists() and cache.stat().st_mtime > ARCHIVO_POBLACION.stat().st_mtime:
        return pd.read_csv(cache, dtype={"cod_mpio": str})
    df = pd.read_excel(ARCHIVO_POBLACION, sheet_name=HOJA_POBLACION, header=7, dtype={"DP": str, "MPIO": str})
    df = df.dropna(subset=["MPIO"]).rename(columns={
        "MPIO": "cod_mpio", "DPMP": "municipio", "DPNOM": "departamento",
        "AÑO": "anio", "ÁREA GEOGRÁFICA": "area", "TOTAL": "poblacion"})
    df = df[["cod_mpio", "municipio", "departamento", "anio", "area", "poblacion"]]
    df["anio"] = df["anio"].astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def validar_poblacion(pob: pd.DataFrame) -> pd.DataFrame:
    """Controles: unicidad, coherencia total = cabecera + rural, valores positivos."""
    ancho = pob.pivot_table(index=["cod_mpio", "anio"], columns="area", values="poblacion", aggfunc="sum")
    suma = ancho["Cabecera Municipal"] + ancho["Centros Poblados y Rural Disperso"]
    controles = {
        "municipios_por_anio_min": pob.groupby("anio")["cod_mpio"].nunique().min(),
        "municipios_por_anio_max": pob.groupby("anio")["cod_mpio"].nunique().max(),
        "anio_min": pob["anio"].min(),
        "anio_max": pob["anio"].max(),
        "duplicados_mpio_anio_area": int(pob.duplicated(["cod_mpio", "anio", "area"]).sum()),
        "filas_total_distinto_suma_areas": int((ancho["Total"] - suma).abs().gt(0).sum()),
        "poblacion_total_no_positiva": int((ancho["Total"] <= 0).sum()),  # ver municipio_anio_sin_poblacion.csv
        "codigos_formato_invalido": int((~pob["cod_mpio"].str.fullmatch(r"\d{5}")).sum()),
    }
    for a in (2018, 2025):
        controles[f"poblacion_nacional_{a}"] = int(ancho.xs(a, level="anio")["Total"].sum())
    return pd.DataFrame(controles.items(), columns=["control", "valor"])


# ---------------------------------------------------------------------------
# 2-4. Panel y variable objetivo
# ---------------------------------------------------------------------------
def construir_panel(pob: pd.DataFrame) -> pd.DataFrame:
    tot = pob[pob["area"] == "Total"]
    cab = pob[pob["area"] == "Cabecera Municipal"][["cod_mpio", "anio", "poblacion"]]
    panel = tot.merge(cab.rename(columns={"poblacion": "pob_cabecera"}), on=["cod_mpio", "anio"])
    panel = panel[panel["anio"].between(ANIO_INICIO, ANIO_FIN)]
    # Municipio-año con población 0: municipios creados o suprimidos durante el periodo
    # (p. ej., Nuevo Belén de Bajirá antes de 2024). Se excluyen y se documentan.
    excluidos = panel[panel["poblacion"] <= 0]
    excluidos[["cod_mpio", "municipio", "departamento", "anio"]].to_csv(AUD / "municipio_anio_sin_poblacion.csv", index=False)
    panel = panel[panel["poblacion"] > 0]
    # Unidad de análisis (apartado 5.2): municipios. Las áreas no municipalizadas (ANM) de
    # Amazonas, Guainía y Vaupés se excluyen por su población reducida y su falta de
    # cobertura en TerriData; se documentan en auditoria/anm_excluidas.csv.
    anm = panel["municipio"].str.contains(r"\(ANM\)")
    panel[anm][["cod_mpio", "municipio", "departamento", "anio", "poblacion", "area"]].assign(
        homicidios=lambda d: d.merge(pd.read_csv(PROC / "homicidios_siedco_municipio_anio.csv",
                                                 dtype={"cod_mpio": str}), how="left",
                                     on=["cod_mpio", "anio"])["casos"].fillna(0).values
    ).to_csv(AUD / "anm_excluidas.csv", index=False)
    panel = panel[~anm]
    hom = pd.read_csv(PROC / "homicidios_siedco_municipio_anio.csv", dtype={"cod_mpio": str})
    panel = panel.merge(hom.rename(columns={"casos": "homicidios"}), on=["cod_mpio", "anio"], how="left")
    panel["homicidios"] = panel["homicidios"].fillna(0).astype(int)
    panel["pct_cabecera"] = 100 * panel["pob_cabecera"] / panel["poblacion"]
    panel["tasa_bruta"] = 1e5 * panel["homicidios"] / panel["poblacion"]
    return panel.drop(columns="area")


def suavizado_bayes_empirico(casos: pd.Series, poblacion: pd.Series) -> pd.Series:
    """Estimador bayesiano empírico global de Marshall (1991), tasa por 100.000."""
    r = casos / poblacion
    m = casos.sum() / poblacion.sum()
    s2 = (poblacion * (r - m) ** 2).sum() / poblacion.sum() - m / poblacion.mean()
    s2 = max(s2, 0.0)
    w = s2 / (s2 + m / poblacion) if s2 > 0 else 0.0
    return 1e5 * (w * r + (1 - w) * m)


def asignar_niveles(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    panel["tasa_eb"] = panel.groupby("anio", group_keys=False).apply(
        lambda g: suavizado_bayes_empirico(g["homicidios"], g["poblacion"]), include_groups=False)
    panel["nivel"] = panel.groupby("anio")["tasa_eb"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)).astype(int)
    return panel


# ---------------------------------------------------------------------------
# 5. Modelo de referencia de persistencia
# ---------------------------------------------------------------------------
def f1_macro(y_true: pd.Series, y_pred: pd.Series) -> float:
    f1s = []
    for c in NIVELES:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def evaluar_persistencia(panel: pd.DataFrame) -> pd.DataFrame:
    """Para cada año t+1 se predice el nivel observado en t."""
    prev = panel[["cod_mpio", "anio", "nivel"]].assign(anio=lambda d: d["anio"] + 1)
    par = panel[["cod_mpio", "anio", "nivel"]].merge(prev, on=["cod_mpio", "anio"], suffixes=("", "_t"))
    filas = []
    for anio, g in par.groupby("anio"):
        alto = g["nivel"] == 2
        filas.append({
            "anio_objetivo": anio,
            "municipios": len(g),
            "exactitud": round((g["nivel"] == g["nivel_t"]).mean(), 3),
            "f1_macro": round(f1_macro(g["nivel"], g["nivel_t"]), 3),
            "exhaustividad_alto": round((g.loc[alto, "nivel_t"] == 2).mean(), 3),
            "pct_cambian_nivel": round(100 * (g["nivel"] != g["nivel_t"]).mean(), 1),
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 6. Contraste con TerriData
# ---------------------------------------------------------------------------
def contrastar_terridata(panel: pd.DataFrame) -> pd.DataFrame:
    ruta = PROC / "terridata" / "TerriData_Dim6_Convivenci y seguridad ciudadana.csv"
    td = pd.read_csv(ruta, dtype={"cod_mpio": str})
    td = td[td["indicador"] == "Tasa de homicidio intencional por cada 100.000 habitantes"]
    c = panel.merge(td[["cod_mpio", "anio", "valor"]], on=["cod_mpio", "anio"])
    return c.groupby("anio").apply(lambda g: pd.Series({
        "municipios_comunes": len(g),
        "correlacion": round(g["tasa_bruta"].corr(g["valor"]), 4),
        "dif_absoluta_mediana": round((g["tasa_bruta"] - g["valor"]).abs().median(), 2),
    }), include_groups=False).reset_index()


def main() -> None:
    pob = leer_poblacion()
    validar_poblacion(pob).to_csv(AUD / "poblacion_validacion.csv", index=False)

    panel = asignar_niveles(construir_panel(pob))
    panel.to_csv(PROC / "panel_variable_objetivo.csv", index=False)

    # Municipios de SIEDCO sin población en el DANE (no entran al panel)
    hom = pd.read_csv(PROC / "homicidios_siedco_municipio_anio.csv", dtype={"cod_mpio": str})
    hom = hom[hom["anio"].between(ANIO_INICIO, ANIO_FIN)]
    sin_pob = hom[~hom["cod_mpio"].isin(pob["cod_mpio"])]
    sin_pob.to_csv(AUD / "siedco_sin_poblacion.csv", index=False)

    clases = panel.groupby(["anio", "nivel"]).agg(
        municipios=("cod_mpio", "size"),
        tasa_eb_min=("tasa_eb", "min"), tasa_eb_max=("tasa_eb", "max"),
        municipios_sin_homicidios=("homicidios", lambda s: int((s == 0).sum()))).round(2).reset_index()
    clases.to_csv(AUD / "distribucion_clases.csv", index=False)
    evaluar_persistencia(panel).to_csv(AUD / "persistencia.csv", index=False)
    contrastar_terridata(panel).to_csv(AUD / "contraste_terridata.csv", index=False)

    resumen = {
        "municipios_panel": panel["cod_mpio"].nunique(),
        "filas_panel": len(panel),
        "homicidios_panel": int(panel["homicidios"].sum()),
        "homicidios_siedco_periodo": int(hom["casos"].sum()),
        "homicidios_sin_poblacion": int(sin_pob["casos"].sum()),
    }
    pd.DataFrame(resumen.items(), columns=["control", "valor"]).to_csv(AUD / "panel_resumen.csv", index=False)
    print("Listo:", resumen)


if __name__ == "__main__":
    main()
