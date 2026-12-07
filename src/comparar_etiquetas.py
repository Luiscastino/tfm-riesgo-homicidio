"""
Comparación de definiciones de la etiqueta de riesgo (revisión R2, apartado 5.4).

Opciones comparadas, todas con terciles anuales sobre la misma tasa por 100.000:
  A. Suavizado bayesiano empírico global (Marshall, 1991) hacia la media nacional (actual).
  B. Suavizado bayesiano empírico local hacia la media del departamento.
     Departamentos con menos de 3 municipios usan la media nacional.
  C. Tasa bruta sin suavizar (referencia).
La opción (c) de la R2 (etiqueta A con métricas aparte para municipios pequeños)
se cubre con las columnas de municipios de menos de 10.000 habitantes.

Unidad de análisis: municipios (se excluyen las áreas no municipalizadas, ANM).

Requiere: Datos/procesados/panel_variable_objetivo.csv (variable_objetivo.py)
Uso (desde la raíz del repositorio):  python src/comparar_etiquetas.py
Salidas: Datos/auditoria/comparacion_etiquetas.csv, comparacion_etiquetas_anual.csv,
         cortes_anuales_<opcion>.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import AUD, PROC, UMBRAL_PEQUENO
MIN_MPIOS_DEPTO = 3


# ---------------------------------------------------------------------------
# Estimadores
# ---------------------------------------------------------------------------
def eb_marshall(casos: pd.Series, pob: pd.Series) -> pd.Series:
    """Tasa suavizada (por 100.000) hacia la media del grupo recibido."""
    r = casos / pob
    m = casos.sum() / pob.sum()
    s2 = max((pob * (r - m) ** 2).sum() / pob.sum() - m / pob.mean(), 0.0)
    w = s2 / (s2 + m / pob) if s2 > 0 else 0.0
    return 1e5 * (w * r + (1 - w) * m)


def tasa_global(g: pd.DataFrame) -> pd.Series:
    return eb_marshall(g["homicidios"], g["poblacion"])


def tasa_departamental(g: pd.DataFrame) -> pd.Series:
    out = pd.Series(index=g.index, dtype=float)
    glob = eb_marshall(g["homicidios"], g["poblacion"])
    for _, d in g.groupby("cod_depto"):
        out[d.index] = (eb_marshall(d["homicidios"], d["poblacion"])
                        if len(d) >= MIN_MPIOS_DEPTO else glob[d.index])
    return out


def tasa_bruta(g: pd.DataFrame) -> pd.Series:
    return 1e5 * g["homicidios"] / g["poblacion"]


OPCIONES = {
    "A_global": tasa_global,
    "B_departamental": tasa_departamental,
    "C_bruta": tasa_bruta,
}


# ---------------------------------------------------------------------------
# Etiqueta y métricas
# ---------------------------------------------------------------------------
def terciles(s: pd.Series) -> pd.Series:
    return pd.qcut(s.rank(method="first"), 3, labels=False).astype(int)


def f1_macro(y: pd.Series, p: pd.Series) -> float:
    f1 = []
    for c in (0, 1, 2):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; re = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * pr * re / (pr + re) if pr + re else 0.0)
    return float(np.mean(f1))


def evaluar(panel: pd.DataFrame, col_nivel: str) -> pd.DataFrame:
    """Métricas por año objetivo para una etiqueta."""
    prev = panel[["cod_mpio", "anio", col_nivel]].assign(anio=lambda d: d["anio"] + 1)
    par = panel.merge(prev, on=["cod_mpio", "anio"], suffixes=("", "_t"))
    filas = []
    for anio, g in panel.groupby("anio"):
        cero = g["homicidios"] == 0
        peq = g["poblacion"] < UMBRAL_PEQUENO
        fila = {
            "anio": anio,
            "ceros_en_medio": int((cero & (g[col_nivel] == 1)).sum()),
            "ceros_en_alto": int((cero & (g[col_nivel] == 2)).sum()),
            "pct_pequenos_en_medio": round(100 * (g.loc[peq, col_nivel] == 1).mean(), 1),
        }
        p = par[par["anio"] == anio]
        if len(p):
            pp = p["poblacion"] < UMBRAL_PEQUENO
            fila.update({
                "pct_cambian_nivel": round(100 * (p[col_nivel] != p[col_nivel + "_t"]).mean(), 1),
                "f1_persistencia": round(f1_macro(p[col_nivel], p[col_nivel + "_t"]), 3),
                "f1_persistencia_pequenos": round(f1_macro(p.loc[pp, col_nivel], p.loc[pp, col_nivel + "_t"]), 3),
                "f1_persistencia_resto": round(f1_macro(p.loc[~pp, col_nivel], p.loc[~pp, col_nivel + "_t"]), 3),
            })
        filas.append(fila)
    return pd.DataFrame(filas)


def main() -> None:
    panel = pd.read_csv(PROC / "panel_variable_objetivo.csv", dtype={"cod_mpio": str})
    panel = panel[~panel["municipio"].str.contains(r"\(ANM\)")].copy()   # unidad: municipios
    panel["cod_depto"] = panel["cod_mpio"].str[:2]

    anual, resumen = [], []
    for nombre, f in OPCIONES.items():
        panel["tasa_" + nombre] = panel.groupby("anio", group_keys=False).apply(f, include_groups=False)
        panel["nivel_" + nombre] = panel.groupby("anio")["tasa_" + nombre].transform(terciles)
        ev = evaluar(panel, "nivel_" + nombre).assign(opcion=nombre)
        anual.append(ev)
        resumen.append({
            "opcion": nombre,
            "ceros_en_medio_media": round(ev["ceros_en_medio"].mean(), 1),
            "ceros_en_alto_media": round(ev["ceros_en_alto"].mean(), 1),
            "pct_pequenos_en_medio_media": round(ev["pct_pequenos_en_medio"].mean(), 1),
            "pct_cambian_nivel_media": round(ev["pct_cambian_nivel"].mean(), 1),
            "f1_persistencia_media": round(ev["f1_persistencia"].mean(), 3),
            "f1_persistencia_2025": ev.loc[ev["anio"] == 2025, "f1_persistencia"].item(),
            "f1_persistencia_pequenos_media": round(ev["f1_persistencia_pequenos"].mean(), 3),
            "f1_persistencia_resto_media": round(ev["f1_persistencia_resto"].mean(), 3),
        })
        cortes = panel.groupby(["anio", "nivel_" + nombre])["tasa_" + nombre].agg(["min", "max", "size"]).round(2)
        cortes.to_csv(AUD / f"cortes_anuales_{nombre}.csv")

    pd.DataFrame(resumen).to_csv(AUD / "comparacion_etiquetas.csv", index=False)
    pd.concat(anual).to_csv(AUD / "comparacion_etiquetas_anual.csv", index=False)
    panel.to_csv(PROC / "panel_etiquetas_comparadas.csv", index=False)
    print(pd.DataFrame(resumen).to_string(index=False))
    print("Municipios:", panel["cod_mpio"].nunique(), "| pequeños (<10.000 hab., 2025):",
          int((panel.query("anio == 2025")["poblacion"] < UMBRAL_PEQUENO).sum()))


if __name__ == "__main__":
    main()
