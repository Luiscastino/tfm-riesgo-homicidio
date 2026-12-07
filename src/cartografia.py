"""
Cartografía municipal y estructura espacial (apartados 4.4, 5.2 y 5.5).

  1. Lee la capa municipal del Marco Geoestadístico Nacional del DANE
     (MGN2024_MPIO_POLITICO.zip, sin descomprimir) y comprueba que todos los
     municipios del panel tienen geometría.
  2. Construye la matriz de vecindad por contigüidad de tipo reina. Los
     municipios sin vecinos (islas) se enlazan con su vecino más cercano.
  3. Asigna a cada departamento su región (agrupación para la validación espacial).
  4. Guarda una versión simplificada de los polígonos para el tablero.

Uso (desde la raíz del repositorio):  python src/cartografia.py
Salidas: procesados/municipios.geojson, procesados/vecinos.csv,
         procesados/area_municipios.csv, auditoria/cartografia_control.csv
"""
import zipfile

import geopandas as gpd
import pandas as pd
from libpysal.weights import KNN, Queen, attach_islands

from config import AUD, DATOS, PROC

ARCHIVO_MGN = DATOS / "MGN2024_MPIO_POLITICO.zip"

# Regiones de los pactos territoriales de las Bases del Plan Nacional de Desarrollo
# 2018-2022 (DNP, 2019), usadas como bloques de la validación espacial. Para evitar
# bloques muy pequeños, Seaflower (San Andrés) se une al Caribe y Amazonía se une a
# Llanos-Orinoquía, con lo que quedan seis bloques.
REGIONES = {
    "Caribe e Insular": ["08", "13", "20", "23", "44", "47", "70", "88"],
    "Pacífico": ["19", "27", "52", "76"],
    "Eje Cafetero y Antioquia": ["05", "17", "63", "66"],
    "Central": ["11", "15", "25", "41", "73"],
    "Santanderes": ["54", "68"],
    "Llanos-Orinoquía y Amazonía": ["50", "81", "85", "99", "18", "86", "91", "94", "95", "97"],
}


def leer_mgn() -> gpd.GeoDataFrame:
    with zipfile.ZipFile(ARCHIVO_MGN) as z:
        shp = [n for n in z.namelist() if n.lower().endswith(".shp")]
    if len(shp) != 1:
        raise ValueError(f"Se esperaba un .shp en {ARCHIVO_MGN.name}: {shp}")
    gdf = gpd.read_file(f"zip://{ARCHIVO_MGN}!{shp[0]}")
    # Columna con el código DIVIPOLA de 5 dígitos (el nombre varía entre versiones del MGN)
    columnas = {c.upper(): c for c in gdf.columns}
    for c in ("MPIO_CDPMP", "MPIO_CCNCT", "COD_MPIO"):
        if c in columnas:
            gdf["cod_mpio"] = gdf[columnas[c]].astype(str).str.zfill(5)
            break
    else:
        raise KeyError(f"No se encontró la columna de código municipal: {list(gdf.columns)}")
    return gdf[["cod_mpio", "geometry"]].to_crs(9377)  # MAGNA-SIRGAS / Origen-Nacional (metros)


def region_de(cod_depto: str) -> str:
    for r, deptos in REGIONES.items():
        if cod_depto in deptos:
            return r
    raise KeyError(cod_depto)


def main() -> None:
    panel = pd.read_csv(PROC / "panel_variable_objetivo.csv", dtype={"cod_mpio": str})
    mpios = panel.drop_duplicates("cod_mpio")[["cod_mpio", "municipio", "departamento"]]
    gdf = leer_mgn()
    gdf = gdf.dissolve("cod_mpio", as_index=False)  # por si un municipio tiene varias partes
    gdf = mpios.merge(gdf, on="cod_mpio", how="left")
    sin_geo = gdf[gdf["geometry"].isna()]
    gdf = gpd.GeoDataFrame(gdf[gdf["geometry"].notna()], geometry="geometry", crs=9377)
    gdf["area_km2"] = gdf.area / 1e6

    w = Queen.from_dataframe(gdf, ids=gdf["cod_mpio"].tolist(), use_index=False)
    islas = list(w.islands)
    if islas:
        w = attach_islands(w, KNN.from_dataframe(gdf.set_geometry(gdf.centroid), k=1,
                                                ids=gdf["cod_mpio"].tolist(), use_index=False))
    vecinos = pd.DataFrame([(i, j) for i, js in w.neighbors.items() for j in js],
                           columns=["cod_mpio", "cod_vecino"])
    vecinos.to_csv(PROC / "vecinos.csv", index=False)

    reg = gdf[["cod_mpio", "area_km2"]].assign(region=lambda d: d["cod_mpio"].str[:2].map(region_de))
    reg[["cod_mpio", "area_km2"]].to_csv(PROC / "area_municipios.csv", index=False)

    salida = gdf[["cod_mpio", "municipio", "departamento", "geometry"]].copy()
    salida["geometry"] = salida.simplify(500)  # tolerancia de 500 m, suficiente para el mapa nacional
    salida.to_crs(4326).to_file(PROC / "municipios.geojson", driver="GeoJSON")

    control = {
        "municipios_panel": len(mpios),
        "municipios_sin_geometria": len(sin_geo),
        "codigos_sin_geometria": ";".join(sin_geo["cod_mpio"]),
        "islas_enlazadas_por_vecino_mas_cercano": ";".join(islas),
        "vecinos_media": round(vecinos.groupby("cod_mpio").size().mean(), 2),
        "vecinos_min": int(vecinos.groupby("cod_mpio").size().min()),
        "vecinos_max": int(vecinos.groupby("cod_mpio").size().max()),
    }
    control.update({f"municipios_region_{r}": int((reg["region"] == r).sum()) for r in REGIONES})
    pd.DataFrame(control.items(), columns=["control", "valor"]).to_csv(AUD / "cartografia_control.csv", index=False)
    print(pd.DataFrame(control.items(), columns=["control", "valor"]).to_string(index=False))


def moran_tasa() -> pd.DataFrame:
    """Índice de Moran global de la tasa suavizada de homicidios por año (contigüidad reina, 999 permutaciones)."""
    import numpy as np
    from esda.moran import Moran
    from libpysal.weights import W
    from config import SEMILLA
    panel = pd.read_csv(PROC / "panel_variable_objetivo.csv", dtype={"cod_mpio": str})
    vec = pd.read_csv(PROC / "vecinos.csv", dtype=str)
    filas = []
    for anio, g in panel.dropna(subset=["tasa_eb"]).groupby("anio"):
        ids = sorted(set(g["cod_mpio"]) & set(vec["cod_mpio"]))
        v = vec[vec["cod_mpio"].isin(ids) & vec["cod_vecino"].isin(ids)]
        vec_dict = v.groupby("cod_mpio")["cod_vecino"].apply(list).reindex(ids)
        w = W({k: (x if isinstance(x, list) else []) for k, x in vec_dict.items()}, ids=ids, silence_warnings=True)
        w.transform = "r"
        np.random.seed(SEMILLA)  # permutaciones reproducibles
        m = Moran(g.set_index("cod_mpio").loc[ids, "tasa_eb"].values, w, permutations=999)
        filas.append({"anio": anio, "municipios": len(ids), "moran_I": round(m.I, 3), "p_valor": m.p_sim})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    main()
    moran_tasa().to_csv(AUD / "moran_tasa_homicidio.csv", index=False)
