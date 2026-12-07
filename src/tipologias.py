"""
Módulo no supervisado: tipologías territoriales (apartado 5.6; objetivo OE3).

Variables: todos los predictores estructurales del panel (sin variables de criminalidad),
con su valor del año de referencia 2018 (año del censo que da origen al IPM y al NBI). Se estandarizan con media 0 y
desviación 1. La tipología NO se usa como predictor del modelo supervisado: se emplea
solo para caracterizar los territorios, analizar sesgos y en el tablero, con lo que no
puede introducir información de los años de prueba.

Algoritmos: K-Means (50 inicializaciones) y agrupamiento jerárquico de Ward, con 3 a 8 grupos.

Regla de decisión (fijada antes de ver los resultados):
  1. Se descartan las soluciones con algún grupo de menos de 30 municipios.
  2. Se elige la de mayor coeficiente de silueta.
  3. Si otra solución está a menos de 0,01 de silueta, se desempata con el menor
     Davies-Bouldin y, si persiste, con el mayor Caliński-Harabasz.
  4. Los perfiles deben ser interpretables (se comprueba en la tabla de perfiles).
DBSCAN y el mapa LISA quedan como extensión (Tabla 7).

Coherencia espacial: índice de Moran global de la pertenencia a cada grupo (variable
binaria) con la matriz de contigüidad, 999 permutaciones.

Uso:  python src/tipologias.py
Salidas: auditoria/tipologias_indices.csv, auditoria/tipologias_perfiles.csv,
         auditoria/tipologias_moran.csv, procesados/tipologias.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import AUD, PROC, SEMILLA, etiqueta, etiqueta_original, valor_original

K_RANGO = range(3, 9)
MIN_TAMANO = 30
TOL_SILUETA = 0.01

# Variables estructurales: todos los predictores del panel salvo los de criminalidad
# (homicidio, rezago espacial y tasas de otros delitos)
CRIMINALIDAD = {"tasa_eb", "tasa_eb_t1", "rezago_espacial", "tasa_hurto_personas", "tasa_violencia_interpersonal",
                "tasa_violencia_intrafamiliar", "tasa_delitos_sexuales"}


def datos_2018() -> tuple[pd.DataFrame, list[str]]:
    """Valores del año de referencia 2018 de cada variable estructural.

    Una variable con rezago de publicación r figura en el panel con su valor de referencia
    2018 en el año t = 2018 + r, de donde se toma.
    """
    p = pd.read_parquet(PROC / "panel_modelado.parquet")
    pred = pd.read_csv(PROC / "predictores.csv")["variable"].tolist()
    rezago = pd.read_csv(AUD / "auditoria_variables.csv").set_index("variable")["rezago_publicacion"]
    cols = [c for c in pred if c not in CRIMINALIDAD]
    d = p[p["anio"] == 2018][["cod_mpio", "municipio", "departamento"]].copy()
    for c in cols:
        ref = p[p["anio"] == 2018 + int(rezago[c])].set_index("cod_mpio")[c]
        d[c] = d["cod_mpio"].map(ref)
    return d, cols


def evaluar(X: np.ndarray) -> tuple[pd.DataFrame, dict]:
    filas, etiquetas = [], {}
    for k in K_RANGO:
        for alg, modelo in (("K-Means", KMeans(n_clusters=k, n_init=50, random_state=SEMILLA)),
                            ("Ward", AgglomerativeClustering(n_clusters=k, linkage="ward"))):
            et = modelo.fit_predict(X)
            etiquetas[(alg, k)] = et
            filas.append({"algoritmo": alg, "k": k,
                          "silueta": silhouette_score(X, et),
                          "davies_bouldin": davies_bouldin_score(X, et),
                          "calinski_harabasz": calinski_harabasz_score(X, et),
                          "tamano_min": int(np.bincount(et).min())})
    return pd.DataFrame(filas), etiquetas


def elegir(ind: pd.DataFrame) -> pd.Series:
    v = ind[ind["tamano_min"] >= MIN_TAMANO]
    mejor = v["silueta"].max()
    cand = v[v["silueta"] >= mejor - TOL_SILUETA].sort_values(["davies_bouldin", "calinski_harabasz"], ascending=[True, False])
    return cand.iloc[0]


def moran_grupos(tip: pd.DataFrame) -> pd.DataFrame:
    from esda.moran import Moran
    from libpysal.weights import W
    vec = pd.read_csv(PROC / "vecinos.csv", dtype=str)
    ids = tip["cod_mpio"].tolist()
    vec = vec[vec["cod_mpio"].isin(ids) & vec["cod_vecino"].isin(ids)]
    w = W(vec.groupby("cod_mpio")["cod_vecino"].apply(list).reindex(ids).apply(lambda x: x if isinstance(x, list) else []).to_dict(),
          ids=ids, silence_warnings=True)
    w.transform = "r"
    filas = []
    for g in sorted(tip["tipologia"].unique()):
        y = (tip.set_index("cod_mpio").loc[ids, "tipologia"] == g).astype(float).values
        np.random.seed(SEMILLA)  # permutaciones reproducibles
        m = Moran(y, w, permutations=999)
        filas.append({"tipologia": g, "moran_I": round(m.I, 3), "p_valor": m.p_sim, "esperado": round(m.EI, 4)})
    return pd.DataFrame(filas)


def main() -> None:
    np.random.seed(SEMILLA)
    d, cols = datos_2018()
    faltan = d[cols].isna().any(axis=1)
    X = StandardScaler().fit_transform(d.loc[~faltan, cols])
    ind, etiquetas = evaluar(X)
    ind.round(4).to_csv(AUD / "tipologias_indices.csv", index=False)
    elegida = elegir(ind)
    et = etiquetas[(elegida["algoritmo"], int(elegida["k"]))]

    tip = d.loc[~faltan, ["cod_mpio", "municipio", "departamento"]].copy()
    # Numeración de grupos por tasa media de homicidio creciente (1 = menor)
    panel = pd.read_parquet(PROC / "panel_modelado.parquet")
    hom = panel.groupby("cod_mpio").agg(tasa_media=("tasa_eb", "mean"),
                                        pct_alto=("nivel", lambda s: 100 * (s == 2).mean()))
    tip["grupo"] = et
    orden = tip.join(hom, on="cod_mpio").groupby("grupo")["tasa_media"].mean().sort_values().index
    tip["tipologia"] = tip["grupo"].map({g: i + 1 for i, g in enumerate(orden)})
    tip = tip.drop(columns="grupo")
    tip.to_csv(PROC / "tipologias.csv", index=False)

    perf = d.loc[~faltan].assign(tipologia=tip["tipologia"].values).join(hom, on="cod_mpio")
    perfiles = perf.groupby("tipologia").agg(municipios=("cod_mpio", "size"),
                                             **{c: (c, "mean") for c in cols},
                                             tasa_homicidio_media=("tasa_media", "mean"),
                                             pct_anios_riesgo_alto=("pct_alto", "mean")).round(2)
    perfiles.to_csv(AUD / "tipologias_perfiles.csv")
    # Perfiles en escala original para la memoria y el tablero (medianas, más robustas)
    orig = perf.copy()
    for c in cols:
        orig[c] = valor_original(c, orig[c])
    nombres = {c: etiqueta_original(c) for c in cols}
    pres = orig.groupby("tipologia").agg(Municipios=("cod_mpio", "size"),
                                         **{nombres[c]: (c, "median") for c in cols},
                                         **{"Tasa media de homicidios 2018-2025": ("tasa_media", "mean"),
                                            "% de años en riesgo alto": ("pct_alto", "mean")})
    pres = pres.round(1).reset_index().rename(columns={"tipologia": "Tipología"})
    pres.to_csv(AUD / "tipologias_perfiles_presentacion.csv", index=False)
    if (PROC / "vecinos.csv").exists():
        moran_grupos(tip).to_csv(AUD / "tipologias_moran.csv", index=False)

    print("Variables:", cols, "| municipios:", len(tip), "| sin dato:", int(faltan.sum()))
    print(ind.round(3).to_string(index=False))
    print("Elegida:", elegida.to_dict())
    print(perfiles.T.to_string())


if __name__ == "__main__":
    main()
