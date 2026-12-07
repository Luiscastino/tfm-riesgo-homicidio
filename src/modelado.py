"""
Módulo supervisado: entrenamiento, selección y evaluación (apartados 5.5, 5.7 y 6.1; OE4).

Tarea: con los predictores del año t, clasificar el nivel de riesgo (bajo, medio, alto)
del año t+1. Modelos:
  - persistencia: nivel(t+1) = nivel(t)                                  (referencia 1)
  - referencia_logistica: logística multinomial con la tasa suavizada de
    t y t-1 como únicos predictores, sin ajuste de hiperparámetros       (referencia 2)
  - logistica_l1, random_forest, xgboost: modelos completos con todos los predictores.

Protocolo común a los modelos completos: mismas particiones, mismos predictores,
imputación por la mediana y escalado ajustados solo con el entrenamiento (Pipeline),
búsqueda de hiperparámetros con Optuna (TPE, 40 ensayos por modelo, semilla fija) que
maximiza el F1 macro medio de la validación temporal con ventana expansiva.

Regla de selección (fijada antes de ver la prueba): el modelo y sus hiperparámetros se
eligen por el F1 macro medio en los años de validación 2022-2024. La prueba de 2025 se
calcula una sola vez, con los hiperparámetros ya fijados; se informa para todos los
modelos por transparencia, pero no interviene en la elección.

Análisis adicionales del modelo elegido: validación espacial por regiones, sensibilidad
al año 2020, métricas por subgrupo (municipios pequeños, región, tipología), municipios
que cambian de nivel, matriz de confusión e índice de Moran de los residuos.

Uso:  python src/modelado.py
Salidas: auditoria/modelado_*.csv, modelos/*.joblib, procesados/predicciones_*.csv
"""
import json
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import ANIO_PRUEBA, ANIOS_VALIDACION, AUD, MODELOS, PROC, SEMILLA, UMBRAL_PEQUENO

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_ENSAYOS = int(__import__("os").environ.get("TFM_ENSAYOS", 40))
COMPLETOS = ("logistica_l1", "random_forest", "xgboost")
REFERENCIA = ["tasa_eb", "tasa_eb_t1"]


# ---------------------------------------------------------------------------
# Datos y particiones
# ---------------------------------------------------------------------------
def cargar() -> tuple[pd.DataFrame, list[str]]:
    p = pd.read_parquet(PROC / "panel_modelado.parquet")
    pred = pd.read_csv(PROC / "predictores.csv")["variable"].tolist()
    if (PROC / "tipologias.csv").exists():
        p = p.merge(pd.read_csv(PROC / "tipologias.csv", dtype={"cod_mpio": str})[["cod_mpio", "tipologia"]],
                    on="cod_mpio", how="left")
    return p, pred


def particion(p: pd.DataFrame, anio_obj: int, excluir_t=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entrenamiento: pares con objetivo < anio_obj. Evaluación: par t = anio_obj - 1."""
    d = p[p["nivel_t1"].notna()]
    tr = d[(d["anio"] + 1 < anio_obj) & ~d["anio"].isin(excluir_t)]
    te = d[d["anio"] + 1 == anio_obj]
    return tr, te


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def construir(nombre: str, hp: dict | None = None):
    hp = hp or {}
    imp = ("imputar", SimpleImputer(strategy="median"))
    if nombre == "referencia_logistica":
        return Pipeline([imp, ("escalar", StandardScaler()), ("modelo", LogisticRegression(max_iter=2000))])
    if nombre == "logistica_l1":
        return Pipeline([imp, ("escalar", StandardScaler()),
                         ("modelo", LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=5000,
                                                       C=hp.get("C", 1.0), random_state=SEMILLA))])
    if nombre == "random_forest":
        return Pipeline([imp, ("modelo", RandomForestClassifier(random_state=SEMILLA, n_jobs=-1, **hp))])
    if nombre == "xgboost":
        return Pipeline([imp, ("modelo", XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                                                       tree_method="hist", random_state=SEMILLA, n_jobs=2, **hp))])
    raise KeyError(nombre)


def espacio(nombre: str, trial: optuna.Trial) -> dict:
    if nombre == "logistica_l1":
        return {"C": trial.suggest_float("C", 1e-3, 10, log=True)}
    if nombre == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5])}
    if nombre == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    raise KeyError(nombre)


def predecir(nombre: str, tr: pd.DataFrame, te: pd.DataFrame, pred: list[str], hp=None):
    """Devuelve (clase predicha, probabilidades) para te."""
    if nombre == "persistencia":
        y = te["nivel"].to_numpy().astype(int)
        return y, np.eye(3)[y]
    cols = REFERENCIA if nombre == "referencia_logistica" else pred
    m = construir(nombre, hp).fit(tr[cols], tr["nivel_t1"].astype(int))
    pr = m.predict_proba(te[cols])
    return pr.argmax(1), pr


# ---------------------------------------------------------------------------
# Métricas (la etiqueta es ordinal: kappa ponderado y errores de dos niveles)
# ---------------------------------------------------------------------------
def metricas(y, yp, pr) -> dict:
    y, yp = np.asarray(y).astype(int), np.asarray(yp).astype(int)
    return {"n": len(y),
            "f1_macro": f1_score(y, yp, average="macro"),
            "exactitud_balanceada": balanced_accuracy_score(y, yp),
            "kappa_cuadratico": cohen_kappa_score(y, yp, weights="quadratic"),
            "pct_error_dos_niveles": 100 * np.mean(np.abs(y - yp) == 2),
            "ap_clase_alta": average_precision_score(y == 2, pr[:, 2]),
            "exhaustividad_alta": recall_score(y == 2, yp == 2)}


# ---------------------------------------------------------------------------
# Ajuste de hiperparámetros con validación temporal
# ---------------------------------------------------------------------------
def f1_validacion(nombre, p, pred, hp, excluir_t=()) -> list[float]:
    out = []
    for v in ANIOS_VALIDACION:
        tr, te = particion(p, v, excluir_t)
        yp, _ = predecir(nombre, tr, te, pred, hp)
        out.append(f1_score(te["nivel_t1"].astype(int), yp, average="macro"))
    return out


def ajustar(nombre, p, pred) -> dict:
    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    estudio.optimize(lambda t: np.mean(f1_validacion(nombre, p, pred, espacio(nombre, t))), n_trials=N_ENSAYOS)
    return estudio.best_params


def main() -> None:
    p, pred = cargar()
    print("Predictores:", len(pred), pred)
    # Caché de hiperparámetros: se reutilizan si los predictores no han cambiado
    ruta_hp = AUD / "modelado_hiperparametros.json"
    previos = json.loads(ruta_hp.read_text()) if ruta_hp.exists() else {}
    if previos.get("_predictores") != pred:
        previos = {}
    hps = {"persistencia": None, "referencia_logistica": None}
    for n in COMPLETOS:
        hps[n] = previos.get(n) or ajustar(n, p, pred)
        print("Hiperparámetros", n, hps[n], flush=True)
        ruta_hp.write_text(json.dumps({**hps, "_predictores": pred}, indent=2, ensure_ascii=False))

    # Validación temporal por año (con los hiperparámetros elegidos)
    filas = []
    for n in hps:
        for v in ANIOS_VALIDACION:
            tr, te = particion(p, v)
            yp, pr = predecir(n, tr, te, pred, hps[n])
            filas.append({"modelo": n, "anio_objetivo": v, **metricas(te["nivel_t1"], yp, pr)})
    val = pd.DataFrame(filas)
    val.round(4).to_csv(AUD / "modelado_validacion_por_anio.csv", index=False)
    resumen = val.groupby("modelo").agg(**{f"{m}_{s}": (m, s) for m in
                                           ("f1_macro", "exactitud_balanceada", "kappa_cuadratico",
                                            "pct_error_dos_niveles", "ap_clase_alta", "exhaustividad_alta")
                                           for s in ("mean", "std")}).reindex(list(hps))
    resumen.round(4).to_csv(AUD / "modelado_validacion_resumen.csv")
    elegido = resumen.loc[list(COMPLETOS), "f1_macro_mean"].idxmax()
    print(resumen[["f1_macro_mean", "f1_macro_std", "kappa_cuadratico_mean"]].round(3).to_string())
    print("Modelo elegido por validación:", elegido, flush=True)

    # Prueba final 2025 (una sola evaluación por modelo, hiperparámetros fijados)
    tr, te = particion(p, ANIO_PRUEBA)
    meta = ["cod_mpio", "municipio", "departamento", "region", "tipologia", "poblacion", "nivel", "nivel_t1"]
    filas, preds_prueba = [], te[[c for c in meta if c in te]].copy()
    for n in hps:
        yp, pr = predecir(n, tr, te, pred, hps[n])
        filas.append({"modelo": n, **metricas(te["nivel_t1"], yp, pr)})
        preds_prueba[f"pred_{n}"] = yp
        if n == elegido:
            for k in range(3):
                preds_prueba[f"prob_{k}"] = pr[:, k]
    prueba = pd.DataFrame(filas).set_index("modelo")
    prueba.round(4).to_csv(AUD / "modelado_prueba_2025.csv")
    preds_prueba.to_csv(PROC / "predicciones_prueba_2025.csv", index=False)
    print(prueba[["f1_macro", "kappa_cuadratico", "pct_error_dos_niveles", "ap_clase_alta"]].round(3).to_string())

    y, yp = te["nivel_t1"].astype(int), preds_prueba[f"pred_{elegido}"]
    pd.DataFrame(confusion_matrix(y, yp), index=["real_bajo", "real_medio", "real_alto"],
                 columns=["pred_bajo", "pred_medio", "pred_alto"]).to_csv(AUD / "modelado_confusion_2025.csv")

    # Municipios que cambian de nivel entre 2024 y 2025
    cambia = te["nivel"].astype(int) != y
    pd.DataFrame([{"municipios": len(te), "cambian_nivel": int(cambia.sum()),
                   "pct_cambian": round(100 * cambia.mean(), 1),
                   "aciertos_modelo_en_cambios": int((yp[cambia] == y[cambia]).sum()),
                   "pct_aciertos_modelo_en_cambios": round(100 * (yp[cambia] == y[cambia]).mean(), 1),
                   "aciertos_persistencia_en_cambios": 0,
                   "pct_aciertos_modelo_sin_cambio": round(100 * (yp[~cambia] == y[~cambia]).mean(), 1)}]
                 ).to_csv(AUD / "modelado_cambios_2025.csv", index=False)

    # Subgrupos (prueba 2025): diferencias superiores a 10 puntos respecto del global
    glob = metricas(y, yp, preds_prueba[["prob_0", "prob_1", "prob_2"]].to_numpy())
    sub = []
    grupos = {"tamano": np.where(te["poblacion"] < UMBRAL_PEQUENO, "Menos de 10.000 hab.", "10.000 hab. o más"),
              "region": te["region"].to_numpy()}
    if "tipologia" in te:
        grupos["tipologia"] = te["tipologia"].fillna(0).astype(int).astype(str).to_numpy()
    for dim, g in grupos.items():
        for val_g in sorted(pd.unique(g)):
            m = g == val_g
            pr_g = preds_prueba.loc[m, ["prob_0", "prob_1", "prob_2"]].to_numpy()
            mt = metricas(y[m], yp[m], pr_g)
            mtp = metricas(y[m], te.loc[m, "nivel"], np.eye(3)[te.loc[m, "nivel"].astype(int)])
            sub.append({"dimension": dim, "grupo": val_g, "n": int(m.sum()),
                        "f1_macro": mt["f1_macro"], "exhaustividad_alta": mt["exhaustividad_alta"],
                        "f1_persistencia": mtp["f1_macro"],
                        "dif_f1_pp": 100 * (mt["f1_macro"] - glob["f1_macro"]),
                        "dif_exh_alta_pp": 100 * (mt["exhaustividad_alta"] - glob["exhaustividad_alta"])})
    sub = pd.DataFrame(sub)
    sub["alerta_10pp"] = (sub["dif_f1_pp"].abs() > 10) | (sub["dif_exh_alta_pp"].abs() > 10)
    sub.round(4).to_csv(AUD / "modelado_subgrupos_2025.csv", index=False)

    # Validación espacial por regiones (hiperparámetros de la validación temporal)
    esp = []
    for n in ("referencia_logistica",) + COMPLETOS:
        for v in ANIOS_VALIDACION + (ANIO_PRUEBA,):
            tr, te_v = particion(p, v)
            yp_all = np.empty(len(te_v), dtype=int)
            pr_all = np.empty((len(te_v), 3))
            for r in sorted(te_v["region"].unique()):
                m = (te_v["region"] == r).to_numpy()
                yp_r, pr_r = predecir(n, tr[tr["region"] != r], te_v[m], pred, hps[n])
                yp_all[m], pr_all[m] = yp_r, pr_r
            esp.append({"modelo": n, "anio_objetivo": v, "conjunto": "prueba" if v == ANIO_PRUEBA else "validacion",
                        **metricas(te_v["nivel_t1"], yp_all, pr_all)})
    pd.DataFrame(esp).round(4).to_csv(AUD / "modelado_validacion_espacial.csv", index=False)

    # Sensibilidad al año 2020: excluir del entrenamiento los pares 2019->2020 y 2020->2021
    s20 = []
    for n in ("persistencia", "referencia_logistica") + COMPLETOS:
        base_f1 = f1_validacion(n, p, pred, hps[n])
        sin20 = f1_validacion(n, p, pred, hps[n], excluir_t=(2019, 2020))
        s20.append({"modelo": n, "f1_macro_medio_con_2020": np.mean(base_f1),
                    "f1_macro_medio_sin_pares_2020": np.mean(sin20),
                    "diferencia": np.mean(sin20) - np.mean(base_f1)})
    pd.DataFrame(s20).round(4).to_csv(AUD / "modelado_sensibilidad_2020.csv", index=False)

    # Índice de Moran de los residuos ordinales (prueba 2025)
    if (PROC / "vecinos.csv").exists():
        from esda.moran import Moran
        from libpysal.weights import W
        vec = pd.read_csv(PROC / "vecinos.csv", dtype=str)
        ids = te["cod_mpio"].tolist()
        vec = vec[vec["cod_mpio"].isin(ids) & vec["cod_vecino"].isin(ids)]
        nb = vec.groupby("cod_mpio")["cod_vecino"].apply(list).to_dict()
        w = W({i: nb.get(i, []) for i in ids}, silence_warnings=True)
        w.transform = "r"
        esperado = preds_prueba[["prob_0", "prob_1", "prob_2"]].to_numpy() @ np.arange(3)
        res = y.to_numpy() - esperado
        np.random.seed(SEMILLA)  # permutaciones reproducibles
        mo = Moran(res, w, permutations=999)
        pd.DataFrame([{"moran_I_residuos": mo.I, "p_valor": mo.p_sim, "esperado": mo.EI}]).round(4).to_csv(
            AUD / "modelado_moran_residuos_2025.csv", index=False)

    # Modelos finales: de prueba (hasta 2024) y operativo (todos los pares, predice 2026)
    cols = pred
    tr, _ = particion(p, ANIO_PRUEBA)
    joblib.dump({"modelo": construir(elegido, hps[elegido]).fit(tr[cols], tr["nivel_t1"].astype(int)),
                 "predictores": cols, "nombre": elegido, "hiperparametros": hps[elegido], "entrenado_hasta_objetivo": 2024},
                MODELOS / "modelo_prueba.joblib")
    d = p[p["nivel_t1"].notna()]
    op = construir(elegido, hps[elegido]).fit(d[cols], d["nivel_t1"].astype(int))
    joblib.dump({"modelo": op, "predictores": cols, "nombre": elegido, "hiperparametros": hps[elegido],
                 "entrenado_hasta_objetivo": 2025}, MODELOS / "modelo_operativo.joblib")
    x26 = p[p["anio"] == 2025].copy()
    pr26 = op.predict_proba(x26[cols])
    x26 = x26[[c for c in meta[:-1] + ["tasa_eb"] if c in x26]].assign(
        nivel_previsto_2026=pr26.argmax(1), prob_bajo=pr26[:, 0], prob_medio=pr26[:, 1], prob_alto=pr26[:, 2])
    x26.to_csv(PROC / "predicciones_2026.csv", index=False)
    print("Listo. Elegido:", elegido)


if __name__ == "__main__":
    main()
