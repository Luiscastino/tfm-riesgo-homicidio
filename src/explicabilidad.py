"""
Explicabilidad del modelo elegido con valores SHAP (apartados 5.7 y 6.2; OE4).

  1. Global: importancia media |SHAP| por variable para la clase «riesgo alto» en la
     prueba de 2025 y gráfico de resumen (beeswarm).
  2. Local: descomposición de dos casos de la prueba de 2025: el municipio de riesgo alto
     mejor clasificado (mayor probabilidad) y el error más grave (dos niveles) con mayor
     confianza.
  3. Estabilidad: correlación de Spearman entre los vectores de importancia de cada año de
     validación (2022-2024) y de la prueba (2025), y coincidencia de las cinco primeras.
  4. Operativo: valores SHAP de las predicciones de 2026 para el tablero.

Las explicaciones describen el comportamiento del modelo y no tienen interpretación causal.

Uso:  python src/explicabilidad.py      (requiere modelado.py)
Salidas: auditoria/shap_*.csv, figuras/shap_*.png, modelos/shap_2026.parquet
"""
import json
from itertools import combinations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from config import ANIO_PRUEBA, ANIOS_VALIDACION, AUD, FIGURAS, MODELOS, PROC, etiqueta, etiqueta_original, valor_original
from modelado import cargar, construir, particion

ALTA = 2


def explicar(pipe, X: pd.DataFrame, fondo: pd.DataFrame) -> np.ndarray:
    """Valores SHAP (n, variables, clases) en la escala del margen del modelo."""
    pasos = pipe.named_steps
    Xi = pd.DataFrame(pasos["imputar"].transform(X), columns=X.columns, index=X.index)
    modelo = pasos["modelo"]
    if "escalar" in pasos:  # modelo lineal: explicación sobre variables estandarizadas
        Fi = pasos["escalar"].transform(pasos["imputar"].transform(fondo))
        Xs = pasos["escalar"].transform(Xi)
        sv = shap.LinearExplainer(modelo, Fi).shap_values(Xs)
    else:
        sv = shap.TreeExplainer(modelo).shap_values(Xi)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == 3 and sv.shape[-1] != 3:   # formato (clases, n, variables)
        sv = np.transpose(sv, (1, 2, 0))
    return sv


def traducir_ejes(eje_x: str) -> None:
    """Sustituye los rótulos en inglés que generan los gráficos de SHAP."""
    fig = plt.gcf()
    for ax in fig.axes:
        if ax.get_xlabel():
            ax.set_xlabel(eje_x)
        if ax.get_ylabel() == "Feature value":
            ax.set_ylabel("Valor de la variable")
            ax.set_yticklabels(["Bajo", "Alto"])


def importancia(sv: np.ndarray, cols: list[str]) -> pd.Series:
    return pd.Series(np.abs(sv[:, :, ALTA]).mean(0), index=cols).sort_values(ascending=False)


def main() -> None:
    p, pred = cargar()
    hps = json.loads((AUD / "modelado_hiperparametros.json").read_text())
    mp = joblib.load(MODELOS / "modelo_prueba.joblib")
    nombre, cols = mp["nombre"], mp["predictores"]
    tr, te = particion(p, ANIO_PRUEBA)
    sv = explicar(mp["modelo"], te[cols], tr[cols].sample(min(500, len(tr)), random_state=0))

    # 1. Global
    imp = importancia(sv, cols)
    imp_tab = pd.DataFrame({"variable": imp.index, "etiqueta": [etiqueta(v) for v in imp.index],
                            "media_abs_shap_alto": imp.values,
                            "media_abs_shap_todas_clases": [np.abs(sv[:, cols.index(v), :]).mean() for v in imp.index]})
    # Dirección: correlación entre el valor de la variable y su contribución a «alto»
    imp_tab["direccion"] = [np.sign(spearmanr(te[v], sv[:, cols.index(v), ALTA], nan_policy="omit")[0]) for v in imp.index]
    imp_tab.round(4).to_csv(AUD / "shap_importancia_global_2025.csv", index=False)

    expl = shap.Explanation(values=sv[:, :, ALTA], data=te[cols].to_numpy(), feature_names=[etiqueta(c) for c in cols])
    plt.figure()
    shap.plots.beeswarm(expl, max_display=len(cols) + 1, show=False)  # todas las variables
    traducir_ejes("Valor SHAP (contribución al margen del modelo para «riesgo alto»)")
    plt.title("Contribución SHAP a la clase «riesgo alto» (prueba 2025)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURAS / "shap_resumen_alto_2025.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    # 2. Casos locales
    pr = mp["modelo"].predict_proba(te[cols])
    yp, y = pr.argmax(1), te["nivel_t1"].astype(int).to_numpy()
    acierto = np.where((y == ALTA) & (yp == ALTA))[0]
    error = np.where(np.abs(y - yp) == 2)[0]
    casos = {"acierto_alto": acierto[pr[acierto, ALTA].argmax()] if len(acierto) else None,
             "error_dos_niveles": error[pr[error, yp[error]].argmax()] if len(error) else None}
    filas = []
    for tipo, i in casos.items():
        if i is None:
            continue
        clase = ALTA if tipo == "acierto_alto" else int(yp[i])
        contrib = pd.Series(sv[i, :, clase], index=cols)
        fila = te.iloc[i]
        for v in contrib.abs().sort_values(ascending=False).index:
            filas.append({"caso": tipo, "cod_mpio": fila["cod_mpio"], "municipio": fila["municipio"],
                          "departamento": fila["departamento"], "nivel_real_2025": int(y[i]), "nivel_previsto": int(yp[i]),
                          "clase_explicada": clase, "prob_clase": round(pr[i, clase], 3),
                          "variable": etiqueta_original(v), "valor": valor_original(v, fila[v]), "shap": contrib[v]})
        datos_orig = np.array([round(float(valor_original(c, te[c].iloc[i])), 1) for c in cols])
        e = shap.Explanation(values=sv[i, :, clase], base_values=0.0,
                             data=datos_orig, feature_names=[etiqueta_original(c) for c in cols])
        plt.figure()
        shap.plots.bar(e, max_display=len(cols) + 1, show=False)  # todas las variables, sin agrupar el resto
        traducir_ejes("Valor SHAP (contribución a la clase explicada)")
        plt.title(f"{fila['municipio']} ({fila['departamento']}): contribuciones a la clase "
                  f"«{['bajo', 'medio', 'alto'][clase]}»", fontsize=9)
        plt.tight_layout()
        plt.savefig(FIGURAS / f"shap_caso_{tipo}.png", dpi=200, bbox_inches="tight")
        plt.close("all")
    pd.DataFrame(filas).round(4).to_csv(AUD / "shap_casos_locales_2025.csv", index=False)

    # 3. Estabilidad entre años
    imps = {}
    for v in ANIOS_VALIDACION + (ANIO_PRUEBA,):
        tr_v, te_v = particion(p, v)
        m = construir(nombre, hps[nombre]).fit(tr_v[cols], tr_v["nivel_t1"].astype(int))
        imps[v] = importancia(explicar(m, te_v[cols], tr_v[cols].sample(min(500, len(tr_v)), random_state=0)), cols)
    est = pd.DataFrame(imps)
    est.round(4).to_csv(AUD / "shap_importancia_por_anio.csv")
    pares = []
    for a, b in combinations(est.columns, 2):
        top_a, top_b = set(est[a].nlargest(5).index), set(est[b].nlargest(5).index)
        pares.append({"anio_a": a, "anio_b": b, "spearman": spearmanr(est[a], est[b])[0],
                      "coincidencias_top5": len(top_a & top_b)})
    pd.DataFrame(pares).round(3).to_csv(AUD / "shap_estabilidad.csv", index=False)

    # 4. SHAP del modelo operativo (predicciones 2026) para el tablero
    mo = joblib.load(MODELOS / "modelo_operativo.joblib")
    d = p[p["nivel_t1"].notna()]
    x26 = p[p["anio"] == 2025]
    sv26 = explicar(mo["modelo"], x26[cols], d[cols].sample(min(500, len(d)), random_state=0))
    largo = [pd.DataFrame({"cod_mpio": x26["cod_mpio"].values, "variable": v, "clase": k,
                           "valor": x26[v].values, "shap": sv26[:, j, k]})
             for j, v in enumerate(cols) for k in range(3)]
    pd.concat(largo).to_parquet(MODELOS / "shap_2026.parquet", index=False)
    importancia(sv26, cols).rename("media_abs_shap_alto").to_csv(MODELOS / "shap_importancia_2026.csv")

    print(imp_tab.round(3).to_string(index=False))
    print(pd.DataFrame(pares).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
