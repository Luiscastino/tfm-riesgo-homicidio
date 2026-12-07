"""
Tablero interactivo del TFM (apartado 5.8; objetivo OE5).

Páginas:
  1. Mapa de riesgo        RF02, RF03, RF06
  2. Ficha del municipio   RF04, RF06, RF07, RF09
  3. Tipologías            RF03, RF04
  4. Modelo y limitaciones RF08, RF11, RNF04
Cada página muestra la versión de los datos y del modelo y las advertencias de uso.

Ejecución (desde la raíz del repositorio):  streamlit run app/app.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import AUD, MODELOS, PROC, etiqueta, etiqueta_original, valor_original  # noqa: E402

NIVEL = {0: "Bajo", 1: "Medio", 2: "Alto"}
COLOR = {"Bajo": "#4C9A6A", "Medio": "#E3B23C", "Alto": "#C8553D"}
ADVERTENCIA = ("Las estimaciones indican la **posición relativa** del municipio (tercio inferior, medio o superior "
               "de la tasa de homicidios del país) y se basan en **delitos registrados**, sujetos a subregistro. "
               "Las explicaciones describen el comportamiento del modelo y **no indican causalidad**. "
               "La herramienta es un apoyo al análisis: no sustituye la decisión de las autoridades ni debe usarse "
               "para decisiones automáticas ni para focalizar acciones policiales sobre personas.")

st.set_page_config(page_title="Riesgo de homicidio municipal", layout="wide")


def num(x, dec=1) -> str:
    """Número con coma decimal y punto de miles (formato español)."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


# ---------------------------------------------------------------------------
# Carga de artefactos (en caché: el modelo y los datos se cargan una sola vez)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar():
    pred = pd.read_csv(PROC / "predicciones_2026.csv", dtype={"cod_mpio": str})
    pred["nivel_txt"] = pred["nivel_previsto_2026"].map(NIVEL)
    pred["nivel_2025_txt"] = pred["nivel"].map(NIVEL)
    shap_df = pd.read_parquet(MODELOS / "shap_2026.parquet")
    geo = json.loads((PROC / "municipios.geojson").read_text()) if (PROC / "municipios.geojson").exists() else None
    tip = pd.read_csv(AUD / "tipologias_perfiles_presentacion.csv") if (AUD / "tipologias_perfiles_presentacion.csv").exists() \
        else pd.read_csv(AUD / "tipologias_perfiles.csv")
    panel = pd.read_parquet(PROC / "panel_modelado.parquet")
    metr = pd.read_csv(AUD / "modelado_validacion_resumen.csv", index_col=0)
    prueba = pd.read_csv(AUD / "modelado_prueba_2025.csv", index_col=0)
    imp = pd.read_csv(MODELOS / "shap_importancia_2026.csv", index_col=0).iloc[:, 0]
    return pred, shap_df, geo, tip, panel, metr, prueba, imp


@st.cache_data
def version() -> dict:
    h = hashlib.sha256((MODELOS / "modelo_operativo.joblib").read_bytes()).hexdigest()[:10]
    datos = pd.read_csv(PROC.parent / "huellas_datos.csv") if (PROC.parent / "huellas_datos.csv").exists() else None
    fecha = datos["fecha_descarga"].max() if datos is not None else "s.d."
    return {"modelo": h, "datos": fecha}


pred, shap_df, geo, tip, panel, metr, prueba, imp = cargar()
ver = version()


def pie():
    st.caption(f"Fuentes: SIEDCO (Policía Nacional), DANE, TerriData (DNP). Datos descargados: {ver['datos']}. "
               f"Versión del modelo: {ver['modelo']}. Predicción para 2026 con datos de 2025.")
    st.info(ADVERTENCIA, icon="⚠️")


def mapa(df: pd.DataFrame, columna: str, titulo: str, discreto: bool):
    if geo is None:
        st.warning("Cartografía no disponible: ejecute src/cartografia.py.")
        return
    kw = dict(color_discrete_map=COLOR, category_orders={columna: list(COLOR)}) if discreto else \
        dict(color_continuous_scale="OrRd")
    fig = px.choropleth_map(df, geojson=geo, locations="cod_mpio", featureidkey="properties.cod_mpio", color=columna,
                            hover_name="municipio", hover_data={"departamento": True, "cod_mpio": False},
                            map_style="white-bg", center={"lat": 4.6, "lon": -73.5}, zoom=4.3, opacity=0.9, **kw)
    fig.update_traces(marker_line_width=0.2, marker_line_color="white")
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=30, b=0), title=titulo, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


pagina = st.sidebar.radio("Página", ["Mapa de riesgo", "Ficha del municipio", "Tipologías", "Modelo y limitaciones"])
st.sidebar.markdown("---")
deptos = ["Todos"] + sorted(pred["departamento"].unique())
f_depto = st.sidebar.selectbox("Departamento", deptos)
f_tip = st.sidebar.selectbox("Tipología", ["Todas"] + sorted(pred["tipologia"].dropna().astype(int).unique().tolist())) \
    if "tipologia" in pred else "Todas"
datos = pred.copy()
if f_depto != "Todos":
    datos = datos[datos["departamento"] == f_depto]
if f_tip != "Todas":
    datos = datos[datos["tipologia"] == f_tip]

# ---------------------------------------------------------------------------
if pagina == "Mapa de riesgo":
    st.title("Riesgo de homicidio previsto para 2026")
    c1, c2, c3 = st.columns(3)
    for c, n in zip((c1, c2, c3), ("Alto", "Medio", "Bajo")):
        c.metric(f"Municipios en riesgo {n.lower()}", int((datos["nivel_txt"] == n).sum()))
    indicador = st.selectbox("Indicador del mapa", ["Nivel de riesgo previsto 2026", "Probabilidad de riesgo alto",
                                                    "Nivel observado 2025"] +
                             [etiqueta_original(v) for v in pd.read_csv(PROC / "predictores.csv")["variable"]])
    if indicador == "Nivel de riesgo previsto 2026":
        mapa(datos, "nivel_txt", indicador, True)
    elif indicador == "Nivel observado 2025":
        mapa(datos, "nivel_2025_txt", indicador, True)
    elif indicador == "Probabilidad de riesgo alto":
        mapa(datos, "prob_alto", indicador, False)
    else:
        var = {etiqueta_original(v): v for v in pd.read_csv(PROC / "predictores.csv")["variable"]}[indicador]
        v25 = panel[panel["anio"] == 2025][["cod_mpio", var]].copy()
        v25[var] = valor_original(var, v25[var])
        mapa(datos.merge(v25, on="cod_mpio"), var, f"{indicador} (2025)", False)
    st.subheader("Municipios con riesgo alto previsto")
    tabla = datos[datos["nivel_txt"] == "Alto"].sort_values("prob_alto", ascending=False)[
        ["municipio", "departamento", "prob_alto", "nivel_2025_txt", "tasa_eb"]]
    vista = tabla.rename(columns={"municipio": "Municipio", "departamento": "Departamento",
                                  "prob_alto": "Probabilidad de riesgo alto", "nivel_2025_txt": "Nivel 2025",
                                  "tasa_eb": "Tasa suavizada 2025"}).copy()
    vista["Probabilidad de riesgo alto"] = [num(100 * x, 0) + " %" for x in vista["Probabilidad de riesgo alto"]]
    vista["Tasa suavizada 2025"] = [num(x, 1) for x in vista["Tasa suavizada 2025"]]
    st.dataframe(vista, hide_index=True, use_container_width=True)
    st.download_button("Descargar CSV", tabla.to_csv(index=False).encode("utf-8"), "riesgo_alto_2026.csv")
    pie()

# ---------------------------------------------------------------------------
elif pagina == "Ficha del municipio":
    st.title("Ficha del municipio")
    opciones = datos.sort_values(["departamento", "municipio"])
    etiquetas = (opciones["municipio"] + " (" + opciones["departamento"] + ")").tolist()
    elegido = st.selectbox("Municipio", etiquetas)
    fila = opciones.iloc[etiquetas.index(elegido)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Riesgo previsto 2026", fila["nivel_txt"])
    c2.metric("Probabilidad de ese nivel", f"{fila[['prob_bajo', 'prob_medio', 'prob_alto']].max():.0%}")
    c3.metric("Nivel observado 2025", fila["nivel_2025_txt"])
    c4.metric("Tipología", int(fila["tipologia"]) if pd.notna(fila.get("tipologia")) else "s.d.")
    probs = pd.DataFrame({"Nivel": ["Bajo", "Medio", "Alto"],
                          "Probabilidad": [fila["prob_bajo"], fila["prob_medio"], fila["prob_alto"]]})
    fig = px.bar(probs, x="Nivel", y="Probabilidad", color="Nivel", color_discrete_map=COLOR, text_auto=".0%",
                 title="Probabilidad de cada nivel de riesgo en 2026")
    fig.update_layout(showlegend=False, height=300, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("¿Qué variables influyen en la estimación de riesgo alto?")
    s = shap_df[(shap_df["cod_mpio"] == fila["cod_mpio"]) & (shap_df["clase"] == 2)].copy()
    s["Variable"] = s["variable"].map(etiqueta_original)
    s["valor"] = [valor_original(v, x) for v, x in zip(s["variable"], s["valor"])]
    umbral = 0.001  # contribuciones menores se consideran nulas
    sube = s[s["shap"] > umbral].nlargest(3, "shap")
    baja = s[s["shap"] < -umbral].nsmallest(3, "shap")

    def tabla_factores(d):
        return pd.DataFrame({"Variable": d["Variable"], "Valor": [num(v, 1) for v in d["valor"]],
                             "Contribución": [("+" if x > 0 else "−") + num(abs(x), 3) for x in d["shap"]]})

    a, b = st.columns(2)
    a.markdown("**Factores que más elevan el riesgo estimado**")
    if len(sube):
        a.dataframe(tabla_factores(sube), hide_index=True, use_container_width=True)
    else:
        a.write("Ninguna variable eleva de forma apreciable la probabilidad de riesgo alto.")
    b.markdown("**Factores que más reducen el riesgo estimado**")
    if len(baja):
        b.dataframe(tabla_factores(baja), hide_index=True, use_container_width=True)
    else:
        b.write("Ninguna variable reduce de forma apreciable la probabilidad de riesgo alto.")
    st.caption("Contribuciones SHAP a la clase «riesgo alto»: describen cómo usa el modelo cada variable y no "
               "implican que modificarla cambie el riesgo real (no hay interpretación causal).")
    st.subheader("Comparación con su tipología")
    if pd.notna(fila.get("tipologia")):
        pares = pred[pred["tipologia"] == fila["tipologia"]]
        st.write(f"Tipología {int(fila['tipologia'])}: {len(pares)} municipios; "
                 f"{(pares['nivel_txt'] == 'Alto').mean():.0%} con riesgo alto previsto.")
        vars_ = pd.read_csv(PROC / "predictores.csv")["variable"].tolist()
        v25 = panel[panel["anio"] == 2025].set_index("cod_mpio")[vars_]
        v25 = v25.apply(lambda c: valor_original(c.name, c))
        comp = pd.DataFrame({"Municipio": v25.loc[fila["cod_mpio"]],
                             "Mediana de la tipología": v25.loc[pares["cod_mpio"]].median()})
        comp.index = [etiqueta_original(v) for v in comp.index]
        st.dataframe(comp.round(2), use_container_width=True)
    pie()

# ---------------------------------------------------------------------------
elif pagina == "Tipologías":
    st.title("Tipologías territoriales")
    st.write("Grupos de municipios con perfil socioeconómico estructural similar (año de referencia 2018), "
             "obtenidos sin usar variables de criminalidad. Numerados de menor a mayor tasa media de homicidios.")
    d = datos.dropna(subset=["tipologia"]).assign(Tipología=lambda x: x["tipologia"].astype(int).astype(str))
    if geo is not None:
        fig = px.choropleth_map(d, geojson=geo, locations="cod_mpio", featureidkey="properties.cod_mpio",
                                color="Tipología", hover_name="municipio", map_style="white-bg",
                                center={"lat": 4.6, "lon": -73.5}, zoom=4.3, opacity=0.9,
                                category_orders={"Tipología": sorted(d["Tipología"].unique())},
                                color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_traces(marker_line_width=0.2, marker_line_color="white")
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Perfil medio de cada tipología")
    st.dataframe(tip, hide_index=True, use_container_width=True)
    pie()

# ---------------------------------------------------------------------------
else:
    st.title("Desempeño del modelo y limitaciones")
    nombres = {"persistencia": "Persistencia", "referencia_logistica": "Referencia logística (tasa t y t-1)",
               "logistica_l1": "Logística L1", "random_forest": "Random Forest", "xgboost": "XGBoost"}
    tabla = pd.DataFrame({
        "Modelo": [nombres[m] for m in metr.index],
        "F1 macro valid.": metr["f1_macro_mean"].values,
        "DT valid.": metr["f1_macro_std"].values,
        "Kappa pond. valid.": metr["kappa_cuadratico_mean"].values,
        "F1 macro 2025": prueba.loc[metr.index, "f1_macro"].values,
        "Kappa pond. 2025": prueba.loc[metr.index, "kappa_cuadratico"].values})
    for c in tabla.columns[1:]:
        tabla[c] = [num(x, 3) for x in tabla[c]]
    st.dataframe(tabla, hide_index=True, use_container_width=True)
    st.caption("Valid.: media y desviación típica (DT) de la validación temporal con ventana expansiva (objetivos 2022-2024). La prueba de 2025 se evaluó una sola vez "
               "con los hiperparámetros ya fijados. El modelo se eligió por el F1 macro medio de validación.")
    st.subheader("Importancia global de las variables (riesgo alto, 2026)")
    gi = imp.sort_values().rename(index=etiqueta)
    fig = px.bar(gi, orientation="h", labels={"value": "Media de |SHAP|", "index": ""})
    fig.update_layout(showlegend=False, height=480, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Limitaciones")
    st.markdown(
        "- **Subregistro:** los datos son delitos registrados por las autoridades; el subregistro puede variar entre territorios.\n"
        "- **Etiqueta relativa:** el nivel indica la posición del municipio respecto de los demás en el año, no el valor absoluto de su tasa.\n"
        "- **Municipios pequeños:** en municipios con pocos habitantes la tasa es inestable; el suavizado la acerca a la media nacional, "
        "por lo que un municipio sin homicidios puede figurar en nivel medio.\n"
        "- **Periodo corto:** el modelo se entrena con siete pares de años (2018-2025).\n"
        "- **Variables censales estáticas:** la pobreza se mide con el censo de 2018.\n"
        "- **Sin interpretación causal:** las explicaciones describen asociaciones aprendidas por el modelo.")
    sub = pd.read_csv(AUD / "modelado_subgrupos_2025.csv")
    sub = sub[sub["alerta_10pp"] & (sub["grupo"].astype(str) != "0")]
    if len(sub):
        st.markdown("**Desempeño desigual entre territorios (prueba 2025).** El modelo se aparta en más de diez puntos "
                    "de su desempeño global en:")
        nombre_dim = {"tamano": "Tamaño", "region": "Región", "tipologia": "Tipología"}
        st.dataframe(pd.DataFrame({
            "Grupo": [f"{nombre_dim[d]}: {g}" for d, g in zip(sub["dimension"], sub["grupo"])],
            "F1 macro del modelo": [num(x, 3) for x in sub["f1_macro"]],
            "F1 macro de la persistencia": [num(x, 3) for x in sub["f1_persistencia"]],
            "Exhaustividad de la clase alta": [num(x, 3) for x in sub["exhaustividad_alta"]]}),
            hide_index=True, use_container_width=True)
        st.caption("En estos grupos, la ausencia de una alerta de riesgo alto no debe interpretarse como ausencia de riesgo.")
    pie()
