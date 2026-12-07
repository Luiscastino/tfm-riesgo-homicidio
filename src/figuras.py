"""
Figuras de la memoria (resolución 300 ppp).

  fig1_crispdm.png          Adaptación de CRISP-DM (Figura 1)
  fig2_planificacion.png    Planificación temporal actualizada (Figura 2)
  fig3_arquitectura.png     Arquitectura lógica de la solución (Figura 3)
  fig4_componentes.png      Diagrama de componentes con los scripts reales (capítulo 5)
  fig_mapa_tipologias.png   Mapa de tipologías (si existe la cartografía)
  fig_mapa_riesgo_2026.png  Mapa del riesgo previsto para 2026 (si existe la cartografía)
  fig_confusion_2025.png    Matriz de confusión del modelo elegido en la prueba de 2025

Uso:  python src/figuras.py
"""
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import AUD, FIGURAS, PROC

AZUL, AZUL_CLARO, AZUL_OSCURO, GRIS, ROJO = "#0099CC", "#E6F3F9", "#003B5C", "#4A4A4A", "#C0392B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
DPI = 300


def caja(ax, x, y, w, h, titulo, texto, relleno=False, fs_titulo=11, fs_texto=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=AZUL if relleno else AZUL_CLARO, ec=AZUL, lw=1.8))
    c = "white" if relleno else AZUL_OSCURO
    ax.text(x + w / 2, y + h - 0.22, titulo, ha="center", va="top", fontsize=fs_titulo, weight="bold", color=c)
    ax.text(x + w / 2, y + h / 2 - 0.25, texto, ha="center", va="center", fontsize=fs_texto,
            color="white" if relleno else GRIS, linespacing=1.35)


def flecha(ax, a, b, estilo="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=estilo, mutation_scale=14, color=GRIS, lw=1.6,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def fig1():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 22.4); ax.set_ylim(-1.6, 4); ax.axis("off")
    fases = [("F1", "Comprensión\ndel problema", "Estado del arte\nobjetivos\ny requisitos", False),
             ("F2", "Comprensión\nde los datos", "Inventario y auditoría\nSIEDCO, DANE\nTerriData", False),
             ("F3", "Preparación\nde los datos", "Etiqueta\npredictores\npanel municipio-año", False),
             ("F4", "Modelado", "Tipologías\nmodelos\nsupervisados", True),
             ("F5", "Evaluación", "Validación temporal\ny espacial, SHAP", False),
             ("F6", "Despliegue", "Tablero Streamlit\nevaluación con\nusuarios expertos", True)]
    w, h, sep = 3.35, 3.4, 0.4
    for i, (f, t, d, r) in enumerate(fases):
        x = 0.2 + i * (w + sep)
        caja(ax, x, 0.1, w, h, f"{f}\n{t}", d, relleno=r, fs_titulo=10, fs_texto=7.8)
        if i:
            flecha(ax, (x - sep + 0.03, 1.8), (x - 0.03, 1.8))
    # Iteración por debajo de las cajas, sin tapar texto
    flecha(ax, (0.2 + 5 * (w + sep) + w / 2, 0.05), (0.2 + 2 * (w + sep) + w / 2, 0.05), ls="--", rad=-0.18)
    flecha(ax, (0.2 + 4 * (w + sep) + w / 2, 0.05), (0.2 + 3 * (w + sep) + w / 2, 0.05), ls="--", rad=-0.35)
    ax.text(11, -1.45, "Iteración: los resultados de la evaluación retroalimentan la preparación de los datos y el modelado",
            ha="center", fontsize=9, style="italic", color=GRIS)
    fig.savefig(FIGURAS / "fig1_crispdm.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


def fig2():
    d = lambda s: pd.Timestamp(s)
    tareas = [  # (tarea, inicio, fin, estado)
        ("F1. Problema, estado del arte y objetivos", "2026-09-07", "2026-10-05", "hecho"),
        ("F2. Comprensión y auditoría de los datos", "2026-09-28", "2026-11-09", "hecho"),
        ("F3. Etiqueta y cierre del panel de predictores", "2026-10-19", "2026-12-04", "hecho"),
        ("F4a. Tipologías (K-Means, Ward, Moran)", "2026-12-01", "2026-12-05", "hecho"),
        ("F4b. Modelos supervisados y SHAP", "2026-12-01", "2026-12-09", "hecho"),
        ("F5. Evaluación técnica", "2026-12-04", "2026-12-12", "en curso"),
        ("F6. Tablero Streamlit (versión mínima)", "2026-12-01", "2026-12-14", "en curso"),
        ("Validación de requisitos con expertos", "2026-12-02", "2026-12-10", "pendiente"),
        ("Consulta al Comité de Ética y documentos", "2026-12-01", "2026-12-18", "en curso"),
        ("F6. Evaluación con usuarios expertos", "2027-01-11", "2027-01-22", "pendiente"),
        ("Redacción de la memoria", "2026-09-07", "2027-01-29", "en curso"),
    ]
    color = {"hecho": "#7FB8D4", "en curso": AZUL, "pendiente": "white"}
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (t, a, b, e) in enumerate(reversed(tareas)):
        ax.barh(i, (d(b) - d(a)).days + 1, left=d(a), height=0.55, color=color[e], edgecolor=AZUL_OSCURO, lw=1,
                hatch="//" if e == "pendiente" else None)
    ax.set_yticks(range(len(tareas))); ax.set_yticklabels([t[0] for t in reversed(tareas)], fontsize=8.5)
    for f, etq in (("2026-10-05", "Entrega 1"), ("2026-11-09", "Entrega 2"), ("2026-12-17", "Entrega 3")):
        ax.axvline(d(f), color=ROJO, ls="--", lw=1.3)
        ax.text(d(f), len(tareas) - 0.2, etq, color=ROJO, ha="center", fontsize=8.5, weight="bold")
    ax.axvline(d("2026-12-04"), color=GRIS, lw=1); ax.text(d("2026-12-04"), -1.1, "Estado a 4-dic", ha="center", fontsize=8, color=GRIS)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"][
            mdates.num2date(x).month - 1] + f"-{mdates.num2date(x).year}"))
    ax.set_xlim(d("2026-09-01"), d("2027-02-05")); ax.set_ylim(-1.4, len(tareas) + 0.3)
    ax.grid(axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=color[k], ec=AZUL_OSCURO, hatch="//" if k == "pendiente" else None, label=k.capitalize())
                       for k in color], loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIGURAS / "fig2_planificacion.png", dpi=DPI); plt.close(fig)


def fig3():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 24); ax.set_ylim(0, 11); ax.axis("off")
    caja(ax, 0.2, 0.6, 4.2, 9.8, "Fuentes oficiales",
         "SIEDCO (Policía Nacional)\nvariable objetivo\n\nMinisterio de Defensa\ncontraste de totales\n\n"
         "DANE\npoblación y cartografía\n(MGN 2024)\n\nTerriData (DNP)\npredictores", fs_texto=8.5)
    caja(ax, 5.2, 5.8, 4.4, 4.6, "Pipeline de datos",
         "Auditoría y contraste\nArmonización DIVIPOLA\nPanel municipio-año\nImputación y rezagos\nHuellas SHA-256", fs_texto=8.5)
    caja(ax, 5.2, 0.6, 4.4, 4.6, "Variable objetivo",
         "Tasa por 100.000 hab.\nSuavizado bayesiano\nempírico (Marshall)\nTerciles anuales", fs_texto=8.5)
    caja(ax, 10.4, 5.8, 4.8, 4.6, "Módulo\nno supervisado",
         "K-Means · Ward\nSilueta, Davies-Bouldin,\nCaliński-Harabasz\nMoran global\n(DBSCAN y LISA: extensión)", fs_texto=8.5)
    caja(ax, 10.4, 0.6, 4.8, 4.6, "Módulo\nsupervisado",
         "Persistencia y\nreferencia logística\nLogística multinomial L1\nRandom Forest · XGBoost\nValidación temporal\ny espacial · SHAP", fs_texto=8.5)
    caja(ax, 16.0, 0.6, 3.6, 9.8, "Repositorio\nde artefactos",
         "Panel (Parquet)\nModelos (joblib)\nMétricas y SHAP\n\nRegistro de\nversiones:\nhuella de datos\ny versión\ndel modelo", fs_texto=8.5)
    caja(ax, 20.4, 0.6, 3.4, 9.8, "Tablero\nStreamlit",
         "Mapa de riesgo\nFicha del municipio\ncon explicación\nTipologías\nMétricas y\nlimitaciones\n\nAnálisis de\nsensibilidad\n(extensión)", relleno=True, fs_texto=8.5)
    for a, b in [((4.4, 8.1), (5.2, 8.1)), ((4.4, 2.9), (5.2, 2.9)), ((9.6, 8.1), (10.4, 8.1)), ((9.6, 2.9), (10.4, 2.9)),
                 ((7.4, 5.8), (7.4, 5.2)), ((15.2, 8.1), (16.0, 8.1)), ((15.2, 2.9), (16.0, 2.9)), ((19.6, 5.5), (20.4, 5.5))]:
        flecha(ax, a, b)
    flecha(ax, (9.6, 6.3), (10.4, 4.7))
    fig.savefig(FIGURAS / "fig3_arquitectura.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


def fig4():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 24); ax.set_ylim(0, 13); ax.axis("off")
    filas = [
        (11.2, [("Archivos originales", "Excel / ZIP (SHP)\nDatos/", False),
                ("huellas_datos.py", "SHA-256 y fechas\nhuellas_datos.csv", False)]),
        (8.2, [("auditoria_datos.py", "SIEDCO y MinDefensa\n→ CSV municipio-año", False),
               ("terridata.py", "TerriData → CSV largo\ne inventario", False),
               ("cartografia.py", "MGN → GeoJSON,\nvecinos y área", False)]),
        (5.2, [("variable_objetivo.py", "Tasa, suavizado,\nterciles, persistencia", False),
               ("comparar_etiquetas.py", "Opciones A, B, C\nde la etiqueta", False),
               ("panel_predictores.py", "Embudo, auditoría,\ndiccionario → Parquet", False)]),
        (2.2, [("tipologias.py", "K-Means, Ward,\nperfiles y Moran", False),
               ("modelado.py", "Optuna, validación,\nprueba → joblib", False),
               ("explicabilidad.py", "SHAP global, local\ny estabilidad", False),
               ("app/app.py", "Tablero Streamlit\n(lee los artefactos)", True)]),
    ]
    for y, cajas in filas:
        n = len(cajas); w = 4.6; tot = n * w + (n - 1) * 1.0; x0 = (24 - tot) / 2
        for i, (t, d, r) in enumerate(cajas):
            caja(ax, x0 + i * (w + 1.0), y - 1.2, w, 2.2, t, d, relleno=r, fs_titulo=9.5, fs_texto=8)
    for y in (11.2, 8.2, 5.2):
        flecha(ax, (12, y - 1.25), (12, y - 1.75))
    ax.text(12, 0.35, "Formatos: Excel/ZIP → CSV (intermedios) → Parquet (panel) → joblib (modelos) y CSV/Parquet "
                      "(métricas, predicciones, SHAP) → Streamlit", ha="center", fontsize=8.5, style="italic", color=GRIS)
    fig.savefig(FIGURAS / "fig4_componentes.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


def mapas():
    ruta = PROC / "municipios.geojson"
    if not ruta.exists():
        return
    import geopandas as gpd
    g = gpd.read_file(ruta).to_crs(9377)
    g = g[g["cod_mpio"].str[:2] != "88"]  # San Andrés se omite del mapa continental
    if (PROC / "tipologias.csv").exists():
        t = g.merge(pd.read_csv(PROC / "tipologias.csv", dtype={"cod_mpio": str})[["cod_mpio", "tipologia"]], on="cod_mpio", how="left")
        fig, ax = plt.subplots(figsize=(6, 7.5))
        t.plot(column=t["tipologia"].astype("Int64").astype(str), categorical=True, cmap="Set2", legend=True, ax=ax,
               edgecolor="white", linewidth=0.1, legend_kwds={"title": "Tipología", "loc": "lower left", "fontsize": 8})
        ax.axis("off")
        fig.savefig(FIGURAS / "fig_mapa_tipologias.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)
    if (PROC / "predicciones_2026.csv").exists():
        p = pd.read_csv(PROC / "predicciones_2026.csv", dtype={"cod_mpio": str})
        r = g.merge(p[["cod_mpio", "nivel_previsto_2026"]], on="cod_mpio", how="left")
        r["Nivel"] = r["nivel_previsto_2026"].map({0: "Bajo", 1: "Medio", 2: "Alto"})
        fig, ax = plt.subplots(figsize=(6, 7.5))
        colores = {"Bajo": "#4C9A6A", "Medio": "#E3B23C", "Alto": "#C8553D"}
        for k, c in colores.items():
            r[r["Nivel"] == k].plot(color=c, ax=ax, edgecolor="white", linewidth=0.1, label=k)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=k) for k, c in colores.items()], title="Riesgo previsto 2026",
                  loc="lower left", fontsize=8)
        ax.axis("off")
        fig.savefig(FIGURAS / "fig_mapa_riesgo_2026.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


def confusion():
    ruta = AUD / "modelado_confusion_2025.csv"
    if not ruta.exists():
        return
    m = pd.read_csv(ruta, index_col=0)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(m.values, cmap="Blues")
    et = ["Bajo", "Medio", "Alto"]
    ax.set_xticks(range(3)); ax.set_xticklabels(et); ax.set_yticks(range(3)); ax.set_yticklabels(et)
    ax.set_xlabel("Nivel previsto"); ax.set_ylabel("Nivel real 2025")
    for i in range(3):
        for j in range(3):
            v = m.values[i, j]
            ax.text(j, i, v, ha="center", va="center", color="white" if v > m.values.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(FIGURAS / "fig_confusion_2025.png", dpi=DPI); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); mapas(); confusion()
    print("Figuras en", FIGURAS)
