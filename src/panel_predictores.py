"""
Cierre del panel de predictores, auditoría variable a variable y diccionario de
datos (apartados 5.2 y 5.3; objetivo OE2).

Embudo de selección (los criterios se fijan antes de entrenar ningún modelo):
  E0. Indicadores municipales inventariados en las dimensiones descargadas de TerriData.
  E1. Pertinencia: indicadores del catálogo CANDIDATAS, que traduce los conceptos de la
      Tabla 1 y los relaciona con el marco teórico del apartado 2.1.2.
  E2. Cobertura y disponibilidad (Tabla 9): tras alinear cada indicador con su rezago de
      publicación, se excluye si tiene más del 30 % de valores faltantes en los años de
      predictores 2018-2024.
  E3. Redundancia: entre pares con correlación de Spearman |rho| > 0,85, calculada solo
      con los años de predictores del entrenamiento inicial (2018-2020), se conserva la
      variable que aparece antes en el catálogo (orden de prioridad teórica).

Variables construidas en el propio pipeline (SIEDCO y DANE): tasa suavizada de homicidios
en t y t-1, rezago espacial de la tasa suavizada, población (log), porcentaje de población
en cabecera y densidad (log). Pasan por los mismos filtros E2 y E3.

Uso (desde la raíz del repositorio):  python src/panel_predictores.py
Requiere: variable_objetivo.py, terridata.py y, para las variables espaciales, cartografia.py
Salidas: procesados/panel_modelado.parquet, auditoria/auditoria_variables.csv,
         auditoria/embudo_variables.csv, auditoria/cobertura_oe2.csv,
         auditoria/unidades_por_anio.csv, docs/diccionario_datos.csv
"""
import re

import numpy as np
import pandas as pd

from config import ANIO_FIN, ANIO_INICIO, AUD, PROC, REPO
from cartografia import region_de
from variable_objetivo import suavizado_bayes_empirico

TD = PROC / "terridata"
ANIOS_PRED = range(ANIO_INICIO, ANIO_FIN)          # años t con objetivo t+1 (2018-2024)
ANIOS_E3 = range(ANIO_INICIO, ANIO_INICIO + 3)     # 2018-2020: entrenamiento inicial
MAX_FALTANTES = 0.30
MAX_CORR = 0.85

# ---------------------------------------------------------------------------
# Catálogo de candidatas (E1). Orden = prioridad teórica para el filtro E3.
#   tipo: dinamica (serie anual) o estatica (valor censal 2018)
#   rezago: años entre el año de referencia y su publicación (Tabla 9)
#   ceros: True si en TerriData un municipio sin casos aparece como faltante
# ---------------------------------------------------------------------------
CANDIDATAS = [
    # --- Convivencia y seguridad ciudadana: otros delitos (oportunidad y desorganización social)
    dict(nombre="tasa_hurto_personas", archivo="Dim6", indicador="Tasa de hurto a personas por cada 100.000 habitantes",
         concepto="Otros delitos", marco="Oportunidad delictiva (Cohen y Felson, 1979)", tipo="dinamica", rezago=0, ceros=True, log=True,
         unidad="Casos por 100.000 habitantes", fuente="DNP con datos de MinDefensa y DANE (TerriData)"),
    dict(nombre="tasa_violencia_interpersonal", archivo="Dim6", indicador="Tasa de violencia interpersonal por cada 100.000 habitantes",
         concepto="Otros delitos", marco="Desorganización social (Shaw y McKay, 1942; Sampson et al., 1997)", tipo="dinamica", rezago=0, ceros=True, log=True,
         unidad="Casos por 100.000 habitantes", fuente="DNP con datos de Medicina Legal y DANE (TerriData)"),
    dict(nombre="tasa_violencia_intrafamiliar", archivo="Dim6", indicador="Tasa de violencia intrafamiliar por cada 100.000 habitantes",
         concepto="Otros delitos", marco="Desorganización social (Sampson et al., 1997)", tipo="dinamica", rezago=0, ceros=True, log=True,
         unidad="Casos por 100.000 habitantes", fuente="INMLCF (TerriData)"),
    dict(nombre="tasa_delitos_sexuales", archivo="Dim6", indicador="Tasa de delitos sexuales por cada 100.000 habitantes",
         concepto="Otros delitos", marco="Desorganización social (Sampson et al., 1997)", tipo="dinamica", rezago=0, ceros=True, log=True,
         unidad="Casos por 100.000 habitantes", fuente="DNP con datos de MinDefensa y DANE (TerriData)"),
    # --- Pobreza (privación y tensión; economía del crimen)
    dict(nombre="ipm_2018", archivo="Dim14", indicador="indice de pobreza multidimensional - IPM (Censo)",
         concepto="Pobreza multidimensional", marco="Economía del crimen (Becker, 1968); privación (Fajnzylber et al., 2002)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="nbi_2018", archivo="Dim14", indicador="indice de Necesidades Basicas Insatisfechas - NBI",
         concepto="Necesidades básicas insatisfechas", marco="Economía del crimen (Becker, 1968)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="ipm_rural_2018", archivo="Dim14", indicador="IPM - Centros poblados y rural disperso (Censo)",
         concepto="Pobreza multidimensional rural", marco="Desigualdad territorial (Sánchez y Núñez, 2001)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="miseria_2018", archivo="Dim14", indicador="Poblacion en condicion de miseria",
         concepto="Privaciones por componente", marco="Privación (Fajnzylber et al., 2002)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="nbi_dependencia_2018", archivo="Dim14", indicador="Componente de NBI por dependencia economica",
         concepto="Privaciones por componente", marco="Economía del crimen (Becker, 1968)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="nbi_inasistencia_2018", archivo="Dim14", indicador="Componente de NBI por inasistencia escolar",
         concepto="Privaciones por componente", marco="Capital humano (Sánchez y Núñez, 2001)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="nbi_hacinamiento_2018", archivo="Dim14", indicador="Componente de NBI por hacinamiento critico",
         concepto="Privaciones por componente", marco="Desorganización social (Shaw y McKay, 1942)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    dict(nombre="nbi_servicios_2018", archivo="Dim14", indicador="Componente de NBI por servicios inadecuados",
         concepto="Privaciones por componente", marco="Presencia del Estado (Sánchez y Núñez, 2001)", tipo="estatica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de personas", fuente="DANE, CNPV 2018 (TerriData)"),
    # --- Economía (oportunidades legales)
    dict(nombre="va_pc_relativo", archivo="Dim12", subcategoria="Valor agregado municipal",
         indicador="Valor agregado per cápita como porcentaje del promedio nacional",
         concepto="Valor agregado municipal per cápita", marco="Economía del crimen: costo de oportunidad (Becker, 1968)", tipo="dinamica", rezago=2, ceros=False, log=True,
         unidad="Porcentaje del promedio nacional", fuente="DNP con información del DANE (TerriData)"),
    dict(nombre="pct_va_primario", archivo="Dim12", subcategoria="Valor agregado municipal",
         indicador="Porcentaje del valor agregado por actividades económicas - Actividades primarias",
         concepto="Estructura productiva", marco="Economías extractivas y violencia (Cotte Poveda, 2012)", tipo="dinamica", rezago=2, ceros=False, log=False,
         unidad="Porcentaje del valor agregado municipal", fuente="DNP con información del DANE (TerriData)"),
    dict(nombre="pct_va_terciario", archivo="Dim12", subcategoria="Valor agregado municipal",
         indicador="Porcentaje del valor agregado por actividades económicas - Actividades terciarias",
         concepto="Estructura productiva", marco="Urbanización y oportunidades (Gaviria y Pagés, 2002)", tipo="dinamica", rezago=2, ceros=False, log=False,
         unidad="Porcentaje del valor agregado municipal", fuente="DNP con información del DANE (TerriData)"),
    # --- Demografía (curva edad-delito; dependencia económica del hogar)
    dict(nombre="pct_hombres_jovenes", archivo="Dim2", subcategoria="Población menor y mayor de edad",
         indicador="Porcentaje de población de hombres jóvenes entre 14 y 28 años",
         concepto="Estructura por edad y sexo", marco="Curva edad-delito y oportunidad (Cohen y Felson, 1979)", tipo="dinamica", rezago=0, ceros=False, log=False,
         unidad="Porcentaje de la población", fuente="DANE, proyecciones de población (TerriData)"),
    dict(nombre="tasa_dependencia", archivo="Dim2", subcategoria="Población menor y mayor de edad",
         indicador="Tasa de dependencia",
         concepto="Estructura por edad y sexo", marco="Economía del crimen (Becker, 1968)", tipo="dinamica", rezago=0, ceros=False, log=False,
         unidad="Dependientes por cada 100 personas de 15 a 59 años", fuente="DANE, proyecciones de población (TerriData)"),
    # --- Finanzas públicas (capacidad y presencia del Estado local). Fuente homogénea: operaciones
    #     efectivas de caja (FUT), 2000-2024. El índice de desempeño fiscal se descarta porque su
    #     metodología cambió en 2020 y las dos series no son comparables.
    dict(nombre="ing_tributarios_pc_rel", archivo="Dim7", subcategoria="Operaciones efectivas de caja",
         indicador="Ingresos tributarios per cápita", relativo=True,
         concepto="Ingresos tributarios per cápita", marco="Presencia y capacidad del Estado (Sánchez y Núñez, 2001)", tipo="dinamica", rezago=1, ceros=False, log=True,
         unidad="Porcentaje de la mediana nacional del año", fuente="DNP a partir del FUT y el DANE (TerriData)"),
    dict(nombre="dependencia_transferencias", archivo="Dim7", subcategoria="Operaciones efectivas de caja",
         indicador="Transferencias de los ingresos corrientes", denominador="Ingresos corrientes",
         concepto="Dependencia de transferencias", marco="Capacidad fiscal del Estado local (Sánchez y Núñez, 2001)", tipo="dinamica", rezago=1, ceros=False, log=False,
         unidad="Porcentaje de los ingresos corrientes", fuente="DNP a partir del FUT (TerriData)"),
]

# Definiciones legibles para el diccionario de datos (variables de TerriData)
DEFINICIONES = {
    "tasa_hurto_personas": "Tasa de hurto a personas por 100.000 habitantes del año t (cero si no hay casos)",
    "tasa_violencia_interpersonal": "Tasa de violencia interpersonal por 100.000 habitantes del año t (cero si no hay casos)",
    "tasa_violencia_intrafamiliar": "Tasa de violencia intrafamiliar por 100.000 habitantes del año t (cero si no hay casos)",
    "tasa_delitos_sexuales": "Tasa de delitos sexuales por 100.000 habitantes del año t (cero si no hay casos)",
    "ipm_2018": "Índice de Pobreza Multidimensional municipal: porcentaje de personas en pobreza multidimensional, censo 2018",
    "nbi_2018": "Porcentaje de personas con necesidades básicas insatisfechas, censo 2018",
    "ipm_rural_2018": "Índice de Pobreza Multidimensional en centros poblados y rural disperso, censo 2018",
    "miseria_2018": "Porcentaje de personas en miseria (dos o más necesidades básicas insatisfechas), censo 2018",
    "nbi_dependencia_2018": "Componente de NBI por dependencia económica, censo 2018",
    "nbi_inasistencia_2018": "Componente de NBI por inasistencia escolar, censo 2018",
    "nbi_hacinamiento_2018": "Componente de NBI por hacinamiento crítico, censo 2018",
    "nbi_servicios_2018": "Componente de NBI por servicios inadecuados, censo 2018",
    "va_pc_relativo": "Valor agregado municipal per cápita como porcentaje del promedio nacional (dato de t-2)",
    "pct_va_primario": "Porcentaje del valor agregado municipal generado por actividades primarias (dato de t-2)",
    "pct_va_terciario": "Porcentaje del valor agregado municipal generado por actividades terciarias (dato de t-2)",
    "pct_hombres_jovenes": "Porcentaje de la población formado por hombres de 14 a 28 años (proyección del año t)",
    "tasa_dependencia": "Personas menores de 15 y mayores de 59 años por cada 100 de 15 a 59 años (proyección del año t)",
    "ing_tributarios_pc_rel": "Ingresos tributarios per cápita como porcentaje de la mediana nacional del año (dato de t-1)",
    "dependencia_transferencias": "Transferencias como porcentaje de los ingresos corrientes del municipio (dato de t-1)",
}

# Descripciones legibles para el diccionario (variables construidas en el pipeline)
CONSTRUIDAS = {
    "tasa_eb": ("Tasa de homicidios por 100.000 habitantes del año t, suavizada (bayesiano empírico global)",
                "SIEDCO (Policía Nacional) y DANE", "Casos por 100.000 habitantes", "Inercia temporal (Fajnzylber et al., 2002)"),
    "tasa_eb_t1": ("Tasa suavizada de homicidios del año t-1", "SIEDCO (Policía Nacional) y DANE",
                   "Casos por 100.000 habitantes", "Inercia temporal (Fajnzylber et al., 2002)"),
    "rezago_espacial": ("Media de la tasa suavizada de homicidios de los municipios vecinos (contigüidad reina) en el año t",
                        "SIEDCO, DANE y MGN 2024 (DANE)", "Casos por 100.000 habitantes", "Difusión espacial (Tobler, 1970; Anselin, 1995)"),
    "log_poblacion": ("Logaritmo de la población proyectada del año t", "DANE, proyecciones municipales 2018-2042",
                      "log(personas)", "Escala urbana (Gaviria y Pagés, 2002)"),
    "pct_cabecera": ("Porcentaje de la población que reside en la cabecera municipal", "DANE, proyecciones municipales 2018-2042",
                     "Porcentaje", "Urbanización (Gaviria y Pagés, 2002)"),
    "log_densidad": ("Logaritmo de la densidad de población (habitantes por km²)", "DANE (población y MGN 2024)",
                     "log(hab./km²)", "Escala urbana (Gaviria y Pagés, 2002)"),
}


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def leer_terridata() -> dict[str, pd.DataFrame]:
    datos = {}
    for archivo in sorted({c["archivo"] for c in CANDIDATAS}):
        ruta = next(f for f in TD.glob("TerriData_*.csv") if re.match(rf"TerriData_{archivo}(_|\.csv)", f.name))
        datos[archivo] = pd.read_csv(ruta, dtype={"cod_mpio": str})
    return datos


def _indicador(td: pd.DataFrame, c: dict, nombre: str) -> pd.DataFrame:
    m = td["indicador"] == nombre
    if "subcategoria" in c:
        m &= td["subcategoria"] == c["subcategoria"]
    s = td.loc[m, ["cod_mpio", "anio", "valor"]].dropna()
    if s.duplicated(["cod_mpio", "anio"]).any():
        raise ValueError(f"Duplicados municipio-año en {c['nombre']}")
    return s


def serie(td: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Valores del indicador por municipio y año de referencia.

    - denominador: cociente (en %) entre dos indicadores de la misma fuente.
    - relativo: porcentaje de la mediana nacional del año (elimina el efecto de la inflación
      en las series en pesos corrientes).
    En las variables fiscales, un cero indica que el municipio no reportó y se trata como faltante.
    """
    s = _indicador(td, c, c["indicador"])
    if c.get("archivo") == "Dim7":
        s = s[s["valor"] > 0]
    if "denominador" in c:
        d = _indicador(td, c, c["denominador"])
        d = d[d["valor"] > 0]
        s = s.merge(d, on=["cod_mpio", "anio"], suffixes=("", "_den"))
        s["valor"] = 100 * s["valor"] / s["valor_den"]
        s = s[["cod_mpio", "anio", "valor"]]
    if c.get("relativo"):
        s["valor"] = 100 * s["valor"] / s.groupby("anio")["valor"].transform("median")
    return s


def alinear(s: pd.DataFrame, c: dict, base: pd.DataFrame) -> pd.Series:
    """Valor disponible en el año t para cada fila de base (cod_mpio, anio)."""
    if c["tipo"] == "estatica":
        v = s[s["anio"] == 2018].set_index("cod_mpio")["valor"]
        return base["cod_mpio"].map(v)
    s = s.assign(anio_disp=s["anio"] + c["rezago"])
    ancho = s.pivot(index="cod_mpio", columns="anio_disp", values="valor")
    anios = range(min(ancho.columns.min(), ANIO_INICIO), ANIO_FIN + 1)
    ancho = ancho.reindex(columns=anios)
    if c["ceros"]:
        # En las tasas de delitos de TerriData, un municipio sin casos aparece como faltante
        # (verificado con homicidios: 99,3 % de los faltantes tienen cero casos en SIEDCO).
        ancho = ancho.reindex(base["cod_mpio"].unique()).fillna(0.0)
    else:
        ancho = ancho.ffill(axis=1)  # último valor publicado (arrastre hacia delante)
    larga = ancho.stack(future_stack=True).rename("valor").reset_index().rename(columns={"anio_disp": "anio"})
    return base.merge(larga, on=["cod_mpio", "anio"], how="left")["valor"].values


# ---------------------------------------------------------------------------
# Variables construidas
# ---------------------------------------------------------------------------
def variables_construidas(panel: pd.DataFrame) -> pd.DataFrame:
    base = panel[["cod_mpio", "anio", "poblacion", "pct_cabecera", "tasa_eb"]].copy()
    base["log_poblacion"] = np.log(base["poblacion"])
    # Tasa de t-1. Para 2017 no hay proyección municipal de población: se usa la de 2018
    # como denominador (aproximación documentada; solo afecta al predictor de 2018).
    hom = pd.read_csv(PROC / "homicidios_siedco_municipio_anio.csv", dtype={"cod_mpio": str})
    p17 = panel[panel["anio"] == ANIO_INICIO][["cod_mpio", "poblacion"]].merge(
        hom[hom["anio"] == ANIO_INICIO - 1][["cod_mpio", "casos"]], on="cod_mpio", how="left").fillna({"casos": 0})
    p17["tasa_eb"] = suavizado_bayes_empirico(p17["casos"], p17["poblacion"])
    p17["anio"] = ANIO_INICIO - 1
    previa = pd.concat([p17[["cod_mpio", "anio", "tasa_eb"]], base[["cod_mpio", "anio", "tasa_eb"]]])
    previa["anio"] += 1
    base = base.merge(previa.rename(columns={"tasa_eb": "tasa_eb_t1"}), on=["cod_mpio", "anio"], how="left")

    if (PROC / "vecinos.csv").exists() and (PROC / "area_municipios.csv").exists():
        vec = pd.read_csv(PROC / "vecinos.csv", dtype=str)
        r = vec.merge(base[["cod_mpio", "anio", "tasa_eb"]].rename(columns={"cod_mpio": "cod_vecino"}), on="cod_vecino")
        rez = r.groupby(["cod_mpio", "anio"])["tasa_eb"].mean().rename("rezago_espacial").reset_index()
        base = base.merge(rez, on=["cod_mpio", "anio"], how="left")
        area = pd.read_csv(PROC / "area_municipios.csv", dtype={"cod_mpio": str})
        base = base.merge(area, on="cod_mpio", how="left")
        base["log_densidad"] = np.log(base["poblacion"] / base["area_km2"])
        base = base.drop(columns="area_km2")
    return base.drop(columns="poblacion")


# ---------------------------------------------------------------------------
# Embudo
# ---------------------------------------------------------------------------
def main() -> None:
    panel = pd.read_csv(PROC / "panel_variable_objetivo.csv", dtype={"cod_mpio": str})
    base = variables_construidas(panel)
    construidas = [c for c in CONSTRUIDAS if c in base.columns]
    datos = leer_terridata()
    inventario = pd.read_csv(AUD / "terridata_inventario.csv")

    filas = []
    for c in CANDIDATAS:
        s = serie(datos[c["archivo"]], c)
        base[c["nombre"]] = alinear(s, c, base)
        if c["log"]:
            base[c["nombre"]] = np.log1p(base[c["nombre"]])
        cobertura_mpios = s[s["anio"].between(2018, 2025) if c["tipo"] == "dinamica" else s["anio"] == 2018]
        filas.append({"variable": c["nombre"], "indicador_fuente": c["indicador"], "fuente": c["fuente"],
                      "concepto_tabla1": c["concepto"], "marco_teorico": c["marco"], "tipo": c["tipo"],
                      "anios_fuente": f"{int(s['anio'].min())}-{int(s['anio'].max())}" if c["tipo"] == "dinamica" else "2018 (censal)",
                      "rezago_publicacion": c["rezago"], "imputa_ceros": c["ceros"], "transformacion": "log(1+x)" if c["log"] else "ninguna",
                      "unidad": c["unidad"],
                      "pct_mpios_con_dato_fuente": round(100 * cobertura_mpios["cod_mpio"].nunique() / base["cod_mpio"].nunique(), 1)})
    for v in construidas:
        d, f, u, m = CONSTRUIDAS[v]
        filas.append({"variable": v, "indicador_fuente": d, "fuente": f, "concepto_tabla1": "Construida en el pipeline",
                      "marco_teorico": m, "tipo": "dinamica", "anios_fuente": "2017-2025" if v == "tasa_eb_t1" else "2018-2025",
                      "rezago_publicacion": 0, "imputa_ceros": False,
                      "transformacion": "log" if v.startswith("log_") else "ninguna", "unidad": u,
                      "pct_mpios_con_dato_fuente": round(100 * base.loc[base[v].notna(), "cod_mpio"].nunique() / base["cod_mpio"].nunique(), 1)})
    aud = pd.DataFrame(filas)
    orden = construidas + [c["nombre"] for c in CANDIDATAS]

    # E2. Cobertura en los años de predictores 2018-2024
    pred = base[base["anio"].isin(ANIOS_PRED)]
    aud["pct_faltantes_2018_2024"] = aud["variable"].map(lambda v: round(100 * pred[v].isna().mean(), 2))
    aud["supera_E2"] = aud["pct_faltantes_2018_2024"] <= 100 * MAX_FALTANTES

    # E3. Redundancia (Spearman, entrenamiento inicial)
    tren = base[base["anio"].isin(ANIOS_E3)]
    candidatas_e3 = [v for v in orden if aud.set_index("variable").loc[v, "supera_E2"]]
    corr = tren[candidatas_e3].corr(method="spearman").abs()
    seleccion, motivo = [], {}
    for v in candidatas_e3:
        choque = [s for s in seleccion if corr.loc[v, s] > MAX_CORR]
        if choque:
            motivo[v] = f"Excluida (E3): |rho| = {corr.loc[v, choque[0]]:.2f} con {choque[0]}"
        else:
            seleccion.append(v)
    def decision(r):
        if not r["supera_E2"]:
            return f"Excluida (E2): {r['pct_faltantes_2018_2024']} % de faltantes"
        if r["variable"] in motivo:
            return motivo[r["variable"]]
        return "Incluida" + (" (estática)" if r["tipo"] == "estatica" else "")
    aud["decision"] = aud.apply(decision, axis=1)
    aud["seleccionada"] = aud["variable"].isin(seleccion)
    aud = aud.set_index("variable").loc[orden].reset_index()
    aud.to_csv(AUD / "auditoria_variables.csv", index=False)

    # Embudo de indicadores
    n_e0 = len(inventario)
    embudo = pd.DataFrame([
        ("E0. Indicadores municipales inventariados en TerriData", n_e0),
        ("E1. Candidatos pertinentes según la Tabla 1 y el marco teórico", len(CANDIDATAS)),
        ("E2. Superan el criterio de cobertura (<= 30 % de faltantes)", int(aud.loc[aud["variable"].isin([c["nombre"] for c in CANDIDATAS]), "supera_E2"].sum())),
        ("E3. Se mantienen tras eliminar pares con |rho| > 0,85", int(aud.loc[aud["variable"].isin([c["nombre"] for c in CANDIDATAS]), "seleccionada"].sum())),
        ("Variables construidas (SIEDCO, DANE, MGN) seleccionadas", int(aud.loc[aud["variable"].isin(construidas), "seleccionada"].sum())),
        ("Total de predictores del panel final", len(seleccion)),
    ], columns=["paso", "n"])
    embudo.to_csv(AUD / "embudo_variables.csv", index=False)

    # Panel de modelado: predictores de t y etiqueta de t+1
    meta = panel[["cod_mpio", "municipio", "departamento", "anio", "poblacion", "homicidios", "tasa_eb", "nivel"]]
    obj = panel[["cod_mpio", "anio", "nivel", "tasa_eb"]].assign(anio=lambda d: d["anio"] - 1).rename(
        columns={"nivel": "nivel_t1", "tasa_eb": "tasa_eb_obj"})
    final = meta.merge(base[["cod_mpio", "anio"] + [v for v in seleccion if v != "tasa_eb"]], on=["cod_mpio", "anio"])
    final = final.merge(obj, on=["cod_mpio", "anio"], how="left")
    final["region"] = final["cod_mpio"].str[:2].map(region_de)
    final.to_parquet(PROC / "panel_modelado.parquet", index=False)
    pd.Series(seleccion, name="variable").to_csv(PROC / "predictores.csv", index=False)

    # Indicador OE2: municipios con datos completos (sin imputar) en todos los años 2018-2024
    p = final[final["anio"].isin(ANIOS_PRED)]
    completo = p.groupby("cod_mpio")[seleccion].apply(lambda g: g.notna().all().all())
    cobertura = pd.DataFrame([
        ("Municipios del panel", final["cod_mpio"].nunique()),
        ("Municipios con datos completos 2018-2024 en todos los predictores", int(completo.sum())),
        ("Porcentaje de municipios con datos completos", round(100 * completo.mean(), 1)),
        ("Celdas faltantes en predictores 2018-2024 (%)", round(100 * p[seleccion].isna().mean().mean(), 2)),
        ("Meta OE2 (%)", 90),
    ], columns=["indicador", "valor"])
    cobertura.to_csv(AUD / "cobertura_oe2.csv", index=False)

    unidades = final.groupby("anio").agg(municipios=("cod_mpio", "nunique"),
                                         con_etiqueta_t1=("nivel_t1", lambda s: int(s.notna().sum()))).reset_index()
    unidades.to_csv(AUD / "unidades_por_anio.csv", index=False)

    # Diccionario de datos
    dic = aud[aud["seleccionada"]].copy()
    dic["indicador_fuente"] = [DEFINICIONES.get(v, d) for v, d in zip(dic["variable"], dic["indicador_fuente"])]
    dic = dic.rename(columns={"variable": "nombre", "indicador_fuente": "descripcion"})
    coma = lambda x: f"{x}".replace(".", ",")
    dic["cobertura"] = dic.apply(lambda r: f"{r['anios_fuente']}; {coma(r['pct_mpios_con_dato_fuente'])} % de municipios; "
                                           f"{coma(r['pct_faltantes_2018_2024'])} % de faltantes en 2018-2024", axis=1)
    dic["rol"] = "predictor"
    dic["periodicidad"] = dic["tipo"].map({"dinamica": "Anual", "estatica": "Censal (2018)"})
    extra = pd.DataFrame([
        {"nombre": "nivel_t1", "descripcion": "Nivel de riesgo de homicidio del año t+1 (0 bajo, 1 medio, 2 alto), terciles anuales de la tasa suavizada",
         "fuente": "SIEDCO (Policía Nacional) y DANE", "unidad": "Categoría ordinal", "periodicidad": "Anual",
         "cobertura": "2019-2025; 100 % de municipios", "rezago_publicacion": 0, "rol": "variable objetivo",
         "transformacion": "Suavizado bayesiano empírico global (Marshall, 1991); terciles por año"},
        {"nombre": "cod_mpio", "descripcion": "Código DIVIPOLA del municipio (5 dígitos)", "fuente": "DANE", "unidad": "Código",
         "periodicidad": "-", "cobertura": "1.104 municipios", "rezago_publicacion": 0, "rol": "identificador", "transformacion": "ninguna"},
        {"nombre": "region", "descripcion": "Región de planificación (agrupación de departamentos para la validación espacial)",
         "fuente": "DNP (2019), Bases del PND 2018-2022", "unidad": "Categoría", "periodicidad": "-", "cobertura": "100 % de municipios",
         "rezago_publicacion": 0, "rol": "contexto (validación espacial)", "transformacion": "6 bloques"},
    ])
    cols = ["nombre", "descripcion", "fuente", "unidad", "periodicidad", "cobertura", "rezago_publicacion", "rol", "transformacion"]
    pd.concat([extra.iloc[1:2], dic[cols], extra.iloc[[0, 2]]])[cols].to_csv(REPO / "docs" / "diccionario_datos.csv", index=False)

    print(embudo.to_string(index=False))
    print(aud[["variable", "pct_faltantes_2018_2024", "decision"]].to_string(index=False))
    print(cobertura.to_string(index=False))


if __name__ == "__main__":
    main()
