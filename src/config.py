"""
Configuración común del proyecto.

La carpeta de datos se toma de la variable de entorno TFM_DATOS; si no está
definida, se usa la carpeta Datos/ en la raíz del repositorio. Dentro de ella:

    Datos/                     archivos originales descargados (sin modificar)
    Datos/procesados/          salidas intermedias del pipeline
    Datos/auditoria/           tablas de control y de resultados
    Datos/modelos/             modelos serializados y artefactos del tablero
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATOS = Path(os.environ.get("TFM_DATOS", REPO / "Datos")).resolve()
PROC = DATOS / "procesados"
AUD = DATOS / "auditoria"
MODELOS = DATOS / "modelos"
FIGURAS = DATOS / "figuras"
for _d in (PROC, AUD, MODELOS, FIGURAS):
    _d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42

# Periodo de la variable objetivo (población municipal DANE desde 2018) y particiones (apartado 5.5)
ANIO_INICIO, ANIO_FIN = 2018, 2025
ANIOS_VALIDACION = (2022, 2023, 2024)   # años objetivo t+1 de validación con ventana expansiva
ANIO_PRUEBA = 2025                      # año objetivo de la prueba final (evaluación única)
NIVELES = {0: "bajo", 1: "medio", 2: "alto"}

# Etiqueta adoptada (apartado 5.4): suavizado bayesiano empírico global de Marshall (1991)
UMBRAL_PEQUENO = 10_000                 # municipios pequeños: métricas reportadas por separado

# Nombres legibles de las variables (memoria, figuras y tablero)
ETIQUETAS = {
    "tasa_eb": "Tasa de homicidios (t)",
    "tasa_eb_t1": "Tasa de homicidios (t-1)",
    "rezago_espacial": "Tasa de homicidios de los vecinos (t)",
    "log_poblacion": "Población (log)",
    "pct_cabecera": "% población en cabecera",
    "log_densidad": "Densidad de población (log)",
    "tasa_hurto_personas": "Tasa de hurto a personas (log)",
    "tasa_violencia_interpersonal": "Tasa de violencia interpersonal (log)",
    "tasa_violencia_intrafamiliar": "Tasa de violencia intrafamiliar (log)",
    "tasa_delitos_sexuales": "Tasa de delitos sexuales (log)",
    "ipm_2018": "IPM 2018",
    "nbi_2018": "NBI 2018",
    "ipm_rural_2018": "IPM rural 2018",
    "miseria_2018": "% población en miseria 2018",
    "nbi_dependencia_2018": "NBI dependencia económica 2018",
    "nbi_inasistencia_2018": "NBI inasistencia escolar 2018",
    "nbi_hacinamiento_2018": "NBI hacinamiento 2018",
    "nbi_servicios_2018": "NBI servicios inadecuados 2018",
    "va_pc_relativo": "Valor agregado per cápita relativo (log)",
    "pct_va_primario": "% valor agregado primario",
    "pct_va_terciario": "% valor agregado terciario",
    "pct_hombres_jovenes": "% hombres de 14 a 28 años",
    "tasa_dependencia": "Tasa de dependencia",
    "ing_tributarios_pc_rel": "Ingresos tributarios per cápita relativos (log)",
    "dependencia_transferencias": "% ingresos corrientes por transferencias",
}


def etiqueta(v: str) -> str:
    return ETIQUETAS.get(v, v)


# Variables guardadas en escala logarítmica en el panel: transformación inversa para mostrarlas
LOG = {"log_poblacion", "log_densidad"}
LOG1P = {"tasa_hurto_personas", "tasa_violencia_interpersonal", "tasa_violencia_intrafamiliar",
         "tasa_delitos_sexuales", "va_pc_relativo", "ing_tributarios_pc_rel"}


def valor_original(v: str, x):
    import numpy as np
    if v in LOG:
        return np.exp(x)
    if v in LOG1P:
        return np.expm1(x)
    return x


def etiqueta_original(v: str) -> str:
    return etiqueta(v).replace(" (log)", "")
