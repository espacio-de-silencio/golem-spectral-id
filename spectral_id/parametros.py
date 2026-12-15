from .rutas import CAL_CSV, DB_CSV


ADC_CEILING = 16383.0
OFFSET_DESCARGA_MS = 2.0
INTERVALO_IMPOSIBLE_MS = 50.0
AJUSTE_LLEGADA = True
TOLERANCIA_HUECO_MS = 0.25
INCERTIDUMBRE_TIEMPO_MS = 0.5
LAMPARA_MIN_FOTOS = 3
LAMPARA_MIN_SOBRE_MEDIANA = 0.5
LAMPARA_CV_MAX = 0.2

EXTRAP_NM_POR_NM = 0.0005
EXTRAP_PROBADO_NM = 45.0


DET = dict(
    baseline_window_px=101,
    k_height=4.0,
    k_prominence=3.0,
    min_distance_px=2,
    shoulders=True,
    k_shoulder=4.0,
    shoulder_excl_px=2,
    sat_level=ADC_CEILING,
    centro="gauss5",
    cabezas=True,
    snr_cabezas=8.0,
    max_cabezas=5,
    dbic_cabeza=6.0,
    ancho_min_rel=0.9,
    ancho_max_rel=1.8,
    suma_frames=True,
    chi_red_max_cabezas=3.0,
    frac_min_cabeza=0.10,
    error_forma=0.03,
)
SNR_MIN_FORMA = 12.0
ESP_RELOJ_PLASMA = "IRVISUV"
SOLAPE_PLASMA = 0.5
REL_MIN_LINEA_2PX = {"IR": 1.05}
PD_MIN_MS = 3.0
PD_RECORTE_MS = 8.0
VENTANA_FINAL_MS = (2.5, 1.0)
ANCHO_IMPULSO_REL = 0.7


TRAZAS = dict(max_dpx=1.5, max_gap=1)


CRUCE = dict(
    k_tol=3.0,
    f_res=0.1,
    ancla_snr_min=15.0,
    ancla_snr_min_otro=5.0,
    ancla_busqueda_nm=1.0,
    snr_esperado_min=10.0,
    snr_forzado_max=3.0,
    corr_min_frames=3,
    corr_confirma=0.5,
    corr_traza_min_frames=2,
    borde_px=20,
    ancla_otro_min_frames=2,
    min_anclas_sensibilidad=2,
    impulso_ancho_rel=0.7,
    impulso_ancho_snr_min=20.0,
)
COVERS_FRAC_FWHM = 0.25
FRAMES_LARGOS_MAX = 3


ANCLAS = dict(
    snr_min=20.0,
    min_frames=2,
    min_anclas=2,
    ventana_min_nm=0.25,
    margen_borde_px=40,
)
TARA_DIA_MIN_SHOTS = 3
DISP_MIN_NM = 0.003
EXTRAP_MAX_DIAS = 365
SIGMA_TARA_MIN_NM = 0.003
CONCUERDA_K = 3.0
LIMPIEZA_MIN_NM = 0.10
NO_CONCUERDAN_NM = 0.15
SESGO_MIN_DIAS = 5


ASIG = dict(
    k_sigma=3.0,
    min_ventana_nm=0.02,
    sesgo_desconocido_nm=0.10,
    densidad_ventana_nm=5.0,
    ek_max_eV=45.0,
    hermanas_dEk_eV=1.5,
    hermanas_frac_gA=0.3,
    max_hermanas=10,
    p_azar_una_hermana=0.01,
    margen_puntaje=2.0,
    min_lineas_ion_confirmado=2,
    bono_ion_confirmado=1.0,
    iones_previos=(),
    factor_sin_calibracion=3.0,
    contradiccion_dEk_eV=0.5,
    contradiccion_dlam_frac=0.05,
    p_azar_hermanas_max=0.05,
    ancho_aviso=1.5,
    snr_presente=3.0,
    snr_esperado_min=10.0,
    incluir_prohibidas=False,
    categorias_excluidas=("dudosa", "contradicha"),
)
ASIG_V2 = dict(
    ocupacion_nm=15.0,
    gas_automatico=True,
    ancho_max_asignar=2.0,
    hermana_requiere_peak=True,
    factor_ausencia_fuerte=30.0,
    elementos_excluidos=("Ne", "Hg"),
    snr_min_asignar=10.0,
    no_asignar_anchos=True,
    usar_lista_golem=True,
    lista_golem_csv="",
    tol_lista_golem_nm=0.05,
    bono_nivel_A=1.0,
    margen_evidencia=0.5,
    usar_lineas_guia=True,
    guia_margen_poblacion=30.0,
    guia_gA_min_rel=10.0,
    guia_dEk_eV=1.5,
    guia_dlam_frac=0.5,
    guia_max=5,
    usar_lambda_fina=True,
    snr_lambda_fina=4.0,
    sigma_fina_min_nm=0.02,
    k_acuerdo_fina=2.0,
    desplazamiento_robustez_nm=0.03,
    decisiones_robustas=True,
    usar_iones_frecuentes=True,
    frac_ion_frecuente=0.8,
    bono_ion_frecuente=1.0,
    castigo_nivel_C=1.0,
    contradiccion_misma_multiplicidad=True,
    ausencia_fuerte_dEk_eV=0.5,
    saturada_no_contradice=True,
    debil_contradice=True,
    debil_factor=100.0,
    snr_min_probable=0.0,
    snr_min_sin_multiplete=10.0,
    no_decidir_categorias=("coincidencia débil (las curvas no la respaldan) · con contradicción",),
    evaluar_dudosas_1frame=True,
)
TIEMPO = dict(usar=True, r_alto=0.98, r_bajo=0.5, bono=0.8, castigo=0.7, min_frames=6, snr_min_ref=8.0,
              snr_min_cand=5.0, sep_min_nm=1.5)
ASIG_TODOS = {**ASIG, **ASIG_V2}
SIGMA_LINEA_AVISO_NM = 0.025
IONES_EXCLUIDOS = ("D I",)


ANCHO_BULTO = 1.5
MAX_COMPONENTES = 6
TOL_EXTRA_NM = 0.05
FINO_FACTOR = 1.7
SNR_FINO = 5.0
SNR_FINO_DEBIL = 3.0
SNR_ANCHO = 12.0
T_I_MAX_EV = 15.0
DERIVA_MEZCLA = 3.0
MARGEN_NM = 2.5
INFLAR_ERROR = 1.2
CORR_NO_SEPARABLES = -0.6
FORMA = "instrumento"
RAZON_REGLA_ANCHO = {"Halpha": 1.16, "UV": 1.04}
FACTOR_ANCHO_PERFIL = {"IRVISUV": 0.81}
FACTOR_MEDIDO_NO_ADOPTADO = {"IR": 0.92, "VIS": 0.91, "Halpha": 0.73}

ANCHO_EXTRA = dict(usar=True, esps=("IRVISUV",), k_modelo=0.020, dchi=9.0, frac_inst=0.53,
                   impulsos=True)

RUIDO_FACTOR = {}
