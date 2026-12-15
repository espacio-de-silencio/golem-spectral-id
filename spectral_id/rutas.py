from pathlib import Path

PAQUETE = Path(__file__).resolve().parent
TABLAS = PAQUETE / "tablas"

CAL_CSV = TABLAS / "calibracion" / "calibration_golem_recalibrada.csv"
SHOTS_LAMPARA_CSV = TABLAS / "calibracion" / "shots_lampara.csv"
ANCHO_LOCAL_CSV = TABLAS / "calibracion" / "ancho_instrumento_local.csv"
PERFIL_CSV = TABLAS / "calibracion" / "perfil_instrumento.csv"
IMPULSOS_LINEAS_CSV = TABLAS / "calibracion" / "impulsos_que_son_lineas.csv"
ANCHO_MOMENTO_CSV = TABLAS / "calibracion" / "ancho_instrumento_momento.csv"
FORMA_PLASMA_CSV = TABLAS / "calibracion" / "forma_plasma.csv"

TARAS_SHOT_CSV = TABLAS / "tara" / "taras_por_shot.csv"
DERIVA_CSV = TABLAS / "tara" / "deriva_lenta.csv"
ANCLAS_CSV = TABLAS / "tara" / "anclas.csv"
SESGO_CSV = TABLAS / "tara" / "sesgo_anclas.csv"
ERROR_CENTRO_CSV = TABLAS / "tara" / "error_centro.csv"

DB_CSV = TABLAS / "lineas" / "lineas_db.csv"
GOLEM_CSV = TABLAS / "lineas" / "lineas_golem_oficial.csv"
GOLEM_XLSX = TABLAS / "lineas" / "spectral line ID.xlsx"
