"""Centralized paths so we never hardcode them in notebooks/scripts."""
from pathlib import Path

PROJECT_ROOT = Path(r"D:\post_doc\arctic_ships")

RAW_ARCTIC_DIR = PROJECT_ROOT / "S-AIS Data (SPIRE)" / "S-AIS Raw Ship Locations per Sec-Min (2011-2022)" / "S-AIS Arctic"
RAW_ANTARCTIC_DIR = PROJECT_ROOT / "S-AIS Data (SPIRE)" / "S-AIS Raw Ship Locations per Sec-Min (2011-2022)" / "S-AIS Antarctic"
PROCESSED_DIR = PROJECT_ROOT / "S-AIS Data (SPIRE)" / "S-AIS All Files 2011-2022 (processed by Adrian)"
STATIC_CSV = PROCESSED_DIR / "static_data_sais_N60_2011-2022.csv"
TRACKLINES_GDB = PROCESSED_DIR / "Arctic_2011_to_2022_tracklines.gdb"
EEZ_GDB = PROCESSED_DIR / "EEZ_HighSeas_N60_SAIS_2011to2019_2021to2022.gdb"

DATA_DIR = PROJECT_ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"        # cleaned position records, partitioned by year/month
INTERIM_DIR = DATA_DIR / "interim"        # one-off summaries / sanity-check outputs
REPORTS_DIR = PROJECT_ROOT / "reports"

ZIP_PASSWORD = b"CASTNet20200313"
