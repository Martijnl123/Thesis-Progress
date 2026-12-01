#!/bin/bash
# usage: run_build.sh <srcdir> <outdir> [--allow-sep2026]
_ROOT=${THESIS_DATA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}  # repo root
set -e
SRC=$1; OUT=$2; shift 2
mkdir -p $OUT
cd $_ROOT/bdc/scripts/05_september_build/registered_21nov
python3 $_ROOT/bdc/scripts/02_panel/01_load_sec.py $SRC $OUT/raw.parquet "$@"
python3 $_ROOT/bdc/scripts/02_panel/02_clean_positions.py $OUT/raw.parquet $OUT/debt.parquet
python3 $_ROOT/bdc/scripts/02_panel/03_pair_loans.py $OUT/debt.parquet $OUT 0.5
OUTV=$OUT python3 $_ROOT/bdc/scripts/05_september_build/registered_21nov/stable_key.py
OUTV=$OUT python3 $_ROOT/bdc/scripts/05_september_build/registered_21nov/build_panel.py
echo BUILD DONE
