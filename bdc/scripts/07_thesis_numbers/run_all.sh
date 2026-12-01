#!/bin/bash
# Draft 6 (26 Nov 2026): rebuild every number, table and figure of the draft 6 folder, then check the macros and build the PDF.
# The September builds in bdc/v2/sep2026_d6/ come from 05_september_build/run_build.sh (deterministic tie-break, Carlyle added;
# see bdc/v2/sep2026_d6/DEVIATIONS-2026-11-26.md); this script reads them and does not rebuild them.
# Usage: bash run_all.sh <draft6 folder> [scratch folder for the September reruns]
# Runs sequentially: 01_results_june.py rewrites two files in bdc/v2/ with identical content, so never run two copies at once.
_ROOT=${THESIS_DATA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}  # repo root
set -euo pipefail
OUT=$1; SCR=${2:-$(mktemp -d)}
B=$_ROOT/bdc/scripts
python3 $B/07_thesis_numbers/01_results_june.py "$OUT"                    # June 2026 results: numbers.tex, tables/, figures/ (draft 3 pipeline)
python3 $B/07_thesis_numbers/02_pap_checks.py "$OUT"         # numbers-pap.tex: checks listed in the plan (June data only)
python3 $B/07_thesis_numbers/03_september_numbers.py "$OUT" "$SCR"  # numbers-sep.tex: registered September statistics on the 26 Nov builds
python3 $B/07_thesis_numbers/04_label_numbers.py "$OUT"      # numbers-labels.tex: blind validation and open-model relabel
python3 $B/07_thesis_numbers/05_tables.py "$OUT"              # draft 4 tables and numbers-tab.tex
python3 $B/07_thesis_numbers/06_robustness_numbers.py "$OUT" "$SCR/d5tables"  # numbers-d5.tex on the 26 Nov builds
cp "$SCR"/d5tables/*.tex "$OUT/tables/"              # repo copy (27 Nov 2026): 09_tables_final.py reads tab_robust_more_d5.tex from here
python3 $B/07_thesis_numbers/07_june_checks.py "$OUT"             # numbers-d6.tex: new June checks (rank variants, root-3, Pluralsight, trims)
python3 $B/07_thesis_numbers/08_figures.py "$OUT"                # figures and numbers-d6fig.tex (iShares quarter-ends, histogram)
python3 $B/07_thesis_numbers/09_tables_final.py "$OUT"              # draft 6 tables and numbers-d6tab.tex
python3 $B/07_thesis_numbers/10_table_minus_signs.py "$OUT"              # tab_power_d6.tex (minus signs)
python3 $B/07_thesis_numbers/11_derived.py "$OUT"             # numbers-d6der.tex: word forms, unsigned forms, ratios, NAV scenario
python3 $B/07_thesis_numbers/12_check_macros.py "$OUT"
# The thesis text (main.tex) is not in this repository: put it in <draft6 folder> to build the PDF and the word count.
if [ -f "$OUT/main.tex" ]; then
(cd "$OUT" && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null)
python3 $B/07_thesis_numbers/13_wordcount.py "$OUT/main.pdf" "$OUT"   # numbers-wc.tex
(cd "$OUT" && latexmk -pdf -interaction=nonstopmode -g main.tex >/dev/null)
fi
sha256sum "$OUT"/numbers*.tex
