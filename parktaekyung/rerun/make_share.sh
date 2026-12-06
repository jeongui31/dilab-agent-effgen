#!/usr/bin/env bash
# Packs the team-run code, settings and run records into effGen_parktaekyung.zip.
#   bash rerun/make_share.sh            (from ~/effgen/effgen_3b_kit)
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=effGen_parktaekyung
OUT=share/$NAME
rm -rf "$OUT" && mkdir -p "$OUT/rerun"
cp components_on.py "$OUT/"
cp rerun/run_one.py rerun/make_team_samples.py rerun/check_team.py rerun/collect_records.py "$OUT/rerun/"
.venv-effgen/bin/python rerun/collect_records.py --out "$OUT/run_records" --markdown share/results_table.md
.venv-effgen/bin/python - "$OUT/README.md" <<'PY'
import sys
from pathlib import Path
readme = Path("rerun/share_README.md").read_text(encoding="utf-8")
table = Path("share/results_table.md").read_text(encoding="utf-8")
Path(sys.argv[1]).write_text(readme.replace("<!-- RESULTS -->", table.rstrip()), encoding="utf-8")
PY
(cd share && rm -f "$NAME.zip" && ../.venv-effgen/bin/python -m zipfile -c "$NAME.zip" "$NAME")
echo "wrote share/$NAME.zip"; (cd share && ../.venv-effgen/bin/python -m zipfile -l "$NAME.zip")
cat share/results_table.md
