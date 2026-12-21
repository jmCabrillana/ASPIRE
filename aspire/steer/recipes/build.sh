#!/bin/bash
# Build the curated RECIPE library from the latest agent library (session 11 curated arm). Same folder layout, so programs keep
# working; what is not a recipe (old programs, notebooks, task-specific variants, old knowledge notes) moves to archive/.
#   recipes/build.sh [SRC] [DST]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; STEER="$(dirname "$HERE")"
SRC="${1:-$STEER/outputs/compare/s11/steer_curated/library}"
DST="${2:-$STEER/outputs/libraries/recipes/library}"
rm -rf "$DST"; mkdir -p "$DST"
# operator-study adapters (atl_*, lim*) are left out: they were trained for measurements, not as entries
rsync -a --exclude __pycache__ --exclude "adapters/atl_*" --exclude "adapters/lim*" "$SRC/" "$DST/"
cd "$DST"; mkdir -p archive/programs archive/top archive/knowledge archive/notes
# programs: keep only the recipe reference programs and what they load
KEEP="plus_cam_pair2 plus_noise_pair plus_lang_kd3 dest_swap_kb kbdistil_swap2 place_bank8 place_bank7 place_bank lexedit_live
      xs8_pg adapter adapter_pg adapter_ra carry_handback4 cf_reach"
mv programs archive/programs/all; mkdir -p programs/candidates
cp -r archive/programs/all/templates programs/
for k in $KEEP; do cp "archive/programs/all/candidates/$k.py" programs/candidates/; done
# top level: keep only the two adaptation entries that are recipes (R08, R09)
for f in *.py; do case "$f" in adapt_routed.py|adapt_taskpath.py) ;; *) mv "$f" archive/top/;; esac; done
# knowledge and notes: move the prose, keep the data files that steerlib/tools load
mv knowledge/*.md archive/knowledge/; mv notes/*.md archive/notes/ 2>/dev/null || true
mkdir -p archive/notes/lab; find notes/lab -maxdepth 1 -type f ! -name "*.json" -exec mv {} archive/notes/lab/ \;
for d in notes/lab/*/; do [ -d "$d" ] && mv "$d" archive/notes/lab/; done
[ -f PLAYBOOK.md ] && mv PLAYBOOK.md archive/PLAYBOOK_s11.md
[ -f LITERATURE.md ] && mv LITERATURE.md archive/
mv README.md archive/README_s11.md; cp "$HERE/README_library.md" README.md; cp "$HERE/PLAYBOOK.md" PLAYBOOK.md; cp "$HERE/MODES.md" MODES.md; cp "$HERE/IDEAS_FROM_PAPERS.md" IDEAS_FROM_PAPERS.md; rm -rf recipes; cp -r "$HERE/recipes" recipes; mkdir -p tools/compiler; cp "$HERE"/compiler/*.py tools/compiler/
# R11 (found in the modes test, 2026-12-19): code from recipes/homing, weights from that run
cp "$HERE"/homing/{home_collect,home_train,start_poses}.py tools/; cp "$HERE"/homing/{home_lora2,home_teacher}.py programs/candidates/
cp "$STEER"/outputs/compare/modes/plain_robot/library/adapters/home_s1.{pt,json} adapters/
# R12-R20 (discovery runs, 2026-12-20): programs and helpers from recipes/discovery
cp "$HERE"/discovery/programs/*.py programs/candidates/; cp "$HERE"/discovery/steerlib/*.py steerlib/
mkdir -p directions; cp "$HERE"/discovery/directions/*.npy directions/ 2>/dev/null || echo "note: votemix_mu_spatial.npy missing, rebuild it for R19"
cp "$HERE"/discovery/tools/*.py tools/
cp "$HERE"/discovery/knowledge/*.npz knowledge/
echo "built $DST"; du -sh "$DST"; find "$DST" -path "$DST/archive" -prune -o -type f -name "*.md" -print | wc -l
