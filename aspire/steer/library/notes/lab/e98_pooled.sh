# E98: one pooled adapter over three learned skills (relabelled successes of 47, 72, 10_task 8)
F47=$(.venv/bin/python -c "import glob,numpy as np;print(' '.join(f for f in sorted(glob.glob('outputs/meta5/col/libero_90__47/episode_*.npz')) if np.load(f)['success']))")
F72=$(.venv/bin/python -c "import glob,numpy as np;print(' '.join(f for f in sorted(glob.glob('outputs/meta5/col/libero_90__72/episode_*.npz')) if np.load(f)['success']))")
F8=$(.venv/bin/python -c "import glob,numpy as np;print(' '.join(f for f in sorted(glob.glob('outputs/meta5/col/libero_10_task__8/episode_*.npz')) if np.load(f)['success']))")
ARGS=""
for f in $F47; do ARGS="$ARGS $f::pick up the cream cheese box and put it in the basket"; done
.venv/bin/python - "$F47" "$F72" "$F8" > outputs/meta5/ad/pooled_args.txt <<'PY'
import sys
L=["pick up the cream cheese box and put it in the basket","put the white mug on the plate","put the left moka pot on the stove"]
print("\n".join(f"{f}::{l}" for fs,l in zip(sys.argv[1:],L) for f in fs.split()))
PY
mapfile -t A < outputs/meta5/ad/pooled_args.txt
.venv/bin/python library/tools/distil.py --out outputs/meta5/ad/pooled3 --steps 600 "${A[@]}" 2>&1 | grep -E "saved|step 600"
