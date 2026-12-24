"""Import shim: the prog folder keeps the weights tools in library/weights; older modules import them as recipes.weights.
Registers a 'recipes' package whose path is library/ (nothing is copied or linked on disk)."""
import sys, types
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
for p in (str(_ROOT), str(_ROOT / 'library')):
    if p not in sys.path:
        sys.path.insert(0, p)
if 'recipes' not in sys.modules:
    m = types.ModuleType('recipes'); m.__path__ = [str(_ROOT / 'library')]; sys.modules['recipes'] = m
