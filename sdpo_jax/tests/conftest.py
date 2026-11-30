import sys
from pathlib import Path

# Make `import sdpo` work when running `pytest` from the sdpo_jax folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
