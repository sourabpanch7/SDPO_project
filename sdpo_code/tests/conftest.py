import sys
from pathlib import Path

# Make `import sdpo_code` work when running `pytest` from the repository or the sdpo_code folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
