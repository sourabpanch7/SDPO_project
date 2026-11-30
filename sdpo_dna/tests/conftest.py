import sys
from pathlib import Path

# Make `import sdpo_dna` work when running `pytest` from the repository or the sdpo_dna folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
