import sys
from pathlib import Path

# The project scripts import each other as top-level modules from src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
