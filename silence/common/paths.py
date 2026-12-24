"""The only place that knows where things live."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DIALOGUES = DATA / "dialogues"
RUNS = ROOT / "runs"
ANNOTATION = ROOT / "annotation"
CONFIGS = ROOT / "configs"
PROMPTS = ROOT / "prompts"
PAPER_TABLES = ROOT / "paper" / "tables"
