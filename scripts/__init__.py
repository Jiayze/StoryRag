"""Command-line tools and compatibility imports for local evaluation scripts."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[1] / "eval" / "runners"))
