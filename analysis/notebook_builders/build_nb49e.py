# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49e: 49 (seed 2026) with a 2-epoch OCNLI encoder warm-up. See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "e"}, run_name="__main__")
