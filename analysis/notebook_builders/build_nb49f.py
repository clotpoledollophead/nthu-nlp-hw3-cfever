# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49f: 49 (seed 2026) with an OCNLI + 70,000 CMNLI (no neutral) encoder warm-up for 2 epochs. See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "f"}, run_name="__main__")
