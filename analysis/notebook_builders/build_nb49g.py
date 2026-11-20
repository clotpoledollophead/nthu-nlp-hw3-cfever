# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49g: 49 (seed 2026) with an OCNLI + 121,628 CMNLI (no neutral; 1.5x 49f) encoder warm-up for 2 epochs. See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "g"}, run_name="__main__")
