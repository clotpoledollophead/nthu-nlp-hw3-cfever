# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49s: 49 (seed 2026) with SWA: the CFEVER final-epoch weights averaged (snapshot every 1000 batches + final). See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "s"}, run_name="__main__")
