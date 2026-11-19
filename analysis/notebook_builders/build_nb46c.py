# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46c: Y retrained for 3 CFEVER epochs (group F), in place of Y on the 27b side of 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "y"}, run_name="__main__")
