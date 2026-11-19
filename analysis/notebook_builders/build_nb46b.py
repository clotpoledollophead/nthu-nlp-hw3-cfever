# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46b: group W retrained for 3 CFEVER epochs instead of 2 (group Z), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "e"}, run_name="__main__")
