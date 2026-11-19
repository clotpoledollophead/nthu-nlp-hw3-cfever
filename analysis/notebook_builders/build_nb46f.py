# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46f: group W retrained with CFEVER learning rate 5e-5 instead of 2e-4 (group C), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "m"}, run_name="__main__")
