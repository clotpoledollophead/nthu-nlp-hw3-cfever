# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46e: group W retrained with CFEVER learning rate 1e-4 instead of 2e-4 (group O), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "l"}, run_name="__main__")
