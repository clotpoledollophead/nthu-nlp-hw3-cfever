# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46i: group W with CHEF added to the OCNLI warm-up (group G), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "c"}, run_name="__main__")
