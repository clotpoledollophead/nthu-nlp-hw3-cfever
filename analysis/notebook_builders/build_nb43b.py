# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 43b. See build_nb43.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb43.py")), init_globals={"VARIANT": "b"}, run_name="__main__")
