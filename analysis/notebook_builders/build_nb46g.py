# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46g: group W retrained with LoRA rank 64 / alpha 128 instead of 16 / 32 (group I), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "r"}, run_name="__main__")
