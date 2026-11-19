# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46k: group W trained with reduce-on-plateau on a 5% held-out validation set (group T), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "k"}, run_name="__main__")
