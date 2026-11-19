# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46l: group W with fixed early stopping (smoothed, min 1.5 epochs, patience 6; group J), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "s"}, run_name="__main__")
