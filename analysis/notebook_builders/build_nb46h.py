# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 46h: group W retrained with full fine-tuning instead of LoRA, lr 2e-5 (group Q), in place of W in 29e's rule. See build_nb41.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb41.py")), init_globals={"VARIANT": "f"}, run_name="__main__")
