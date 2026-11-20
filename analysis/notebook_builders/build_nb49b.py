# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49b: seed check of 49 (encoders with the OCNLI warm-up without neutral, seed 2027). See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "b"}, run_name="__main__")
