# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 49a: 49 (seed 2026) with FGM adversarial training (word-embedding perturbation, epsilon 1.0) during CFEVER training. See build_nb49.py."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("build_nb49.py")), init_globals={"VARIANT": "a"}, run_name="__main__")
