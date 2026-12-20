import os
from pathlib import Path

# Keep downloaded checkpoints (~1-2.5 GB each) in the project folder, not on the system drive, unless
# the user chose a cache location. Here because every entry point imports src before transformers.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
