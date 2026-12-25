"""Entry point: py -3 D:\\YB\\pipeline\\yb.py <command> (or yb.cmd)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yb_pipeline.cli import main  # noqa: E402

if __name__ == "__main__":  # helper processes of a pool import this file again and must not run the command
    raise SystemExit(main())
