import sys
from pathlib import Path

from srkit.cli import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.argv[1:] = ["--config", str(root / "config.example.toml"), "--host", "0.0.0.0"]
    main()
