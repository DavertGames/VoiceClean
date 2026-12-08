"""Entry point for PyInstaller builds (the package's __main__ uses relative imports)."""
import sys

from voiceclean.cli import main

if __name__ == "__main__":
    sys.exit(main())
