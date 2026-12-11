"""Allow running with `python3 -m dup_img`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
