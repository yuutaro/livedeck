"""PyInstaller entrypoint for LiveDeck (avoids relative-import issues with package __main__.py)."""

from livedeck.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main())
