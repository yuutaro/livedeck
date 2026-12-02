"""PyInstaller entrypoint for LDC (avoids relative-import issues with package __main__.py)."""

from cheetsheet.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main())
