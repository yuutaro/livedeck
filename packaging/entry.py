"""PyInstaller entrypoint for LiveDeck (avoids relative-import issues with package __main__.py)."""

import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()
    from livedeck.__main__ import main

    raise SystemExit(main())
