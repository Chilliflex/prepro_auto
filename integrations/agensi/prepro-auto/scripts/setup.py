#!/usr/bin/env python3
"""Standalone setup entry point; requires Python 3.10+ and explicit workspace."""
import sys
from prepro_auto_agent import main

if __name__ == "__main__":
    # Let the shared parser keep the same validation and command behaviour.
    argv = sys.argv[1:]
    global_args, setup_args = [], []
    i = 0
    while i < len(argv):
        if argv[i] in ("--workspace", "--timeout") and i + 1 < len(argv):
            global_args.extend(argv[i:i + 2])
            i += 2
        else:
            setup_args.append(argv[i])
            i += 1
    sys.argv[1:] = global_args + ["setup"] + setup_args
    raise SystemExit(main())
