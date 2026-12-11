#!/usr/bin/env python3
"""Indents JSON fixture files in place, keeping arrays of numbers (expert
counts, per-layer values) on one line so the files stay small and diffable.

Usage: format_fixtures.py FILE.json...
"""
import json
import re
import sys

SCALARS = re.compile(r"\[\s*((?:-?[\d.eE+-]+|null|true|false)(?:,\s*(?:-?[\d.eE+-]+|null|true|false))*)\s*\]")


def main():
    for path in sys.argv[1:]:
        with open(path) as f:
            data = json.load(f)
        text = json.dumps(data, indent=2, ensure_ascii=False)
        text = SCALARS.sub(lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)
        with open(path, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
