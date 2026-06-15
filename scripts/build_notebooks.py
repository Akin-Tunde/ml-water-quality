"""Build the six analysis notebooks from a cell list definition.

Each notebook is a list of cells; each cell is a dict with ``kind`` in
``{"md", "code"}`` and ``source`` as a string (may contain \n). Output is
standard Jupyter notebook JSON (nbformat v4, Python 3 kernel).
"""
import json
import pathlib

NOTEBOOKS_DIR = pathlib.Path(__file__).resolve().parent.parent / "notebooks"


def _cell(kind, source):
    return {
        "cell_type": kind,
        "execution_count": None,
        "metadata": {},
        "source": [ln + "\n" for ln in source.rstrip().split("\n")],
    }


def write_notebook(name, cells):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": [
            _cell("markdown", c[1]) if c[0] == "md" else _cell("code", c[1])
            for c in cells
        ],
    }
    out = NOTEBOOKS_DIR / name
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print("wrote", out)


def build_all():
    from notebook_defs import NOTEBOOKS
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        write_notebook(name, cells)


if __name__ == "__main__":
    build_all()
