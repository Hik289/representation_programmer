"""Locate external command-line tools.

Tools are looked up in the folder given by the REPPROG_TOOL_BIN environment variable if set,
otherwise on PATH (shutil.which). Nothing is hard-coded to a machine.
"""
import os
import shutil

TOOL_BIN = os.environ.get("REPPROG_TOOL_BIN", "")


def tool(name):
    if TOOL_BIN:
        p = os.path.join(TOOL_BIN, name)
        if os.path.exists(p):
            return p
    return shutil.which(name) or name
