#!/bin/bash
# setup_fly.sh - kept because FLYING.md and older notes name it.
# The installer is one file for every machine now: ../install.sh, which
# detects a Raspberry Pi and installs from apt instead of building a venv.
exec bash "$(dirname "$0")/../install.sh" "$@"
