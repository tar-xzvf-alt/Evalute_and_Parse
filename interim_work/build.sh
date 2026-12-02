#!/usr/bin/env bash
# Build from any working directory; publish the PDF only after latexmk succeeds.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
latexmk -pdf main.tex
cp -- build/main.pdf main.pdf
