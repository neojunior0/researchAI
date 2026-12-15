#!/bin/sh
# Build main.pdf (needs lualatex, bibtex; fonts are read from ./fonts)
set -e
cd "$(dirname "$0")"
lualatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
lualatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
lualatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
