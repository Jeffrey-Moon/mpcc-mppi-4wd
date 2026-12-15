#!/usr/bin/env bash
# Build the slides and copy them to the class folder.
set -e
cd "$(dirname "$0")"
latexmk -g -pdf -interaction=nonstopmode slides.tex >/dev/null 2>&1 || { grep -A3 "^!" slides.log; exit 1; }
grep -E "Overfull|undefined" slides.log || true
cp slides.pdf ~/workspace/classes/0_meam5170_fall2026/final_project/group_15_slides_f26.pdf
echo "built and copied: group_15_slides_f26.pdf"
