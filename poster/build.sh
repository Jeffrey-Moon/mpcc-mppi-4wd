#!/usr/bin/env bash
# Crop the REV11 photo (if any), build the poster, copy it to the class folder.
set -e
cd "$(dirname "$0")"
ls media/*.{png,jpg,jpeg,webp,PNG,JPG,JPEG} >/dev/null 2>&1 && ../.venv/bin/python prep_photo.py
latexmk -g -pdf -interaction=nonstopmode poster.tex >/dev/null 2>&1 || { grep "^!" poster.log; exit 1; }
cp poster.pdf ~/workspace/classes/0_meam5170_fall2026/final_project/group_15_poster_f26.pdf
echo "built and copied: group_15_poster_f26.pdf"
