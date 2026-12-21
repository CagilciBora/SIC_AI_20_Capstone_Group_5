#!/usr/bin/env bash
# Assemble the files a Hugging Face Space needs into one folder:
#
#     bash scripts/build_space.sh <folder>
#
# The folder then holds the app, the package it imports, the data it reads and
# a Dockerfile. Copy it into a clone of the Space and push, or let the daily
# workflow upload it (see docs/deployment.md).
set -eu
cd "$(dirname "$0")/.."
target="${1:?usage: build_space.sh <folder>}"
mkdir -p "$target/app" "$target/src"
rm -rf "$target/app/data" "$target/src/reservoir"
cp app/streamlit_app.py "$target/app/"
cp -r app/data "$target/app/data"
cp -r src/reservoir "$target/src/reservoir"
find "$target/src" -name "__pycache__" -type d -exec rm -rf {} +
cp requirements.txt "$target/"
cp deploy/space/Dockerfile deploy/space/README.md "$target/"
echo "Space files written to $target"
