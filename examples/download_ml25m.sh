#!/usr/bin/env bash
# Fetch MovieLens-25M (GroupLens) for the CALISSTA genre-calibration example.
# Usage:  ./download_ml25m.sh [dest_dir]   (default: data/ML-25M)
# You accept GroupLens' license by downloading; the data is not redistributed here.
set -euo pipefail

DEST="${1:-data/ML-25M}"
URL="https://files.grouplens.org/datasets/movielens/ml-25m.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading MovieLens-25M -> ${DEST}"
mkdir -p "$(dirname "$DEST")"

if command -v curl >/dev/null 2>&1; then
    curl -L -o "${TMP}/ml25m.zip" "$URL"
else
    wget -O "${TMP}/ml25m.zip" "$URL"
fi

unzip -oq "${TMP}/ml25m.zip" -d "$TMP"
rm -rf "$DEST"
mv "${TMP}/ml-25m" "$DEST"
echo "Done — ratings.csv and movies.csv are in ${DEST}"
