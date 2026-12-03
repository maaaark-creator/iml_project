#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
archive="$project_root/data/archive/01-quickdraw-345.zip"
destination="$project_root/data/raw"
categories="$project_root/selected_categories.txt"

if [[ ! -f "$archive" ]]; then
  echo "Archive not found: $archive" >&2
  exit 1
fi

mkdir -p "$destination"
while IFS= read -r category; do
  [[ -z "$category" ]] && continue
  unzip -j -o "$archive" "$category.ndjson.gz" -d "$destination" >/dev/null
  echo "extracted: $category.ndjson.gz"
done < "$categories"

echo "Selected data are ready in $destination"

