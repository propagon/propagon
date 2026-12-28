#!/usr/bin/env bash
# Checks an image: docker/check.sh IMAGE [VERSION] [docker run options, such as --platform linux/arm64]
set -euo pipefail
image=$1 version=${2:-} options=("${@:3}")
work=$(mktemp -d)
run() { docker run --rm "${options[@]}" --user "$(id -u):$(id -g)" -v "$work:/work" "$image" "$@"; }
got=$(run propagon version)
echo "propagon $got"
if [ -n "$version" ] && [ "$got" != "$version" ]; then echo "the image should have $version"; exit 1; fi
# a setup file in the mounted folder, with its results next to it
run propagon example > "$work/setup.toml"
run propagon run setup.toml --out results
[ -n "$(ls "$work/results")" ] || { echo "no results in the mounted folder"; exit 1; }
# the compiled ray tracer, and the packages for cities and pictures
run python -c "
import numpy as np, matplotlib, yaml, pyarrow, shapely
import propagon as pg
from propagon.kernels import HAVE_NUMBA
assert HAVE_NUMBA
x = np.linspace(-50, 50, 5)
pg.coverage_map(pg.Site([0, 0, 10.0]), x, x, scene=pg.city_grid(2, 2))
"
rm -rf "$work"
echo "the image works"
