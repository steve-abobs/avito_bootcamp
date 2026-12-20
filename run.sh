#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
threads="${THREADS:-5}"
work="${WORK:-.work}"
stage="${1:-all}"
export OPENBLAS_NUM_THREADS=1

case "$stage" in
    verify) exec "$python_bin" verify.py ;;
    test) exec "$python_bin" -m unittest -v ;;
    all|predict|validate) ;;
    *) echo "Usage: bash run.sh [all|predict|validate|verify|test]" >&2; exit 2 ;;
esac

for table in catalog history requests requests_extra; do
    if [[ ! -f "data/$table.parquet" ]]; then
        "$python_bin" prepare.py
        break
    fi
done
mkdir -p "$work"
rustc --edition 2021 -O src/main.rs -o "$work/recommend"
"$python_bin" partition.py "$work"
"$work/recommend" "$work" align

if [[ "$stage" == validate ]]; then
    "$python_bin" benchmark.py validation --binary "$work/recommend" --work "$work" --threads "$threads"
    exit 0
fi
if [[ "$stage" == all ]]; then
    "$work/recommend" "$work" "$threads" train {1..14} > "$work/train.bin"
    "$python_bin" rank.py train --work "$work" --threads "$threads"
fi
"$python_bin" rank.py predict --work "$work" --threads "$threads"
"$python_bin" verify.py
