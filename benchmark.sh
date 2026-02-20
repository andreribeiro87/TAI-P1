#!/usr/bin/env bash
# This file will receive a list of files or a dir to be compressed and a list of algorithms to be tested.
# It will run the compressor and decompressor for each algorithm and report the results.
#
# Usage:
#   ./benchmark.sh --files file1 file2 ... --algorithms alg1 alg2 ... [--output output_file] [--dir dir_to_compress]
#
# Supported algorithms: gzip, bzip2, xz, zstd, lz4, tai (custom)
#
# Report format:
# Algorithm | Orig Size | Comp Size | Ratio (b/sym) | Comp Time | Decomp Time
# ---------------------------------------------------------------------------

set -euo pipefail

# ── defaults ────────────────────────────────────────────────────────────────
FILES=()
ALGORITHMS=()
OUTPUT=""
DIR=""
TMPDIR_BENCH=$(mktemp -d /tmp/benchmark_XXXXXX)
trap 'rm -rf "$TMPDIR_BENCH"' EXIT

# ── argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
    --files)
        shift
        while [[ $# -gt 0 && "$1" != --* ]]; do
            FILES+=("$1")
            shift
        done
        ;;
    --algorithms)
        shift
        while [[ $# -gt 0 && "$1" != --* ]]; do
            ALGORITHMS+=("$1")
            shift
        done
        ;;
    --output)
        OUTPUT="$2"
        shift 2
        ;;
    --dir)
        DIR="$2"
        shift 2
        ;;
    *)
        echo "Unknown option: $1" >&2
        exit 1
        ;;
    esac
done

# ── collect files from --dir ──────────────────────────────────────────────────
if [[ -n "$DIR" ]]; then
    while IFS= read -r -d '' f; do
        FILES+=("$f")
    done < <(find "$DIR" -maxdepth 1 -type f -print0)
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "Error: no input files specified (use --files or --dir)." >&2
    exit 1
fi

if [[ ${#ALGORITHMS[@]} -eq 0 ]]; then
    ALGORITHMS=(gzip bzip2 xz zstd)
fi

# ── helpers ──────────────────────────────────────────────────────────────────

# elapsed_seconds <start_ns> <end_ns>
elapsed_s() {
    echo "scale=4; ($2 - $1) / 1000000000" | bc
}

# file size in bytes
fsize() { wc -c <"$1"; }

# bits-per-symbol  = (compressed_bytes * 8) / original_bytes
bps() {
    local orig=$1 comp=$2
    echo "scale=4; ($comp * 8) / $orig" | bc
}

# check_tool <tool>
check_tool() {
    command -v "$1" &>/dev/null || {
        echo "Warning: '$1' not found, skipping." >&2
        return 1
    }
}

# ── algorithm dispatch ────────────────────────────────────────────────────────
# compress <alg> <src> <dst>
do_compress() {
    local alg=$1 src=$2 dst=$3
    case "$alg" in
    gzip) gzip -k -f -9 -c "$src" >"$dst" ;;
    bzip2) bzip2 -k -f -9 -c "$src" >"$dst" ;;
    xz | lzma) xz -k -f -9 -c "$src" >"$dst" ;;
    zstd) zstd -q -19 -f -o "$dst" "$src" ;;
    lz4) lz4 -q -9 -f "$src" "$dst" ;;
    tai) "${SCRIPT_DIR}/target/release/tai-p1" compress "$src" "$dst" ;;
    *)
        echo "Unknown algorithm: $alg" >&2
        return 1
        ;;
    esac
}

# decompress <alg> <src> <dst>
do_decompress() {
    local alg=$1 src=$2 dst=$3
    case "$alg" in
    gzip) gzip -d -c "$src" >"$dst" ;;
    bzip2) bzip2 -d -c "$src" >"$dst" ;;
    xz | lzma) xz -d -c "$src" >"$dst" ;;
    zstd) zstd -q -d -f -o "$dst" "$src" ;;
    lz4) lz4 -q -d -f "$src" "$dst" ;;
    tai) "${SCRIPT_DIR}/target/release/tai-p1" decompress "$src" "$dst" ;;
    *)
        echo "Unknown algorithm: $alg" >&2
        return 1
        ;;
    esac
}

# required external tool for each algorithm
tool_for() {
    case "$1" in
    gzip) echo gzip ;;
    bzip2) echo bzip2 ;;
    xz | lzma) echo xz ;;
    zstd) echo zstd ;;
    lz4) echo lz4 ;;
    tai) echo "" ;; # handled separately
    esac
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── report setup ─────────────────────────────────────────────────────────────
SEP="+----------------------+----------+----------+-----------+--------------+--------------+"
HDR="| Algorithm            | Orig(B)  | Comp(B)  | Ratio b/s | Comp Time(s) | Decomp Time(s)|"

print_report_line() {
    printf "| %-20s | %8s | %8s | %9s | %12s | %13s |\n" \
        "$1" "$2" "$3" "$4" "$5" "$6"
}

output_lines=()
output_lines+=("$SEP")
output_lines+=("$HDR")
output_lines+=("$SEP")

echo ""
echo "$SEP"
echo "$HDR"
echo "$SEP"

# ── main loop ─────────────────────────────────────────────────────────────────
for FILE in "${FILES[@]}"; do
    if [[ ! -f "$FILE" ]]; then
        echo "Warning: '$FILE' is not a file, skipping." >&2
        continue
    fi

    ORIG_SIZE=$(fsize "$FILE")
    FNAME=$(basename "$FILE")

    echo ""
    echo "  File: $FILE  (${ORIG_SIZE} bytes)"
    echo ""

    FILE_HEADER="| File: $(basename "$FILE") (${ORIG_SIZE} B)"
    output_lines+=("$FILE_HEADER")

    for ALG in "${ALGORITHMS[@]}"; do

        # ── check tool availability ──────────────────────────────────────────
        TOOL=$(tool_for "$ALG")
        if [[ -n "$TOOL" ]] && ! check_tool "$TOOL"; then
            continue
        fi
        if [[ "$ALG" == "tai" ]]; then
            TAI_BIN="${SCRIPT_DIR}/target/release/tai-p1"
            if [[ ! -x "$TAI_BIN" ]]; then
                echo "  Warning: tai binary not found at $TAI_BIN, skipping." >&2
                continue
            fi
        fi

        COMP_FILE="${TMPDIR_BENCH}/${FNAME}.${ALG}.compressed"
        DECOMP_FILE="${TMPDIR_BENCH}/${FNAME}.${ALG}.decompressed"

        # ── compression timing ───────────────────────────────────────────────
        T_COMP_START=$(date +%s%N)
        if ! do_compress "$ALG" "$FILE" "$COMP_FILE" 2>/dev/null; then
            echo "  Error compressing with $ALG, skipping." >&2
            continue
        fi
        T_COMP_END=$(date +%s%N)

        COMP_SIZE=$(fsize "$COMP_FILE")
        COMP_TIME=$(elapsed_s "$T_COMP_START" "$T_COMP_END")
        RATIO=$(bps "$ORIG_SIZE" "$COMP_SIZE")

        # ── decompression timing ─────────────────────────────────────────────
        T_DECOMP_START=$(date +%s%N)
        if ! do_decompress "$ALG" "$COMP_FILE" "$DECOMP_FILE" 2>/dev/null; then
            echo "  Error decompressing with $ALG, skipping." >&2
            continue
        fi
        T_DECOMP_END=$(date +%s%N)
        DECOMP_TIME=$(elapsed_s "$T_DECOMP_START" "$T_DECOMP_END")

        # ── verify round-trip ────────────────────────────────────────────────
        if ! cmp -s "$FILE" "$DECOMP_FILE"; then
            echo "  Warning: round-trip verification FAILED for $ALG on $FNAME" >&2
        fi

        print_report_line "$ALG" "$ORIG_SIZE" "$COMP_SIZE" "$RATIO" "$COMP_TIME" "$DECOMP_TIME"
        output_lines+=("$(printf "| %-20s | %8s | %8s | %9s | %12s | %13s |" \
            "$ALG" "$ORIG_SIZE" "$COMP_SIZE" "$RATIO" "$COMP_TIME" "$DECOMP_TIME")")

        rm -f "$COMP_FILE" "$DECOMP_FILE"
    done
    echo "$SEP"
    output_lines+=("$SEP")
done

# ── write report to file (if requested) ──────────────────────────────────────
if [[ -n "$OUTPUT" ]]; then
    printf '%s\n' "${output_lines[@]}" >"$OUTPUT"
    echo ""
    echo "Report saved to: $OUTPUT"
fi
