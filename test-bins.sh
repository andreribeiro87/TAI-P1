#!/bin/bash

declare -a bins=(
    "18"
    "19"
    "20"
    "21"
)

declare -a files=(
    "data/A"
    "data/B"
    "data/C"
    "data/D"
    "data/E"
    "data/F"
    "data/G"
    "data/H"
)

for bin in "${bins[@]}"; do
    echo -e "\n\n\n==============\nTesting bin ${bin}\n=============="
    for file in "${files[@]}"; do
        echo -e "\n\n-> Testing file $file"
        ./target/release/G1-V${bin}-C "${file}" "${file}.enc"
        ./target/release/G1-V${bin}-D "${file}.enc" "${file}.dec"
        cmp "${file}" "${file}.dec"
    done
done
