#!/bin/bash
# Compiles both reports (in this folder; needs pdflatex)
cd "$(dirname "$0")"
for m in joint perlayer; do f=abstract_sentence_report_${m}training; for k in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error $f.tex > /dev/null; done; grep -E "^!|undefined|Output written" $f.log; done
