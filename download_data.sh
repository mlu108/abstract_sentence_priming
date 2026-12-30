#!/bin/bash
# Downloads the English treebanks (Universal Dependencies) at the exact versions we used, about 60 MB, and checks them.
#   bash download_data.sh          treebanks (needed for training and all experiments, not for using the probe)
#   bash download_data.sh text     also the raw web text (300 MB), only needed to rebuild the training pairs from scratch
set -e; cd "$(dirname "$0")"; mkdir -p external_data/ud_english_ewt external_data/ud_english_more
get() { [ -s "$3" ] || curl -fsSL --retry 3 -o "$3" "https://raw.githubusercontent.com/UniversalDependencies/UD_English-$1/$2/$4"; }
for p in train dev test; do
  get EWT 491be069d36e378f67c29f183699eea88308ea42 external_data/ud_english_ewt/en_ewt-ud-$p.conllu en_ewt-ud-$p.conllu
  get GUM 8e168382a25686ca6253deb7c4ef839494ddb154 external_data/ud_english_more/en_gum-$p.conllu en_gum-ud-$p.conllu
  get LinES a4d79cb15c8a9a592ebf90cfa3359a77c9c78909 external_data/ud_english_more/en_lines-$p.conllu en_lines-ud-$p.conllu
  get ParTUT 2aca171164c5fde639d66dcdf8d58dbbcd3b68cf external_data/ud_english_more/en_partut-$p.conllu en_partut-ud-$p.conllu
done
get PUD a697bab43d4111073356de0df5802488bca3de7e external_data/ud_english_more/en_pud-test.conllu en_pud-ud-test.conllu
get GENTLE 037afb48d55760165d77e56f8a7f62d826f9dcfb external_data/ud_english_more/en_gentle-test.conllu en_gentle-ud-test.conllu
sha256sum --quiet -c data/treebanks.sha256 && echo "treebanks: all files are identical to ours"
if [ "$1" = text ]; then
  [ -s data/owt.parquet ] || curl -fL --retry 3 -o data/owt.parquet "https://huggingface.co/datasets/Elriggs/openwebtext-100k/resolve/2b7bfd980d5227806de62ac735f40712a4881273/data/train-00000-of-00001-10a4de027237eace.parquet"
  echo "0091eb3bf33f8ce0896c8d5f0109672c4ed33dfd5ea52d5d13a172c6a5e50073  data/owt.parquet" | sha256sum -c
fi
