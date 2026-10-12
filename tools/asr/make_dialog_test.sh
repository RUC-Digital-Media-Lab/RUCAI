#!/bin/bash
# Builds a test recording with two known voices, alternating every 30 s, from
# public-domain LibriVox readings on Wikimedia Commons. Used to check that
# speaker separation works before trying a real interview.
set -e
cd "${1:-$HOME/rucai-asr/testaudio}"
UA="RUCAI-interviewtest/0.1 (frmohe@ruc.dk)"
get() { [ -s "$2" ] || curl -sL -A "$UA" -o "$2" "https://commons.wikimedia.org/wiki/Special:FilePath/$1"; }
get "Guldhornene,_LibriVox,_Anders_Ø._Kristensen.ogg" guldhornene_anders.ogg
get "Flugten_til_Amerika_af_Christian_Winther_(LibriVox).ogg" flugten_1.ogg
get "Flugten_til_Amerika_af_Christian_Winther_(LibriVox_2).ogg" flugten_2.ogg
for f in guldhornene_anders.ogg flugten_1.ogg flugten_2.ogg; do
  echo "$f $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")s"
done
# A = Anders Ø. Kristensen (Guldhornene), B = the reader of Flugten til Amerika.
B="${2:-flugten_1.ogg}"
rm -f part*.wav list.txt
i=0
for start in 0 30 60 90 120 150; do
  if [ $((i % 2)) -eq 0 ]; then src=guldhornene_anders.ogg; else src="$B"; fi
  ffmpeg -loglevel error -y -ss "$start" -t 30 -i "$src" -ac 1 -ar 16000 "part$i.wav"
  echo "file part$i.wav" >> list.txt
  i=$((i+1))
done
ffmpeg -loglevel error -y -f concat -safe 0 -i list.txt -c copy dialog_test.wav
echo "dialog_test.wav: A (Guldhornene) and B ($B) alternate every 30 s"
