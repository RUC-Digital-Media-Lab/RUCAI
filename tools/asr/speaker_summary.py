"""Seconds and turns per speaker in a transcript, and the first turns."""

import json
import sys
from collections import Counter

d = json.load(open(sys.argv[1]))
first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
secs, turns = Counter(), Counter()
for t in d["turns"]:
    secs[t["speaker"]] += t["end"] - t["start"]
    turns[t["speaker"]] += 1
print("speakers:", len(secs), "| turns:", len(d["turns"]), "| timing:", d.get("timing"))
for sp, s in secs.most_common():
    print("  %-9s %6.0f s  %3d turns" % (sp, s, turns[sp]))
for t in d["turns"][:first]:
    print("  [%5.0f-%5.0f] %-8s %s" % (t["start"], t["end"], t["speaker"], t["text"][:110]))
