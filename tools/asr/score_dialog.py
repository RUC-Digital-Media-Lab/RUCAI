"""Scores speaker separation on the alternating test file: the voice changes
every 30 seconds (reader A, then B, then A ...). Scored second by second."""

import json
import sys
from collections import Counter

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "dialog_test.json"))
print("timing", d["timing"], "speakers", list(d["speakers"]))
overlap = Counter()
for t in d["turns"]:
    print("%6.1f-%6.1f  %-8s %s" % (t["start"], t["end"], t["speaker"], t["text"][:80]))
    for w in range(0, 360, 30):
        a, b = max(t["start"], w), min(t["end"], w + 30)
        if b > a:
            overlap[(t["speaker"], "A" if (w // 30) % 2 == 0 else "B")] += b - a
best = {}
for (label, truth), secs in sorted(overlap.items(), key=lambda kv: -kv[1]):
    best.setdefault(label, truth)
right = sum(s for (label, truth), s in overlap.items() if best.get(label) == truth)
total = sum(overlap.values())
print("speaker labels -> readers:", best)
print("seconds correctly attributed: %.0f of %.0f (%.0f%%)" % (right, total, 100 * right / max(total, 1)))
