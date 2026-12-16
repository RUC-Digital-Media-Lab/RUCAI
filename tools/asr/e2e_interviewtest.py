"""End-to-end run of /interviewtest against a running server: log in, wait
for the theory text, upload a recording, wait for the transcript, name the
speakers, index, analyse and ask one question. Prints timings and results.

    python e2e_interviewtest.py http://127.0.0.1:8099 <password> <audio> [speakers] [names...]
"""

import sys
import time

import httpx

base, password, audio = sys.argv[1], sys.argv[2], sys.argv[3]
speakers = int(sys.argv[4]) if len(sys.argv) > 4 else 0
names = sys.argv[5:]
c = httpx.Client(base_url=base, timeout=900)
r = c.post("/interviewtest/api/login", json={"username": "interviewtest", "password": password})
print("login", r.status_code)

t0 = time.time()
while True:
    state = c.get("/interviewtest/api/state").json()
    if state["theory"] and state["theory"][0]["chunks"] > 0:
        break
    if time.time() - t0 > 300:
        sys.exit("theory never arrived")
    time.sleep(3)
print("theory:", state["theory"], "after %.0fs" % (time.time() - t0))

t0 = time.time()
with open(audio, "rb") as f:
    rec_id = c.post("/interviewtest/api/recordings", files={"file": (audio.split("/")[-1], f)}, data={"speakers": str(speakers)}).json()["id"]
while True:
    rec = c.get(f"/interviewtest/api/recordings/{rec_id}").json()["recording"]
    if rec["status"] in ("done", "failed"):
        break
    time.sleep(2)
print("transcription:", rec["status"], rec.get("message"), "%.0fs" % (time.time() - t0), rec.get("timing"), rec.get("error", "")[-300:])
if rec["status"] != "done":
    sys.exit(1)

data = c.get(f"/interviewtest/api/recordings/{rec_id}").json()["transcript"]
labels = list(data["speakers"])
for label, name in zip(labels, names):
    data["speakers"][label] = name
answerer = labels[-1] if labels else None
r = c.put(f"/interviewtest/api/recordings/{rec_id}/transcript", json={"speakers": data["speakers"], "turns": data["turns"], "answerer": answerer})
print("save", r.status_code, "speakers", data["speakers"], "answerer", answerer)
r = c.post(f"/interviewtest/api/recordings/{rec_id}/index")
print("index", r.status_code, r.json())

t0 = time.time()
r = c.post("/interviewtest/api/analyse", json={"recording_id": rec_id, "theory_document_id": state["theory"][0]["id"]})
body = r.json()
print("analyse", r.status_code, "%.0fs" % (time.time() - t0), "unverified quotes:", body.get("unverified_quotes"))
print("----- ANALYSIS -----")
print(body.get("answer", body)[:4000])

t0 = time.time()
r = c.post("/interviewtest/api/chat", json={"message": "Hvad er en aktørforskydning, og er der et eksempel i optagelsen?"})
body = r.json()
print("----- CHAT (%.0fs) -----" % (time.time() - t0))
print(body.get("answer", body)[:1500])
print("sources:", body.get("sources"))
print("RECORDING_ID", rec_id)
