"""
Smoke tests — run without GPU, torch, whisperx or pyannote (they are stubbed).

    pip install fastapi httpx python-multipart pyyaml watchdog pandas
    python tests/smoke_test.py

Covers timecodes (incl. drop-frame), language detection, batch language,
job queue attempts/heartbeat, worker, stuck-job detection, watchfolder
outputs and the web API (login, upload checks, webhook).
"""
import base64, os, sys, tempfile, time, types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp())
os.environ["CONFIG_PATH"] = str(TMP / "none.yaml")      # defaults
os.environ["OUTPUT_DIR"] = str(TMP / "out")
os.environ["WEB_USER"] = "u"; os.environ["WEB_PASSWORD"] = "p"
os.environ["WEBHOOK_SECRET"] = "s3cret"

# ── stubs for torch / whisperx / pyannote ──
torch = types.ModuleType("torch")
torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, synchronize=lambda: None)
torch.device = lambda d: d
sys.modules["torch"] = torch
wx = types.ModuleType("whisperx"); sys.modules["whisperx"] = wx
pa = types.ModuleType("pyannote"); pa_audio = types.ModuleType("pyannote.audio")
pa_audio.Pipeline = object; sys.modules["pyannote"] = pa; sys.modules["pyannote.audio"] = pa_audio
sys.path.insert(0, str(REPO))

import settings
settings.cfg.runtime.output_dir = str(TMP / "out")
import transcribe as T

fails = 0
def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails += 1

# ── Timecodes ──
check("fps from video stream", T._detect_fps({"streams": [{"codec_type": "audio", "r_frame_rate": "0/0"},
                                                          {"codec_type": "video", "r_frame_rate": "30000/1001"}]}) - 29.97 < 0.01)
check("fps fallback 25", T._detect_fps({}) == 25.0)
for nominal in (30, 60):
    ok = all(T._tc_to_frames(T._parse_timecode(T._frames_to_tc(f, nominal, True))[:4], nominal, True) == f
             for f in range(0, nominal * 60 * 25, 7))
    check(f"drop-frame roundtrip @{nominal}", ok)
check("DF skips ;00 and ;01 at minute 1", T._frames_to_tc(1800, 30, True) == "00:01:00;02")
check("DF keeps ;00 at minute 10", T._frames_to_tc(17982, 30, True) == "00:10:00;00")
check("DF 1 h of 29.97 = 01:00:00;00", T._frames_to_tc(107892, 30, True) == "01:00:00;00")
meta = {"format": {"tags": {"timecode": "10:00:00;00"}, "duration": "3600"},
        "streams": [{"codec_type": "video", "r_frame_rate": "30000/1001"}]}
info = T.extract_timecode_info("x", meta)
check("DF detected from ';'", info["drop_frame"] and info["nominal_fps"] == 30)
check("DF 1 h real time later = 11:00:00;00", T.format_timestamp(3600.0, info) == "11:00:00;00")
meta25 = {"format": {"tags": {"timecode": "01:00:00:00"}}, "streams": [{"codec_type": "video", "r_frame_rate": "25/1"}]}
info25 = T.extract_timecode_info("x", meta25)
check("25 fps NDF", T.format_timestamp(1.48, info25) == "01:00:01:12")
check("no TC -> HH:MM:SS", T.format_timestamp(65, T.extract_timecode_info("x", {})) == "00:01:05")

# ── language detection: uses detect_language, not a full pass ──
class M:
    calls = []
    def detect_language(self, audio): return "de"
    def transcribe(self, audio, **kw): M.calls.append(len(audio)); return {"language": "en"}
check("detect_language used", T._detect_language(M(), [0] * 10) == "de" and M.calls == [])
class M2(M):
    def detect_language(self, audio): raise AttributeError("x")
check("fallback uses only 30 s", T._detect_language(M2(), [0] * (16000 * 120)) == "en" and M.calls == [16000 * 30])

# ── batch language passed through ──
seen = {}
def fake_pipeline(fp, lang, report=None):
    seen["lang"] = lang
    return [{"speaker": "SPEAKER_00", "text": "hallo", "start": 0.0}], lang or "en"
T._run_pipeline = fake_pipeline
T._ffprobe_meta = lambda fp: {"format": {"duration": "2"}}
card = TMP / "card01"; card.mkdir()
(card / "a.mxf").write_bytes(b"x")
out = T.batch_transcribe(str(card), str(TMP / "b.txt"), language="es")
check("batch uses job language", seen["lang"] == "es" and "es" in out.read_text())

# ── jobstore ──
import jobstore as J
J.init_db()
J.submit_job("j1", "f.mp3", "/x", source="upload")
j = J.claim_next_job()
check("claim increments attempts", j["attempts"] == 1 and J.get_job("j1")["heartbeat_at"])
check("requeue below limit", J.requeue_or_fail("j1", "test", 2) == "queued")
J.claim_next_job()
check("fail at limit", J.requeue_or_fail("j1", "test", 2) == "error")
ok, _ = J.retry_job("j1", 3)
check("retry resets attempts", ok and J.get_job("j1")["attempts"] == 0)

# ── worker: no NameError, heartbeat thread ──
import worker as W
W.GPU_SETTLE = 0
calls = {}
def fake_transcribe(fp, original_name=None, output_path=None, progress=None, language=None):
    progress(3, 5, "x"); Path(output_path).write_text("t"); calls["lang"] = language
    return Path(output_path)
W.transcribe = fake_transcribe
J.delete_jobs(None)
src = TMP / "f.wav"; src.write_bytes(b"x")
J.submit_job("j2", "f.wav", str(src), source="upload", output_dir=str(TMP / "o2"), language="de")
(TMP / "o2").mkdir()
try:
    W.process(J.claim_next_job()); err = None
except Exception as e:
    err = e
check("worker.process finishes without exception", err is None)
check("job done", J.get_job("j2")["status"] == "done" and calls["lang"] == "de")
hb_jobs = []
W.heartbeat = lambda jid: hb_jobs.append(jid)
with W.Heartbeat("hb", interval=0.05):
    time.sleep(0.2)
check("heartbeat thread beats", len(hb_jobs) >= 2)

# ── watchdog stuck detection ──
import logging
import service_watchdog as SW
SW.restart_service = lambda *a, **k: None
J.delete_jobs(None)
J.submit_job("j3", "long.mxf", "/x", source="watchfolder")
J.claim_next_job()
SW.check_stuck_jobs()
check("fresh heartbeat -> not stuck", J.get_job("j3")["status"] == "running")
with J._connect() as con:
    con.execute("UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00', updated_at='2000-01-01T00:00:00' WHERE id='j3'")
    con.commit()
SW.check_stuck_jobs()
check("stale heartbeat -> requeued", J.get_job("j3")["status"] == "queued")

# ── watchfolder helpers ──
import watchfolder as WF
check("outputs list", WF.resolve_batch_outputs({"outputs": ["same_as_source", "/a"]}) == ("same_as_source", ["/a"]))
check("output single", WF.resolve_batch_outputs({"output": "/b"}) == ("/b", []))
p = WF.BatchModePoller({"name": "t", "path": str(TMP), "outputs": ["same_as_source"]})
card2 = TMP / "card02"; card2.mkdir(); (card2 / "c.mxf").write_bytes(b"x")
(card2 / "card02_transcript.txt").write_text("done")
done = card2 / "card02.done"; done.write_text("")
before = len(J.get_jobs(100))
p._enqueue_batch(done)
check("batch skipped when transcript exists", len(J.get_jobs(100)) == before)

# ── web app ──
import app as A
from fastapi.testclient import TestClient
A.update_repo = lambda: ""
c = TestClient(A.app)
auth = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}
check("GUI requires login", c.get("/queue").status_code == 401)
check("GUI wrong password", c.get("/queue", headers={"Authorization": "Basic " + base64.b64encode(b"u:x").decode()}).status_code == 401)
check("GUI with login", c.get("/queue", headers=auth).status_code == 200)
check("debug webhook removed", c.post("/webhook/debug", json={}, headers=auth).status_code in (404, 405))
check("webhook without secret 401", c.post("/webhook/ingest-complete", json={"folder": "/x"}).status_code == 401)
r = c.post("/transcribe", headers=auth, files={"file": ("../../evil name;rm.mp3", b"abc")})
staged = J.get_job(r.json()["job_id"])["filepath"]
check("upload filename sanitized", r.status_code == 200 and "/" not in r.json()["file"]
      and Path(staged).parent.name == "staging" and Path(staged).exists())
A.MAX_UPLOAD_BYTES = 2
r = c.post("/transcribe", headers=auth, files={"file": ("big.mp3", b"abcdef")})
check("upload size limit 413", r.status_code == 413)
check("bad language rejected", c.post("/transcribe?language=../x", headers=auth,
                                      files={"file": ("a.mp3", b"a")}).status_code == 400)

# webhook uses outputs + language from batch config
A.get_batch_config = lambda f: {"outputs": ["same_as_source", "/arch"], "language": "de", "priority": 7}
r = c.post("/webhook/ingest-complete", json={"folder": str(card)}, headers={"X-Webhook-Secret": "s3cret"})
jj = J.get_job(r.json()["job_id"])
check("webhook honours outputs/language", jj["output_dir"] == "same_as_source"
      and "/arch" in jj["output_dirs"] and jj["language"] == "de")

check("version normalize", settings.normalize_version("v1.0.1\n") == settings.normalize_version("1.0.1"))
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
