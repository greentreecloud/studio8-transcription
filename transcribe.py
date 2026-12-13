"""
transcribe.py
─────────────
Core pipeline: ffprobe → WhisperX → Diarization → Timecode → TXT

Dependencies:
    pip install whisperx ffmpeg-python
    Hugging Face token with access to pyannote/speaker-diarization-3.1
"""

import gc
import json
import os
import re
import subprocess
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import torch
import whisperx
from pyannote.audio import Pipeline

from settings import cfg

# ─── Configuration ────────────────────────────────────────────────────────────

HF_TOKEN     = os.environ.get("HF_TOKEN", "")
DEVICE       = os.environ.get("DEVICE", cfg.model.device)
COMPUTE_TYPE = cfg.model.compute_type if cfg.model.compute_type else ("float16" if DEVICE == "cuda" else "int8")
MODEL_SIZE   = os.environ.get("WHISPER_MODEL", cfg.model.whisper_model)
LANGUAGE     = os.environ.get("LANGUAGE", cfg.model.default_language) or None
OUTPUT_DIR   = Path(cfg.runtime.output_dir)

SAMPLE_RATE          = 16000   # whisperx.load_audio always resamples to 16 kHz
LANG_DETECT_SECONDS  = 30      # audio used for language detection

SUPPORTED_EXTENSIONS = {
    ".mp3", ".mp4", ".wav", ".m4a", ".aac", ".flac", ".ogg",
    ".mxf", ".mov", ".mts", ".m2ts", ".avi", ".mkv", ".webm",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── Metadata / timecode helpers ──────────────────────────────────────────────

def _ffprobe_meta(filepath: str) -> dict:
    """Read timecode, frame rate and duration via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_entries",
        "format_tags=timecode,creation_time:format=duration"
        ":stream=codec_type,r_frame_rate,avg_frame_rate:stream_tags=timecode",
        filepath,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return json.loads(result.stdout)
    except Exception:
        return {}


def _duration_seconds(meta: dict) -> float:
    try:
        return float(meta.get("format", {}).get("duration") or 0)
    except (TypeError, ValueError):
        return 0.0


def _parse_timecode(tc_str: str) -> tuple[int, int, int, int, bool] | None:
    """
    Parse timecode strings in various formats:
      HH:MM:SS:FF  (SMPTE, non-drop-frame)
      HH:MM:SS;FF  (drop-frame — also HH:MM:SS.FF / HH;MM;SS;FF)
      HH:MM:SS
    Returns (h, m, s, frames, drop_frame) or None.
    """
    if not tc_str:
        return None
    tc_str = tc_str.strip()
    m = re.match(r"(\d{1,2})[:;](\d{2})[:;](\d{2})([:;.,])(\d{2,3})$", tc_str)
    if m:
        drop = ";" in tc_str or m.group(4) in ".,"
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(5)), drop
    m = re.match(r"(\d{1,2}):(\d{2}):(\d{2})$", tc_str)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), 0, False
    return None


def _parse_rate(rate: str) -> float:
    try:
        if rate and rate != "0/0":
            value = float(Fraction(rate))
            if 1.0 <= value <= 300.0:
                return value
    except (ValueError, ZeroDivisionError):
        pass
    return 0.0


def _detect_fps(meta: dict) -> float:
    """Detect FPS from ffprobe metadata (video stream preferred), fallback to 25."""
    streams = meta.get("streams", [])
    ordered = [s for s in streams if s.get("codec_type") == "video"] + \
              [s for s in streams if s.get("codec_type") != "video"]
    for s in ordered:
        for key in ("r_frame_rate", "avg_frame_rate"):
            fps = _parse_rate(s.get(key, ""))
            if fps:
                return fps
    return 25.0


def _drop_frames_per_minute(nominal: int) -> int:
    """Frames dropped per minute in drop-frame timecode (2 @ 30, 4 @ 60)."""
    return 2 * (nominal // 30)


def _tc_to_frames(tc: tuple, nominal: int, drop: bool) -> int:
    """Convert a timecode label to an absolute frame count."""
    h, m, s, f = tc[:4]
    frames = (h * 3600 + m * 60 + s) * nominal + f
    if drop:
        total_minutes = h * 60 + m
        frames -= _drop_frames_per_minute(nominal) * (total_minutes - total_minutes // 10)
    return frames


def _frames_to_tc(frames: int, nominal: int, drop: bool) -> str:
    """Convert an absolute frame count to a SMPTE timecode label."""
    frames = max(0, int(frames))
    if drop:
        d = _drop_frames_per_minute(nominal)
        frames_per_min   = nominal * 60 - d
        frames_per_10min = nominal * 600 - d * 9
        tens, rem = divmod(frames, frames_per_10min)
        frames += d * 9 * tens
        if rem > d:
            frames += d * ((rem - d) // frames_per_min)
    ff = frames % nominal
    total_sec = frames // nominal
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = (total_sec // 3600) % 24   # SMPTE wraps at 24 h
    sep = ";" if drop else ":"
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ff:02d}"


def _seconds_to_hhmmss(total_seconds: float) -> str:
    td = timedelta(seconds=round(total_seconds))
    total = int(td.total_seconds())
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def extract_timecode_info(filepath: str, meta: dict | None = None) -> dict:
    """
    Read timecode and FPS from file metadata.
    Returns dict with:
      - fps: float          real frame rate (e.g. 29.97)
      - nominal_fps: int    timecode base (e.g. 30)
      - drop_frame: bool
      - start_frame: int    absolute frame count of the start timecode
      - start_seconds: float
      - tc_string: str or None
      - has_timecode: bool
    """
    if meta is None:
        meta = _ffprobe_meta(filepath)
    fps = _detect_fps(meta)
    nominal = max(1, round(fps))

    tc_str = None
    for location in [
        meta.get("format", {}).get("tags", {}),
        *[s.get("tags", {}) for s in meta.get("streams", [])],
    ]:
        tc_str = location.get("timecode") or location.get("TIMECODE")
        if tc_str:
            break

    tc = _parse_timecode(tc_str) if tc_str else None
    # Drop-frame only exists for 29.97 / 59.94 — ignore the flag otherwise
    drop = bool(tc and tc[4] and nominal in (30, 60) and abs(fps - nominal) > 0.001)
    start_frame = _tc_to_frames(tc, nominal, drop) if tc else 0

    return {
        "fps": fps,
        "nominal_fps": nominal,
        "drop_frame": drop,
        "start_frame": start_frame,
        "start_seconds": start_frame / fps if tc else 0.0,
        "tc_string": tc_str,
        "has_timecode": tc is not None,
    }


def format_timestamp(relative_seconds: float, tc_info: dict) -> str:
    """Timestamp for a position (seconds from file start) in the transcript."""
    if tc_info["has_timecode"]:
        frames = tc_info["start_frame"] + round(relative_seconds * tc_info["fps"])
        return _frames_to_tc(frames, tc_info["nominal_fps"], tc_info["drop_frame"])
    return _seconds_to_hhmmss(relative_seconds)


# ─── Pipeline building blocks ─────────────────────────────────────────────────

def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _detect_language(model, audio) -> str:
    """
    Detect the spoken language from the first LANG_DETECT_SECONDS of audio.
    Previously the whole file was transcribed once just for detection, which
    roughly doubled the GPU time per file.
    """
    try:
        lang = model.detect_language(audio)
        if lang:
            return lang
    except Exception as e:
        print(f"      detect_language() unavailable ({e}) — falling back to short pass")
    sample = audio[: SAMPLE_RATE * LANG_DETECT_SECONDS]
    return model.transcribe(sample, batch_size=1).get("language", "unknown")


def _run_pipeline(filepath: str, language: str | None, report=None) -> tuple[list, str]:
    """
    Transcribe, align and diarize one file. Models are loaded and unloaded
    step by step to stay within VRAM limits.
    report: optional callback(step: int, msg: str) for steps 2–5.
    Returns (segments_with_speakers, language).
    """
    def step(n: int, msg: str):
        if report:
            report(n, msg)
        else:
            print(f"    {msg}")

    step(2, f"Loading Whisper model ({MODEL_SIZE}, {DEVICE})")
    model = whisperx.load_model(MODEL_SIZE, DEVICE, compute_type=COMPUTE_TYPE, language=language)

    step(3, "Transcribing…")
    audio = whisperx.load_audio(filepath)
    try:
        # Detect language first if not set, then transcribe explicitly with
        # task="transcribe" to prevent silent translation to English.
        if not language:
            language = _detect_language(model, audio)
            print(f"      Language detected: {language}")
        else:
            print(f"      Language forced: {language}")
        result = model.transcribe(audio, batch_size=cfg.model.batch_size,
                                  language=language, task="transcribe")
    finally:
        # Unload Whisper immediately — frees ~6 GB VRAM
        del model
        _free_gpu()

    step(4, "Word alignment…")
    model_a, metadata = whisperx.load_align_model(language_code=language, device=DEVICE)
    try:
        result = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE,
                                return_char_alignments=False)
    finally:
        del model_a
        _free_gpu()

    step(5, "Speaker diarization…")
    if not HF_TOKEN:
        print("      WARNING: No HF_TOKEN set — diarization skipped.")
        segments = result["segments"]
        for seg in segments:
            seg["speaker"] = cfg.transcript.fallback_speaker
    else:
        import pandas as pd
        diarize_model = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=HF_TOKEN)
        try:
            diarize_model.to(torch.device(DEVICE))
            waveform = torch.from_numpy(audio).unsqueeze(0)
            diarization = diarize_model({"waveform": waveform, "sample_rate": SAMPLE_RATE})
            diarize_df = pd.DataFrame([
                {"start": turn.start, "end": turn.end, "speaker": speaker}
                for turn, _, speaker in
                diarization.speaker_diarization.itertracks(yield_label=True)
            ])
            result = whisperx.assign_word_speakers(diarize_df, result)
            segments = result["segments"]
            del waveform, diarization
        finally:
            del diarize_model
            _free_gpu()

    del audio
    return segments, language


def _append_segments(lines: list, segments: list, tc_info: dict):
    """
    Group consecutive segments from the same speaker into transcript lines.
    Forces a new timecode marker every tc_interval seconds for one speaker.
    """
    tc_interval = cfg.model.tc_interval
    current_speaker = None
    current_start   = 0.0
    last_tc_at      = None
    parts: list[str] = []

    def flush():
        if current_speaker and parts:
            lines.append(f"[{format_timestamp(current_start, tc_info)}] {current_speaker}")
            lines.append(" ".join(parts).strip())
            lines.append("")

    for seg in segments:
        speaker = str(seg.get("speaker") or "SPEAKER_?").upper().replace(" ", "_")
        text    = seg.get("text", "").strip()
        start   = seg.get("start", 0.0)
        if not text:
            continue
        if speaker != current_speaker:
            flush()
            current_speaker, current_start, last_tc_at, parts = speaker, start, start, [text]
        elif last_tc_at is not None and (start - last_tc_at) >= tc_interval:
            flush()
            current_start, last_tc_at, parts = start, start, [text]
        else:
            parts.append(text)
    flush()


def _file_separator(name: str) -> str:
    label = f"── {name} "
    return label + "─" * max(0, cfg.transcript.separator_length - len(label))


# ─── Single-file transcription ────────────────────────────────────────────────

def transcribe(
    filepath: str,
    original_name: str | None = None,
    output_path: str | None = None,
    progress=None,
    language: str | None = None,
) -> Path:
    """
    Transcribe an audio/video file and write a TXT transcript.

    Args:
        filepath:      Path to the input file (may be a staging file)
        original_name: Original filename to use for the output TXT name
        output_path:   Optional explicit output path
        progress:      Optional callback(step, total, message)
        language:      Optional language code (e.g. 'en', 'de', 'es').
                       None = config default / auto-detect.
    """
    def report(step: int, msg: str):
        print(f"[{step}/5] {msg}")
        if progress:
            progress(step, 5, msg)

    filepath   = str(filepath)
    input_path = Path(filepath)
    lang       = language or LANGUAGE
    name_stem  = Path(original_name).stem if original_name else input_path.stem

    report(1, f"Reading timecode metadata: {original_name or input_path.name}")
    meta    = _ffprobe_meta(filepath)
    tc_info = extract_timecode_info(filepath, meta)
    if tc_info["has_timecode"]:
        print(f"      Timecode found: {tc_info['tc_string']} @ {tc_info['fps']:.3f} fps"
              f"{' (drop-frame)' if tc_info['drop_frame'] else ''}")
    else:
        print("      No timecode found — using 00:00:00 as fallback")

    segments, detected_language = _run_pipeline(filepath, lang, report)

    # ─── Build TXT ────────────────────────────────────────────────────────────
    t = cfg.transcript
    if tc_info["has_timecode"]:
        tc_header = f"{t.timecode_label}: {tc_info['tc_string']} ({tc_info['fps']:.2f} fps)"
    else:
        tc_header = f"{t.timecode_label}: 00:00:00 (no TC in file)"

    lines = [
        f"{t.date_label}:     {datetime.now().strftime('%Y-%m-%d')}",
        f"{t.file_label}:     {original_name or input_path.name}",
        f"{t.duration_label}: {_seconds_to_hhmmss(_duration_seconds(meta))}",
        f"{t.language_label}: {detected_language}",
        tc_header,
        t.separator,
        "",
    ]
    _append_segments(lines, segments, tc_info)

    # ─── Write file ───────────────────────────────────────────────────────────
    out_file = Path(output_path) if output_path else OUTPUT_DIR / f"{name_stem}_transcript.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n✓ Transcript saved: {out_file}")
    return out_file


# ─── Batch transcription ──────────────────────────────────────────────────────

def batch_transcribe(
    folder: str,
    output_path: str | None = None,
    progress=None,
    language: str | None = None,
) -> Path:
    """
    Transcribe all media files in a folder into one combined TXT transcript.
    Files are sorted alphabetically by filename.
    Models are loaded and unloaded per clip to stay within VRAM limits.
    language: job/watchfolder language; None = config default / auto-detect.
    """
    folder_path = Path(folder)
    folder_name = folder_path.name
    lang        = language or LANGUAGE

    def report(step: int, total: int, msg: str):
        print(f"[{step}/{total}] {msg}")
        if progress:
            progress(step, total, msg)

    files = sorted([
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ], key=lambda p: p.name)

    if not files:
        raise ValueError(f"No supported media files found in {folder}")

    total_steps = len(files) + 1
    report(1, total_steps, f"Found {len(files)} file(s) — starting (lang={lang or 'auto'})")

    t = cfg.transcript
    total_dur = 0.0
    all_languages: list[str] = []
    lines = [
        f"{t.date_label}:     {datetime.now().strftime('%Y-%m-%d')}",
        f"Folder:   {folder_name}",
        f"Files:    {len(files)} clips (alphabetical)",
        f"{t.duration_label}: —",
        f"{t.language_label}: —",
        t.separator,
        "",
    ]

    for i, filepath in enumerate(files):
        # Progress callback runs outside the try block so a cancellation
        # (raised by the worker's callback) is never swallowed as a clip error.
        report(i + 2, total_steps, f"Processing {filepath.name} ({i+1}/{len(files)})")

        try:
            meta    = _ffprobe_meta(str(filepath))
            tc_info = extract_timecode_info(str(filepath), meta)
            segments, detected_language = _run_pipeline(str(filepath), lang)
        except Exception as e:
            print(f"    ERROR: {filepath.name}: {e}")
            _free_gpu()
            lines.append(_file_separator(filepath.name))
            lines.append(f"[ERROR] {e}")
            lines.append("")
            continue

        total_dur += _duration_seconds(meta)
        all_languages.append(detected_language)

        lines.append(_file_separator(filepath.name))
        lines.append("")
        _append_segments(lines, segments, tc_info)

    if not all_languages:
        raise RuntimeError(f"All {len(files)} clip(s) in {folder_name} failed")

    dominant_lang = max(set(all_languages), key=all_languages.count)
    lines[3] = f"{t.duration_label}: {_seconds_to_hhmmss(total_dur)} (total)"
    lines[4] = f"{t.language_label}: {dominant_lang}"

    out_file = Path(output_path) if output_path else \
        Path(cfg.runtime.output_dir) / f"{folder_name}_transcript.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n✓ Batch transcript saved: {out_file}")
    return out_file


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <file> [output.txt]")
        sys.exit(1)
    out = sys.argv[2] if len(sys.argv) > 2 else None
    transcribe(sys.argv[1], original_name=sys.argv[1], output_path=out)
