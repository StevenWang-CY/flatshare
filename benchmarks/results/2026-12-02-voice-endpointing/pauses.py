"""Build the pause challenge from the rendered 16 kHz restaurant caller corpus."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from flatshare_voice.audio import FRAME, SAMPLE_RATE, Clip
from flatshare_voice.callers import PAD_S, write_wav

SOURCES = ("turn-12", "turn-36", "turn-32")
GAPS = (0.9, 1.3, 2.0)


def pause(samples):
    """The longest quiet interval in the middle 60% of the utterance, in samples."""
    frame = SAMPLE_RATE // 100
    frames = samples[: len(samples) // frame * frame].reshape(-1, frame)
    rms = np.sqrt((frames.astype(float) ** 2).mean(axis=1))
    first, last = np.flatnonzero(rms >= 140)[[0, -1]]
    start, stop = (round(first + f * (last - first)) for f in (0.2, 0.8))
    quiet = rms[start:stop] < 140
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2) + start
    left, right = max(edges, key=lambda pair: pair[1] - pair[0])
    return int(left * frame), int(right * frame)


def internal(source, dest, manifest):
    clips = {}
    for i, gap in enumerate(GAPS):
        for j, name in enumerate(SOURCES):
            samples = Clip.load(name, str(source / f"{name}.wav")).samples
            left, right = pause(samples)
            middle = (left + right) // 2
            extra = round(SAMPLE_RATE * gap) - (right - left)
            output = np.concatenate(
                (samples[:middle], np.zeros(extra, dtype="<i2"), samples[middle:])
            )
            clip = f"pause-{i}-{j}-{name}"
            write_wav(dest / f"{clip}.wav", output)
            clips[clip] = {**manifest[name], "duration_s": len(output) / SAMPLE_RATE, "gap_s": gap}
    shutil.copyfile(source / "turn-22.wav", dest / "turn-22.wav")
    clips["turn-22"] = manifest["turn-22"]
    return clips


def continuations(source, dest, manifest):
    """The two original tail requests, each followed by a second question in the same voice."""
    clips = {}
    pad = round(PAD_S * SAMPLE_RATE)
    for i, gap in enumerate((1.3, 2.0)):
        for first, second in (("turn-00", "turn-24"), ("turn-04", "turn-10")):
            a, b = [Clip.load(k, str(source / f"{k}.wav")) for k in (first, second)]
            quiet = len(a.samples) - a.offset_frame * FRAME + b.onset_frame * FRAME - 2 * pad
            extra = round(gap * SAMPLE_RATE) - quiet
            output = np.concatenate(
                (a.samples[:-pad], np.zeros(extra, dtype="<i2"), b.samples[pad:])
            )
            name = f"continued-{i}-{first}"
            write_wav(dest / f"{name}.wav", output)
            clips[name] = {
                **manifest[first],
                "text": manifest[first]["text"] + " " + manifest[second]["text"],
                "duration_s": len(output) / SAMPLE_RATE,
                "gap_s": gap,
            }
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--continuations", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.json").read_text())
    args.dest.mkdir(parents=True, exist_ok=True)
    build = continuations if args.continuations else internal
    clips = build(args.source, args.dest, manifest)
    shutil.copyfile(args.source / "barge_in-40.wav", args.dest / "barge_in-40.wav")
    clips["barge_in-40"] = manifest["barge_in-40"]
    (args.dest / "manifest.json").write_text(json.dumps(clips, indent=2) + "\n")
