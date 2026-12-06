#!/usr/bin/env python3
"""저장된 세션 폴더에서 8초 PERCLOS 라벨을 다시 계산한다.
프로그램이 중간에 꺼져 eye_windows_8s.csv가 없을 때, 또는 감김 기준을 바꿔 보고 싶을 때 쓴다.

python make_windows.py data/P00_20261101_140000_desk
python make_windows.py data/P00_20261101_140000_desk --threshold 0.15
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rec import labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--threshold", type=float, help="감김 기준 EAR (없으면 시작 눈 감기/뜨기로 계산)")
    a = ap.parse_args()
    d = Path(a.session_dir)
    with open(d / "events.csv", encoding="utf-8-sig") as f:
        events = [(float(r["t"]), r["event"], r["value"]) for r in csv.DictReader(f)]
    t, ear, pitch = [], [], []
    with open(d / "eye_frames.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t.append(float(r["t"]))
            ear.append(float(r["ear"]) if r["ear"] else float("nan"))
            pitch.append(float(r["pitch"]) if r.get("pitch") else float("nan"))
    spans = labels.phase_spans(events)
    if events and events[-1][1] != "session_end" and spans and t:
        # 중간에 꺼진 세션: 마지막 단계를 마지막 프레임까지로 본다
        last = [e for e in events if e[1] == "phase_start"][-1]
        if not any(p == last[2] and s == last[0] for p, s, _ in spans):
            spans.append((last[2], last[0], t[-1]))
    cal = labels.calibrate(t, ear, spans)
    if a.threshold is not None:
        cal.update(threshold=a.threshold, source="manual")
    rows = labels.windows(t, ear, cal["threshold"], spans, pitch)
    out = d / ("eye_windows_8s.csv" if a.threshold is None else f"eye_windows_8s_thr{a.threshold}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(cal, ensure_ascii=False))
    print(f"{len(rows)}개 구간 → {out}")


if __name__ == "__main__":
    main()
