"""화면 없이 핵심 기능 시험.  python -m tests.test_core  (recorder 폴더에서)

1. TGAM 패킷 해석 (정상 패킷, 체크섬 오류, 끊긴 바이트)
2. EAR 공식과 8초 PERCLOS 계산 (답을 아는 인공 데이터)
3. 가짜 EEG·가짜 웹캠으로 짧은 세션 전체 (절차 단계마다 몇 초씩)
4. (선택) 사진 한 장에 MediaPipe를 돌려 EAR 확인:  --image 사진경로
"""
import argparse
import csv
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rec import labels, thinkgear  # noqa: E402
from rec.eye import ear  # noqa: E402
from rec.session import Session  # noqa: E402


def test_parser():
    raws, vals = [], []
    p = thinkgear.ThinkGearParser(raws.append, vals.append)
    data = (thinkgear.raw_packet(-123) + b"\x00\x13" + thinkgear.raw_packet(456)
            + thinkgear.values_packet(26, 40, 60, list(range(1, 9))))
    bad = bytearray(thinkgear.raw_packet(7))
    bad[-1] ^= 0xFF
    data += bytes(bad) + thinkgear.raw_packet(-32768)[:4]   # 체크섬 오류 + 중간에 끊김
    for i in range(0, len(data), 3):                         # 조각조각 들어와도 되는지
        p.feed(data[i:i + 3])
    p.feed(thinkgear.raw_packet(-32768)[4:])
    assert raws == [-123, 456, -32768], raws
    assert vals == [{"poor_signal": 26, "attention": 40, "meditation": 60, "bands": list(range(1, 9))}], vals
    assert p.checksum_errors == 1
    print("1. 패킷 해석 OK")


def test_labels():
    # 가로 1, 세로 0.3 인 눈 → EAR 0.3
    pts = [(0, 0), (0.3, -0.15), (0.7, -0.15), (1, 0), (0.7, 0.15), (0.3, 0.15)]
    assert abs(ear(pts) - 0.3) < 1e-9
    # 30 fps, 16초. 첫 8초: 0.2초 깜빡임 3번 → PERCLOS 0.6/8, 다음 8초: 2초 길게 감음
    t = np.arange(0, 16, 1 / 30)
    e = np.full(len(t), 0.30)
    for s in (1.0, 3.0, 5.0):
        e[(t >= s) & (t < s + 0.2 - 1e-9)] = 0.08
    e[(t >= 10) & (t < 12 - 1e-9)] = 0.08
    e[(t >= 13) & (t < 14)] = np.nan                       # 1초 얼굴 놓침
    rows = labels.windows(t, e, 0.12, [("task", 0, 16.5)])
    assert len(rows) == 2
    assert abs(rows[0]["perclos"] - 0.6 / 8) < 0.01, rows[0]
    assert rows[0]["blink_count"] == 3 and rows[0]["long_closure_s"] == 0 and rows[0]["state"] == "awake"
    assert abs(rows[1]["perclos"] - 2 / 7) < 0.01, rows[1]
    assert rows[1]["blink_count"] == 0 and abs(rows[1]["long_closure_s"] - 2) < 0.05
    assert abs(rows[1]["face_missing"] - 1 / 8) < 0.01 and rows[1]["valid"] == 1
    print("2. EAR·PERCLOS 계산 OK")


def test_session(keep):
    base = Path(tempfile.mkdtemp())
    cfg = {"participant_id": "P00", "context": "책상", "fake_eeg": True, "fake_camera": True, "test": True}
    s = Session(cfg, base)
    s.start(base)
    time.sleep(1)
    s.log("kss_start", 3)
    plan = [("start_eyes_closed", 14), ("start_eyes_open", 14), ("task", 20),
            ("end_eyes_closed", 14), ("end_eyes_open", 14)]   # 앞 5초를 빼도 8초 구간이 남도록
    for name, sec in plan:
        s.set_phase(name)
        if name == "task":
            s.sim["drowsy"] = 0.8
        time.sleep(sec)
        s.sim["drowsy"] = 0.0
    s.set_phase(None)
    s.log("kss_end", 7)
    summ = s.finish()
    files = sorted(p.name for p in s.dir.iterdir())
    print("   파일:", files)
    print("   눈 기준:", summ["eye_calibration"])
    print("   EEG:", {k: summ["eeg"][k] for k in ("samples", "rate_hz", "checksum_errors", "alpha_check")})
    print("   웹캠:", summ["eye"])
    with open(s.dir / "eye_windows_8s.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        print("   ", r["phase"].ljust(18), "PERCLOS", r["perclos"].ljust(7), r["state"].ljust(7),
              "깜빡임", r["blink_count"], "pitch", r["pitch_mean"], "valid", r["valid"])
    assert summ["eye_calibration"]["source"] == "start_baseline"
    assert 480 < summ["eeg"]["rate_hz"] < 540
    assert summ["eeg"]["alpha_check"]["start"]["ratio"] > 2
    assert summ["kss"] == {"kss_start": 3, "kss_end": 7}
    closed = [float(r["perclos"]) for r in rows if r["phase"] == "start_eyes_closed" and r["perclos"]]
    assert closed and min(closed) > 0.9
    print("3. 가짜 장치 세션 OK →", s.dir)
    if not keep:
        shutil.rmtree(base)


def test_image(path):
    import cv2
    from rec.eye import FaceEar
    img = cv2.imread(str(path))
    fe = FaceEar(HERE / "models" / "face_landmarker.task")
    res = fe.process(img, 0)
    assert res is not None, "얼굴을 못 찾음"
    print(f"4. MediaPipe OK: EAR 왼 {res[0]:.3f}, 오른 {res[1]:.3f}, 머리 각도 {[round(a, 1) for a in res[3]]}")
    fe.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--keep", action="store_true", help="시험 세션 폴더를 지우지 않음")
    a = ap.parse_args()
    test_parser()
    test_labels()
    test_session(a.keep)
    if a.image:
        test_image(a.image)
