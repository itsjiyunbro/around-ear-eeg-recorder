"""한 번의 기록 세션: 폴더 만들기, EEG·웹캠 시작, 이벤트 기록, 끝낼 때 라벨 계산.

화면(record.py)과 분리해 두어서 화면 없이도 시험할 수 있다.

폴더: data/<식별번호>_<날짜_시각>_<장소>/
  events.csv          t, event, value, eeg_sample, eye_frame
  eeg_raw.csv, eeg_values.csv, eye_frames.csv   (각 모듈 설명 참고)
  eye_windows_8s.csv  8초 구간별 PERCLOS·깜빡임 (세션을 끝낼 때 계산)
  session.json        설정, 장치, 눈 기준값, alpha 확인, 요약
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import clock, labels
from .eeg import FS, EegRecorder, FakeSource, SerialSource
from .eye import EyeRecorder, FakeEyeRecorder


class Session:
    def __init__(self, cfg, base_dir):
        self.cfg = cfg
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ctx = {"책상": "desk", "기차": "train"}.get(cfg["context"], cfg["context"])
        self.session_id = f"{cfg['participant_id']}_{stamp}_{ctx}" + ("_TEST" if cfg.get("test") else "")
        self.dir = Path(base_dir) / cfg.get("data_dir", "data") / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sim = {"eyes_closed": False, "drowsy": 0.0}   # 가짜 장치만 씀
        self.events = []          # (t, event, value)
        self._eeg_at = []         # 각 이벤트 때의 EEG sample 번호
        self.phase = None
        self._f = open(self.dir / "events.csv", "w", newline="", encoding="utf-8-sig")
        self._w = csv.writer(self._f)
        self._w.writerow(["t", "t_local", "event", "value", "eeg_sample", "eye_frame"])
        self.eeg = self.eye = None
        self.summary = None

    # ---------- 장치 ----------
    def start(self, base_dir):
        cfg = self.cfg
        if cfg.get("fake_eeg"):
            src = FakeSource(self.sim)
        elif cfg.get("com_port"):
            src = SerialSource(cfg["com_port"], int(cfg.get("baud", 57600)))
        else:
            src = None
        if src is not None:
            self.eeg = EegRecorder(src, self.dir)
            self.eeg.start()
        if cfg.get("fake_camera"):
            self.eye = FakeEyeRecorder(self.dir, self.sim)
        else:
            cam = cfg.get("camera", 0)
            cam = int(cam) if str(cam).isdigit() else cam      # 숫자가 아니면 시험용 동영상 파일
            model = Path(base_dir) / cfg.get("model_path", "models/face_landmarker.task")
            self.eye = EyeRecorder(self.dir, cam, model)
        self.eye.start()
        self.log("session_start", {k: v for k, v in cfg.items()})
        self.set_phase("check")

    # ---------- 기록 ----------
    def log(self, event, value=""):
        t = clock.now()
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        n_eeg = self.eeg.n_samples if self.eeg else None
        self.events.append((t, event, value))
        self._eeg_at.append(n_eeg)
        self._w.writerow([f"{t:.3f}", datetime.fromtimestamp(t).isoformat(timespec="milliseconds"),
                          event, value, "" if n_eeg is None else n_eeg,
                          self.eye.n_frames if self.eye else ""])
        self._f.flush()

    def set_phase(self, name):
        """절차 단계 바꾸기: start_eyes_closed, start_eyes_open, task, end_eyes_closed, ..."""
        if self.phase:
            self.log("phase_end", self.phase)
        self.phase = name
        self.sim["eyes_closed"] = bool(name) and name.endswith("eyes_closed")
        if name:
            self.log("phase_start", name)

    # ---------- 끝내기 ----------
    def finish(self):
        if self.summary is not None:
            return self.summary
        self.set_phase(None)
        t_end = clock.now()
        self.log("session_end")
        if self.eeg:
            self.eeg.stop()
        if self.eye:
            self.eye.stop()
        self._f.close()
        if self.eye is None:          # 장치 연결 단계에서 실패
            self.summary = {"session_id": self.session_id, "error": "장치 연결 실패"}
            return self.summary
        self.summary = self._summarize(t_end)
        (self.dir / "session.json").write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.summary

    def _summarize(self, t_end):
        spans = labels.phase_spans(self.events)
        t = np.asarray(self.eye.t, float)
        ear = np.asarray(self.eye.ear, float)
        cal = labels.calibrate(t, ear, spans)
        t0 = self.events[0][0]
        rows = labels.windows(t, ear, cal["threshold"], spans, self.eye.pitch)
        if rows:
            with open(self.dir / "eye_windows_8s.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

        task = [r for r in rows if r["phase"] == "task" and r["valid"] and r["perclos"] != ""]
        s = {
            "session_id": self.session_id,
            "config": self.cfg,
            "duration_min": round((t_end - t0) / 60, 1),
            "phases": [{"phase": p, "t_start": round(a, 3), "t_end": round(b, 3)} for p, a, b in spans],
            "eye_calibration": cal,
            "eye": {"frames": len(t),
                    "fps": round(float(len(t) / (t[-1] - t[0])), 1) if len(t) > 1 else 0,
                    "face_found_ratio": round(float(np.mean(~np.isnan(ear))), 3) if len(t) else 0,
                    "windows": len(rows), "task_windows_valid": len(task),
                    "task_perclos_mean": round(float(np.mean([r["perclos"] for r in task])), 4) if task else None,
                    "error": self.eye.error},
            "kss": {ev: v for _, ev, v in self.events if ev in ("kss_start", "kss_end")},
        }
        if self.eeg:
            phase_samples = self._phase_samples()
            n = self.eeg.n_samples
            rs = self.eeg.rate_summary() or {}
            s["eeg"] = {"source": self.eeg.source.name, "samples": n,
                        # 장치 시계 기준 (값 패킷 사이 raw 개수). 값 패킷이 없으면 노트북 시계 기준
                        "rate_hz": rs.get("device_hz") or (round(n / (t_end - t0), 1) if n else 0),
                        "rate_hz_laptop_clock": rs.get("laptop_hz"),
                        "clock_ratio": rs.get("clock_ratio"),     # 노트북 초 / 장치 초
                        "packets": self.eeg.parser.packets,
                        "checksum_errors": self.eeg.parser.checksum_errors,
                        "alpha_check": labels.alpha_check(np.frombuffer(self.eeg.raw, dtype=np.int16),
                                                          FS, phase_samples),
                        "error": self.eeg.error}
        return s

    def _phase_samples(self):
        """각 단계의 (시작, 끝) EEG sample 번호."""
        out, cur = {}, None
        for (_, ev, val), n in zip(self.events, self._eeg_at):
            if ev == "phase_start":
                cur = (val, n)
            elif ev == "phase_end" and cur and cur[0] == val:
                out[val] = (cur[1], n)
                cur = None
        return out
