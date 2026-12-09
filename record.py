#!/usr/bin/env python3
"""노트북 EEG(TGAM) + 웹캠 PERCLOS 동시 기록 프로그램.

순서: 장치 연결 확인 → 시작 KSS → 눈 감기 60초 / 뜨기 60초 → 평소 작업 40~60분
      → 끝 눈 감기 / 뜨기 → 끝 KSS → 요약
얼굴 영상은 저장하지 않고 눈 열린 정도(EAR) 숫자만 저장한다.

실행:  python record.py            실제 기록
       python record.py --test     절차를 짧게 줄인 동작 확인 (폴더 이름에 _TEST)
       python record.py --fake     TGAM·웹캠 없이 가짜 신호로 화면 확인
"""
import argparse
import json
import math
import os
import re
from datetime import datetime
import sys
from pathlib import Path

# Python 3.13.0 (Windows) 가상환경에서는 tkinter가 Tcl/Tk 파일을 못 찾는 버그가 있다
# (CPython issue #125235). 원래 Python 설치 폴더의 tcl 폴더를 직접 알려 준다.
def _point_tkinter_to_base_python():
    tcl_root = Path(sys.base_prefix) / "tcl"
    if not tcl_root.is_dir():
        return
    for env, marker in (("TCL_LIBRARY", "init.tcl"), ("TK_LIBRARY", "tk.tcl")):
        if os.environ.get(env):
            continue
        hits = sorted(tcl_root.glob(f"*/{marker}"))
        if hits:
            os.environ[env] = str(hits[-1].parent)


_point_tkinter_to_base_python()
import tkinter as tk  # noqa: E402
from tkinter import messagebox, ttk  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rec import clock, labels  # noqa: E402
from rec.eeg import list_serial_ports  # noqa: E402
from rec.session import Session  # noqa: E402

DEFAULT_CONFIG = {
    "participant_id": "P00",
    "context": "책상",
    "task_min": 50,
    "baseline_closed_s": 60,
    "baseline_open_s": 60,
    "com_port": "",
    "baud": 57600,
    "camera": 0,
    "fake_eeg": False,
    "fake_camera": False,
    "data_dir": "data",
    "model_path": "models/face_landmarker.task",
}
TEST_OVERRIDES = {"task_min": 1, "baseline_closed_s": 15, "baseline_open_s": 15, "test": True}
CONTEXTS = ["책상", "기차"]
NO_EEG = "(EEG 없이 웹캠만)"

# Karolinska Sleepiness Scale (label_pilot과 같은 번역)
KSS_LABELS = [
    "매우 또렷하다",
    "아주 또렷하다",
    "또렷하다",
    "꽤 또렷하다",
    "또렷하지도 졸리지도 않다",
    "약간 졸린 느낌이 있다",
    "졸리지만, 깨어 있는 데 애쓸 필요는 없다",
    "졸리고, 깨어 있으려면 조금 애써야 한다",
    "매우 졸리고, 깨어 있으려고 크게 애쓰며 잠과 싸우고 있다",
]

FONT = ("Malgun Gothic", 11)
FONT_B = ("Malgun Gothic", 12, "bold")
FONT_BIG = ("Malgun Gothic", 26, "bold")
FONT_HUGE = ("Malgun Gothic", 60, "bold")
GOOD, WARN, BAD, GREY = "#1a7f37", "#b08800", "#cf222e", "#666666"


def load_config(test, fake):
    cfg = dict(DEFAULT_CONFIG)
    path = HERE / "config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    if test:
        cfg.update(TEST_OVERRIDES)
    if fake:
        cfg.update(fake_eeg=True, fake_camera=True)
    return cfg


def _tone_wav(freq=880, dur=0.35, gap=0.15, times=1, rate=22050, vol=0.6):
    """Build a small WAV in memory (beeps separated by silence)."""
    import io
    import struct
    import wave
    n_on, n_off = int(rate * dur), int(rate * gap)
    frames = bytearray()
    for k in range(times):
        for i in range(n_on):
            fade = min(1.0, i / 200, (n_on - i) / 200)  # avoid clicks
            v = int(32767 * vol * fade * math.sin(2 * math.pi * freq * i / rate))
            frames += struct.pack("<h", v)
        if k < times - 1:
            frames += b"\x00\x00" * n_off
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def beep(root, times=1):
    """Play `times` beeps; return how it was played (logged to events.csv).

    winsound.Beep is silent on many laptops, so play a WAV through the
    normal speakers/earphones (follows the Windows volume and output device).
    """
    try:
        import winsound
        winsound.PlaySound(_tone_wav(times=times), winsound.SND_MEMORY)
        return "playsound"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    try:
        import winsound
        for _ in range(times):
            winsound.Beep(880, 350)
        return f"winsound_beep (playsound failed: {err})"
    except Exception as e:
        err += f" | beep {type(e).__name__}: {e}"
    if root is not None:
        root.bell()
    return f"tk_bell ({err})"


def mmss(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


class StatusPanel(tk.Frame):
    """장치 상태: 카메라 미리보기, 얼굴 인식, EAR, EEG 신호 품질과 파형."""

    def __init__(self, master, app, preview=True):
        super().__init__(master)
        self.app = app
        self.preview_on = tk.BooleanVar(value=preview)
        left = tk.Frame(self)
        left.pack(side="left", anchor="n", padx=(0, 12))
        box = tk.Frame(left, width=320, height=240, bg="#222")    # 픽셀 크기 고정
        box.pack_propagate(False)
        box.pack()
        self.img_label = tk.Label(box, bg="#222", fg="white", text="카메라 준비 중…", font=FONT)
        self.img_label.pack(fill="both", expand=True)
        tk.Checkbutton(left, text="카메라 미리보기", variable=self.preview_on, font=FONT,
                       command=self._toggle_preview).pack(anchor="w")
        right = tk.Frame(self)
        right.pack(side="left", anchor="n", fill="x", expand=True)
        self.lbl_eye = tk.Label(right, font=FONT_B, anchor="w", justify="left")
        self.lbl_eye.pack(fill="x")
        self.cv_ear = tk.Canvas(right, width=380, height=70, bg="white", highlightthickness=1)
        self.cv_ear.pack(anchor="w", pady=(2, 10))
        self.lbl_eeg = tk.Label(right, font=FONT_B, anchor="w", justify="left")
        self.lbl_eeg.pack(fill="x")
        self.cv_eeg = tk.Canvas(right, width=380, height=90, bg="white", highlightthickness=1)
        self.cv_eeg.pack(anchor="w", pady=2)
        self.lbl_err = tk.Label(right, font=FONT, fg=BAD, anchor="w", justify="left", wraplength=380)
        self.lbl_err.pack(fill="x")
        self._photo = None
        self._toggle_preview()

    def _toggle_preview(self):
        s = self.app.session
        if s and s.eye:
            s.eye.show_preview = self.preview_on.get()
        if not self.preview_on.get():
            self.img_label.configure(image="", text="미리보기 꺼짐")
            self._photo = None

    def refresh(self):
        s = self.app.session
        if s is None:
            return
        eye, eeg = s.eye, s.eeg
        # 웹캠
        if self.preview_on.get() and eye.show_preview:
            png = eye.get_preview()
            if png:
                self._photo = tk.PhotoImage(data=png)
                self.img_label.configure(image=self._photo, text="")
        face = eye.face_ratio(5)
        last = eye.recent[-1][1] if eye.recent else float("nan")
        col = GOOD if face > 0.9 else WARN if face > 0.5 else BAD
        txt = f"웹캠 {eye.fps():.0f} fps · 얼굴 인식 {face * 100:.0f}% · EAR {last:.2f}" \
            if not math.isnan(last) else f"웹캠 {eye.fps():.0f} fps · 얼굴 인식 {face * 100:.0f}% · 얼굴 없음"
        if self.app.threshold is not None:
            p = self.app.live_perclos()
            if p is not None:
                txt += f"\n최근 8초 PERCLOS {p:.2f}"
        self.lbl_eye.configure(text=txt, fg=col)
        self._trace(self.cv_ear, [e for _, e in list(eye.recent)], 0.0, 0.45, self.app.threshold)
        # EEG
        if eeg is None:
            self.lbl_eeg.configure(text="EEG 없음 (웹캠만 기록)", fg=GREY)
        else:
            ps = eeg.poor_signal
            dev = eeg.samples_per_device_second()              # 장치 시계 1초당 (정상 512)
            received = dev if dev is not None else eeg.samples_last_second()
            if ps is None:
                q, col = "신호 품질 정보 아직 없음", WARN
            elif ps == 0:
                q, col = "신호 좋음 (0)", GOOD
            elif ps < 50:
                q, col = f"신호 보통 ({ps})", WARN
            else:
                q, col = f"전극 접촉 확인 ({ps}/200)", BAD
            if received < 400:
                col = BAD
            unit = "장치 1초" if dev is not None else "최근 1초(노트북 기준)"
            self.lbl_eeg.configure(text=f"EEG 수신: {unit}당 {received:.0f}개 · {q}", fg=col)
            r = list(eeg.recent)[-1024:]
            if r:
                m = float(np.mean(r))
                span = max(50.0, float(np.percentile(np.abs(np.array(r) - m), 99)) * 1.2)
                self._trace(self.cv_eeg, r, m - span, m + span)
        errs = [x for x in (eye.error, eeg.error if eeg else None) if x]
        self.lbl_err.configure(text="\n".join("오류: " + e for e in errs))

    @staticmethod
    def _trace(cv, ys, lo, hi, line=None):
        cv.delete("all")
        w, h = int(cv["width"]), int(cv["height"])
        if line is not None:
            y = h - (line - lo) / (hi - lo) * h
            cv.create_line(0, y, w, y, fill="#f0a0a0", dash=(3, 3))
        pts = []
        n = len(ys)
        for i, v in enumerate(ys):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                if len(pts) >= 4:
                    cv.create_line(*pts, fill="#0969da")
                pts = []
                continue
            pts += [i * w / max(n - 1, 1), h - (min(max(v, lo), hi) - lo) / (hi - lo) * h]
        if len(pts) >= 4:
            cv.create_line(*pts, fill="#0969da")


class App:
    def __init__(self, root, cfg):
        self.root = root
        self.cfg = cfg
        self.session = None
        self.threshold = None
        self.frame = None
        self.panel = None
        self._timer = None
        root.title("EEG·웹캠 졸음 기록" + (" [TEST]" if cfg.get("test") else ""))
        root.geometry("820x560")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Key>", self._on_key)
        self._key_handler = None
        self.show_setup()
        self._tick()

    # ---------- 공통 ----------
    def screen(self):
        if self.frame is not None:
            self.frame.destroy()
        self.panel = None
        self._key_handler = None
        if self._timer:
            self.root.after_cancel(self._timer)
            self._timer = None
        self.frame = tk.Frame(self.root, padx=20, pady=16)
        self.frame.pack(fill="both", expand=True)
        return self.frame

    def _tick(self):
        if self.panel is not None and self.panel.winfo_exists():
            self.panel.refresh()
        self.root.after(1000, self._tick)

    def _on_key(self, e):
        if self._key_handler:
            self._key_handler(e)

    def live_perclos(self):
        eye = self.session.eye
        now = clock.now()
        r = [(t, e) for t, e in list(eye.recent) if t > now - 8]
        tt = [t for t, _ in r]
        ee = [e for _, e in r]
        if len(tt) < 30:
            return None
        rows = labels.windows(tt, ee, self.threshold, [("live", now - 8, now)])
        return rows[0]["perclos"] if rows and rows[0]["perclos"] != "" else None

    def on_close(self):
        if self.session is None or self.session.summary is not None:
            self.root.destroy()
            return
        if messagebox.askyesno("기록 종료", "기록을 지금 끝낼까요? 지금까지의 기록은 저장됩니다."):
            self.session.log("aborted", self.session.phase or "")
            self.session.finish()
            self.root.destroy()

    # ---------- 1. 설정 ----------
    def show_setup(self):
        f = self.screen()
        cfg = self.cfg
        tk.Label(f, text="기록 설정", font=FONT_BIG).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        self.v_pid = tk.StringVar(value=cfg["participant_id"])
        self.v_ctx = tk.StringVar(value=cfg["context"])
        self.v_min = tk.IntVar(value=cfg["task_min"])
        self.v_port = tk.StringVar()
        self.v_fake_eeg = tk.BooleanVar(value=cfg["fake_eeg"])
        self.v_cam = tk.StringVar(value=str(cfg["camera"]))
        self.v_fake_cam = tk.BooleanVar(value=cfg["fake_camera"])

        r = 1
        tk.Label(f, text="식별번호", font=FONT).grid(row=r, column=0, sticky="w")
        tk.Entry(f, textvariable=self.v_pid, font=FONT, width=10).grid(row=r, column=1, sticky="w")
        r += 1
        tk.Label(f, text="장소", font=FONT).grid(row=r, column=0, sticky="w")
        box = tk.Frame(f)
        box.grid(row=r, column=1, sticky="w")
        for c in CONTEXTS:
            tk.Radiobutton(box, text=c, value=c, variable=self.v_ctx, font=FONT).pack(side="left")
        r += 1
        tk.Label(f, text="작업 시간(분)", font=FONT).grid(row=r, column=0, sticky="w")
        tk.Spinbox(f, from_=1, to=90, textvariable=self.v_min, font=FONT, width=5).grid(row=r, column=1, sticky="w")
        r += 1
        tk.Label(f, text="EEG 포트", font=FONT).grid(row=r, column=0, sticky="w", pady=(12, 0))
        self.cb_port = ttk.Combobox(f, textvariable=self.v_port, font=FONT, width=40, state="readonly")
        self.cb_port.grid(row=r, column=1, sticky="w", pady=(12, 0))
        tk.Button(f, text="새로고침", font=FONT, command=self._refresh_ports).grid(row=r, column=2, sticky="w",
                                                                              padx=6, pady=(12, 0))
        r += 1
        tk.Label(f, text="TGAM을 블루투스로 페어링하면 'COM' 포트가 생깁니다. 보통 '표준 직렬 over Bluetooth'.",
                 font=("Malgun Gothic", 9), fg=GREY).grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1
        tk.Checkbutton(f, text="가짜 EEG (장비 없이 시험)", variable=self.v_fake_eeg, font=FONT).grid(
            row=r, column=1, sticky="w")
        r += 1
        tk.Label(f, text="카메라 번호", font=FONT).grid(row=r, column=0, sticky="w", pady=(12, 0))
        tk.Entry(f, textvariable=self.v_cam, font=FONT, width=10).grid(row=r, column=1, sticky="w", pady=(12, 0))
        r += 1
        tk.Label(f, text="노트북 내장 카메라는 보통 0. 외장 웹캠이면 1.", font=("Malgun Gothic", 9), fg=GREY).grid(
            row=r, column=1, columnspan=2, sticky="w")
        r += 1
        tk.Checkbutton(f, text="가짜 웹캠 (카메라 없이 시험)", variable=self.v_fake_cam, font=FONT).grid(
            row=r, column=1, sticky="w")
        r += 1
        self.btn_connect = tk.Button(f, text="장치 연결 →", font=FONT_B, command=self._connect)
        self.btn_connect.grid(row=r, column=1, sticky="w", pady=(20, 0))
        self._refresh_ports()

    def _refresh_ports(self):
        ports = list_serial_ports()
        self._port_map = {f"{d} — {desc}": d for d, desc in ports}
        items = list(self._port_map) + [NO_EEG]
        self.cb_port["values"] = items
        want = self.cfg.get("com_port")
        sel = next((k for k, d in self._port_map.items() if d == want), None)
        if sel is None:
            # 블루투스 직렬 포트가 하나면 그것을 고른다
            bt = [k for k in self._port_map if "bluetooth" in k.lower() or "블루투스" in k]
            sel = bt[0] if len(bt) == 1 else items[0]
        self.v_port.set(sel)

    def _connect(self):
        cfg = self.cfg
        pid = self.v_pid.get().strip()
        if not pid:
            messagebox.showwarning("설정", "식별번호를 입력하세요.")
            return
        # 식별번호는 폴더 이름에 들어가므로 영문·숫자·_·-만 허용 (프로그램 폴더 밖에 쓰지 않도록)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", pid):
            messagebox.showwarning("설정", "식별번호는 영문, 숫자, _, - 만 쓸 수 있습니다. (예: P01)")
            return
        cfg.update(participant_id=pid, context=self.v_ctx.get(), task_min=int(self.v_min.get()),
                   fake_eeg=self.v_fake_eeg.get(), fake_camera=self.v_fake_cam.get(),
                   camera=self.v_cam.get().strip() or "0",
                   com_port="" if self.v_fake_eeg.get() else self._port_map.get(self.v_port.get(), ""))
        if not cfg["com_port"] and not cfg["fake_eeg"] and not messagebox.askyesno(
                "EEG 없음", "EEG 포트가 선택되지 않았습니다. EEG 없이 웹캠만 기록할까요?\n\n"
                            "TGAM을 쓰려면 '아니요'를 누르고 블루투스 연결 후 새로고침하세요."):
            return
        try:
            self.session = Session(cfg, HERE)
            self.session.start(HERE)
        except Exception as e:
            messagebox.showerror("연결 실패", f"{type(e).__name__}: {e}\n\n포트가 맞는지, TGAM 전원이 켜져 있는지 확인하세요.")
            if self.session:
                self.session.finish()
            self.session = None
            return
        self.show_check()

    # ---------- 2. 장치 확인 ----------
    def show_check(self):
        f = self.screen()
        tk.Label(f, text="장치 확인", font=FONT_BIG).pack(anchor="w")
        tk.Label(f, font=FONT, justify="left", anchor="w", text=(
            "• 얼굴 전체가 화면에 들어오고 눈에 초록 점이 찍히는지 보세요 (얼굴 인식 90% 이상).\n"
            "• 눈을 감으면 EAR 그래프가 빨간 점선 아래로 내려가야 합니다.\n"
            "• EEG는 약 512 Hz로 들어오고 신호 품질이 0(좋음)이어야 합니다. 전극과 귓불 클립을 확인하세요.")
        ).pack(anchor="w", pady=(4, 10))
        self.panel = StatusPanel(f, self)
        self.panel.pack(fill="x")
        self.threshold = None
        tk.Button(f, text="기록 시작 →", font=FONT_B, command=lambda: self.show_kss("start")).pack(
            anchor="e", pady=(12, 0))

    # ---------- 3. KSS ----------
    def show_kss(self, when):
        if when == "start" and self.session.eeg is not None:
            ps = self.session.eeg.poor_signal
            if (ps is None or ps >= 50) and not messagebox.askyesno(
                    "EEG 신호", "EEG 신호 품질이 좋지 않습니다. 그래도 시작할까요?"):
                return
        f = self.screen()
        self.session.set_phase(f"kss_{when}")
        title = "시작 전" if when == "start" else "마치며"
        tk.Label(f, text=f"{title}: 지금 얼마나 졸린가요?", font=FONT_BIG).pack(anchor="w", pady=(0, 10))
        tk.Label(f, text="숫자 키 1~9로도 고를 수 있습니다.", font=FONT, fg=GREY).pack(anchor="w")
        t_shown = clock.now()

        def choose(k):
            self.session.log(f"kss_{when}", k)
            self.session.log(f"kss_{when}_latency_ms", int((clock.now() - t_shown) * 1000))
            if when == "start":
                self.show_baseline("start", self.show_task)
            else:
                self.show_summary()

        for i, lab in enumerate(KSS_LABELS, 1):
            tk.Button(f, text=f"{i}  {lab}", font=FONT, anchor="w", width=60,
                      command=lambda k=i: choose(k)).pack(anchor="w", pady=1)

        def key(e):
            if e.char in "123456789" and e.char:
                choose(int(e.char))
        self._key_handler = key

    # ---------- 4. 눈 감기 / 뜨기 ----------
    def show_baseline(self, when, then):
        f = self.screen()
        self.session.set_phase(f"{when}_instructions")
        closed_s, open_s = self.cfg["baseline_closed_s"], self.cfg["baseline_open_s"]
        tk.Label(f, text="눈 감기 / 뜨기", font=FONT_BIG).pack(anchor="w")
        tk.Label(f, font=FONT_B, justify="left", text=(
            f"1. 편하게 앉아 눈을 감고 {closed_s}초 있습니다. 소리가 날 때까지 눈을 꼭 감고 있으세요.\n"
            f"2. 소리가 두 번 나면 눈을 뜨고, 화면 가운데 + 를 {open_s}초 바라봅니다. 눈을 깜빡여도 됩니다.\n"
            "3. 소리가 한 번 나면 끝입니다.\n\n"
            "※ 이 동안에는 말하기, 이 악물기, 고개 돌리기, 눈알 굴리기를 하지 마세요.\n"
            "   침 삼키기도 되도록 참아 주세요. 손은 무릎 위에 올리고 움직이지 마세요.\n\n"
            "이 구간으로 EEG alpha를 확인하고, 본인의 '뜬 눈'과 '감은 눈' 기준을 잡습니다.")
        ).pack(anchor="w", pady=10)
        tk.Button(f, text="시작 (눈 감기)", font=FONT_B, command=lambda: run()).pack(anchor="w", pady=10)

        def run():
            g = self.screen()
            msg = tk.Label(g, font=FONT_BIG)
            msg.pack(pady=(40, 0))
            big = tk.Label(g, font=FONT_HUGE)
            big.pack(expand=True)
            cnt = tk.Label(g, font=FONT_B, fg=GREY)
            cnt.pack()
            steps = [(f"{when}_eyes_closed", closed_s, "눈을 감으세요\n(눈알을 굴리지 마세요)", ""),
                     (f"{when}_eyes_open", open_s, "눈을 뜨고 + 를 보세요\n(눈을 깜빡여도 되지만, 눈알은 굴리지 마세요)", "+")]

            def step(i):
                if i == len(steps):
                    self.session.set_phase(None)
                    self.session.log("beep", f"{when}_baseline_end x1: {beep(self.root, 1)}")
                    if when == "start":
                        self._calibrate_live()
                    then()
                    return
                phase, dur, text, sym = steps[i]
                self.session.set_phase(phase)
                if i > 0:
                    self.session.log("beep", f"{phase} x2: {beep(self.root, 2)}")
                msg.configure(text=text)
                big.configure(text=sym)
                t_end = clock.now() + dur

                def count():
                    left = t_end - clock.now()
                    if left <= 0:
                        step(i + 1)
                        return
                    cnt.configure(text=f"{math.ceil(left)}초")
                    self._timer = self.root.after(200, count)
                count()
            step(0)

    def _calibrate_live(self):
        """작업 중 화면에 PERCLOS를 보여 주려고 시작 절차로 기준을 미리 잡는다 (저장 값은 끝에 다시 계산)."""
        s = self.session
        cal = labels.calibrate(s.eye.t, s.eye.ear, labels.phase_spans(s.events))
        self.threshold = cal["threshold"]
        s.log("eye_calibration_live", cal)

    # ---------- 5. 작업 ----------
    def open_note(self):
        """기록 폴더에 note_YYYYMMDD.txt 를 양식으로 만들고 메모장으로 연다 (이미 있으면 열기만)."""
        s = self.session
        try:
            m = re.search(r"_(\d{8})_\d{6}_", s.session_id)  # 식별번호_YYYYMMDD_HHMMSS_장소
            date = m.group(1) if m else datetime.now().strftime("%Y%m%d")
            note = s.dir / f"note_{date}.txt"
            if not note.exists():
                tpl = HERE / "notes_template.txt"
                text = tpl.read_text(encoding="utf-8") if tpl.exists() else "실험자 메모\n"
                text = text.replace("- 식별번호 / 날짜:", f"- 식별번호 / 날짜: {self.cfg['participant_id']} / {date}", 1)
                note.write_text(text, encoding="utf-8-sig")
            if sys.platform == "win32":
                os.startfile(note)
        except Exception as e:  # 메모 파일 문제로 기록이 멈추면 안 된다
            print(f"메모 파일을 열지 못했습니다: {e}")

    def show_task(self):
        f = self.screen()
        s = self.session
        s.set_phase("task")
        self.open_note()
        target = self.cfg["task_min"] * 60
        t0 = clock.now()
        tk.Label(f, text="평소처럼 작업하세요", font=FONT_BIG).pack(anchor="w")
        tk.Label(f, font=FONT, justify="left", text=(
            "• 이 창은 최소화해도 됩니다. 카메라가 얼굴을 계속 볼 수 있게만 해 주세요.\n"
            "• 졸리면 참지 않아도 됩니다. 목표 시간이 되면 소리가 나고 이 창이 앞으로 나옵니다.")
        ).pack(anchor="w", pady=(4, 8))
        clock_lbl = tk.Label(f, font=FONT_BIG, fg="#0969da")
        clock_lbl.pack(anchor="w")
        self.panel = StatusPanel(f, self, preview=False)
        self.panel.pack(fill="x", pady=(8, 0))
        btn = tk.Button(f, text="작업 끝 → 마무리 절차", font=FONT_B)
        btn.pack(anchor="e", pady=(10, 0))
        reached = {"v": False}

        def finish_task():
            if not reached["v"]:
                if not messagebox.askyesno("작업 끝", "아직 목표 시간 전입니다. 지금 마무리할까요?"):
                    return
                s.log("task_end_early", round(clock.now() - t0, 1))
            self.show_baseline("end", lambda: self.show_kss("end"))
        btn.configure(command=finish_task)

        def count():
            el = clock.now() - t0
            clock_lbl.configure(text=f"{mmss(el)} / {mmss(target)}")
            if el >= target and not reached["v"]:
                reached["v"] = True
                s.log("task_target_reached")
                self.root.deiconify()
                self.root.lift()
                self.root.attributes("-topmost", True)
                self.root.after(500, lambda: self.root.attributes("-topmost", False))
                clock_lbl.configure(fg=GOOD)
                btn.configure(bg="#dafbe1")
                s.log("beep", f"task_end x3: {beep(self.root, 3)}")
            self._timer = self.root.after(500, count)
        count()

    # ---------- 6. 요약 ----------
    def show_summary(self):
        s = self.session
        s.set_phase(None)
        f = self.screen()
        tk.Label(f, text="저장 중…", font=FONT_BIG).pack()
        self.root.update()
        summ = s.finish()
        f = self.screen()
        tk.Label(f, text="기록 끝", font=FONT_BIG).pack(anchor="w")
        cal, eye = summ["eye_calibration"], summ["eye"]
        lines = [
            f"세션: {summ['session_id']}  ({summ['duration_min']}분)",
            f"KSS: 시작 {summ['kss'].get('kss_start', '-')} → 끝 {summ['kss'].get('kss_end', '-')}",
            "",
            f"웹캠: {eye['frames']}프레임, {eye['fps']} fps, 얼굴 인식 {eye['face_found_ratio'] * 100:.0f}%",
            f"눈 기준: 뜬 눈 EAR {cal['ear_open']}, 감은 눈 {cal['ear_closed']}, 감김 기준 {cal['threshold']}"
            + (" (기본값 사용: 시작 절차에서 기준을 못 잡음)" if cal["source"] == "default" else ""),
            f"8초 구간: 전체 {eye['windows']}개, 작업 중 유효 {eye['task_windows_valid']}개, "
            f"작업 중 평균 PERCLOS {eye['task_perclos_mean']}",
        ]
        if "eeg" in summ:
            e = summ["eeg"]
            basis = " (장치 시계 기준)" if e.get("clock_ratio") else ""
            lines += ["", f"EEG: {e['samples']}샘플, 평균 {e['rate_hz']} Hz{basis}, 체크섬 오류 {e['checksum_errors']}"]
            for when, a in e["alpha_check"].items():
                ok = "좋음" if a["ratio"] >= 1.5 else "약함 — 전극 위치/접촉 확인"
                lines.append(f"alpha 눈 감음/뜸 비율 ({'시작' if when == 'start' else '끝'}): {a['ratio']}  {ok}")
        for k in ("eeg", "eye"):
            if summ.get(k, {}).get("error"):
                lines.append(f"오류({k}): {summ[k]['error']}")
        lines += ["", f"저장 폴더: {s.dir}"]
        tk.Label(f, text="\n".join(lines), font=FONT, justify="left", anchor="w").pack(anchor="w", pady=10)
        row = tk.Frame(f)
        row.pack(anchor="w")
        if sys.platform == "win32":
            tk.Button(row, text="폴더 열기", font=FONT, command=lambda: os.startfile(s.dir)).pack(side="left")
        tk.Button(row, text="닫기", font=FONT, command=self.root.destroy).pack(side="left", padx=8)


def _make_root():
    """tk.Tk()를 만든다. 실패하면 Tcl/Tk 경로를 이 Python 설치 폴더 것으로 강제로 바꿔 한 번 더 시도한다.

    컴퓨터에 다른 프로그램이 TCL_LIBRARY / TK_LIBRARY 환경 변수를 설정해 두면
    버전이 다른 Tcl 파일을 읽어 "invalid command name tcl_findLibrary" 오류가 난다.
    """
    try:
        return tk.Tk()
    except tk.TclError as first:
        before = {k: os.environ.get(k) for k in ("TCL_LIBRARY", "TK_LIBRARY")}
        tcl_root = Path(sys.base_prefix) / "tcl"
        dirs = {"TCL_LIBRARY": tcl_root / f"tcl{tk.TclVersion}", "TK_LIBRARY": tcl_root / f"tk{tk.TkVersion}"}
        if not all(d.is_dir() for d in dirs.values()):
            raise
        for k, d in dirs.items():
            os.environ[k] = str(d)
        print(f"Tcl/Tk 경로를 다시 지정합니다: {before} -> {dict((k, str(d)) for k, d in dirs.items())}")
        try:
            return tk.Tk()
        except tk.TclError:
            print(f"처음 오류: {first}")
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="절차를 짧게 (작업 1분, 눈 감기/뜨기 15초)")
    ap.add_argument("--fake", action="store_true", help="가짜 EEG·웹캠")
    a = ap.parse_args()
    root = _make_root()
    App(root, load_config(a.test, a.fake))
    root.mainloop()


if __name__ == "__main__":
    main()
