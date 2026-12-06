"""프레임별 EAR → 8초 구간 PERCLOS·깜빡임 라벨, 그리고 EEG alpha 확인.

PERCLOS = 눈 감긴 시간 / 전체 시간   (SEED-VIG와 같은 정의, 8초 구간)
  - '감김' = P80: 눈이 80% 이상 감김. 본인의 뜬 눈 EAR(open)과 감은 눈 EAR(closed)을
    시작 절차에서 재서  EAR ≤ closed + 0.2·(open − closed)  이면 감김으로 본다.
  - SEED-VIG의 눈 감긴 시간은 깜빡임 + 길게 감음(CLOS)을 합친 값이라, 짧은 깜빡임도 빼지 않고 넣는다.
  - 전체 시간은 얼굴이 잡힌 시간. 얼굴 놓친 비율이 높은 구간은 valid=0.
"""
import math

import numpy as np

WIN_S = 8.0
P80 = 0.2                 # 감김 기준: 열린 정도 20% 이하
BLINK_MAX_S = 0.5         # 이보다 길게 감으면 깜빡임이 아니라 '길게 감음'
MAX_FRAME_GAP_S = 0.2     # 프레임 사이가 이보다 길면 그 사이는 빠진 시간으로 본다
SETTLE_S = 5.0            # 눈 감기/뜨기 구간은 신호음에 반응해 눈을 감고 뜨는 앞 5초를 뺀다
MAX_MISSING = 0.25        # 8초 중 얼굴 놓친 비율이 이보다 크면 valid=0
DEFAULT_OPEN, DEFAULT_CLOSED = 0.28, 0.10
AWAKE_MAX, TIRED_MAX = 0.35, 0.7   # SEED-VIG 3단계: 깨어 있음 < 0.35 ≤ 피곤 < 0.7 ≤ 졸림


def phase_spans(events):
    """events: [(t, event, value)] → [(phase, t_start, t_end)]"""
    spans, cur = [], None
    for t, ev, val in events:
        if ev == "phase_start":
            if cur:
                spans.append((cur[0], cur[1], t))
            cur = (val, t)
        elif ev == "phase_end" and cur:
            spans.append((cur[0], cur[1], t))
            cur = None
    return spans


def calibrate(t, ear, spans):
    """시작 눈 뜨기/감기 구간의 EAR 중앙값으로 감김 기준을 잡는다. 못 잡으면 기본값."""
    t, ear = np.asarray(t, float), np.asarray(ear, float)

    def med(phase):
        for name, a, b in spans:
            if name == phase:
                # 앞뒤 5초는 지시를 듣고 눈을 감고 뜨는 시간이라 뺀다
                m = (t >= a + 5) & (t <= b - 2) & ~np.isnan(ear)
                if m.sum() >= 30:
                    return float(np.median(ear[m]))
        return None

    e_open, e_closed = med("start_eyes_open"), med("start_eyes_closed")
    source = "start_baseline"
    if e_open is None or e_closed is None or e_open - e_closed < 0.05:
        e_open, e_closed, source = DEFAULT_OPEN, DEFAULT_CLOSED, "default"
    return {"ear_open": round(e_open, 4), "ear_closed": round(e_closed, 4),
            "threshold": round(e_closed + P80 * (e_open - e_closed), 4), "source": source}


def frame_durations(t):
    t = np.asarray(t, float)
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
    return np.where(dt > MAX_FRAME_GAP_S, 0.0, dt)


def closure_runs(t, closed, dur, face):
    """연속으로 감긴 프레임 묶음 → [(시작 시각, 지속 시간)].
    얼굴을 잠깐 놓친 프레임은 묶음을 끊지 않고 건너뛴다."""
    runs, start, acc = [], None, 0.0
    for ti, c, d, f in zip(t, closed, dur, face):
        if not f:
            continue
        if c:
            if start is None:
                start, acc = ti, 0.0
            acc += d
        elif start is not None:
            runs.append((start, acc))
            start = None
    if start is not None:
        runs.append((start, acc))
    return runs


def state(perclos):
    if perclos == "":
        return ""
    return "awake" if perclos < AWAKE_MAX else "tired" if perclos < TIRED_MAX else "drowsy"


def windows(t, ear, threshold, spans, pitch=None):
    """단계(phase)마다 시작 시각부터 8초씩 겹치지 않게 자른 구간별 라벨.
    한 구간이 두 단계에 걸치지 않도록 단계 끝에 남는 8초 미만은 버린다."""
    t, ear = np.asarray(t, float), np.asarray(ear, float)
    pitch = np.full(len(t), np.nan) if pitch is None else np.asarray(pitch, float)
    face = ~np.isnan(ear)
    closed = face & (ear <= threshold)
    dur = frame_durations(t)
    runs = closure_runs(t, closed, dur, face)
    out = []
    for phase, p0, p1 in spans:
        if phase.endswith(("eyes_closed", "eyes_open")):
            p0 += SETTLE_S
        for k in range(int((p1 - p0) // WIN_S)):
            a, b = p0 + k * WIN_S, p0 + (k + 1) * WIN_S
            m = (t >= a) & (t < b)
            valid_s = float(dur[m & face].sum())
            closed_s = float(dur[m & closed].sum())
            missing = max(0.0, 1 - valid_s / WIN_S)
            rw = [d for (s, d) in runs if a <= s < b]
            blinks = [d for d in rw if d < BLINK_MAX_S]
            perclos = round(closed_s / valid_s, 4) if valid_s > 0 else ""
            pm = pitch[m & ~np.isnan(pitch)]
            out.append({
                "window": len(out), "phase": phase, "phase_window": k,
                "t_start": round(a, 3), "t_end": round(b, 3),
                "perclos": perclos, "state": state(perclos),
                "blink_count": len(blinks),
                "blink_mean_dur_s": round(float(np.mean(blinks)), 3) if blinks else "",
                "long_closure_s": round(sum(d for d in rw if d >= BLINK_MAX_S), 3),
                "ear_mean": round(float(np.nanmean(ear[m])), 4) if (m & face).any() else "",
                "pitch_mean": round(float(pm.mean()), 1) if len(pm) else "",
                "pitch_std": round(float(pm.std()), 2) if len(pm) else "",
                "face_missing": round(missing, 3),
                "valid": int(missing <= MAX_MISSING),
            })
    return out


def band_power(x, fs, lo, hi, seg_s=2.0):
    """Welch 방식 평균 파워 (numpy만 사용)."""
    x = np.asarray(x, float)
    n = int(seg_s * fs)
    if len(x) < n:
        return float("nan")
    win = np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f >= lo) & (f <= hi)
    ps = []
    for s in range(0, len(x) - n + 1, n // 2):
        seg = x[s:s + n]
        seg = seg - seg.mean()
        ps.append(np.abs(np.fft.rfft(seg * win)) ** 2)
    return float(np.mean(ps, axis=0)[band].mean())


def alpha_check(raw, fs, phase_samples):
    """눈 감기/뜨기 구간의 alpha(8–12 Hz) 파워 비율. phase_samples: {phase: (시작 sample, 끝 sample)}
    비율이 1보다 확실히 크면(보통 1.5~2 이상) 전극이 뇌파를 잡고 있다는 뜻."""
    res = {}
    for when in ("start", "end"):
        c = phase_samples.get(f"{when}_eyes_closed")
        o = phase_samples.get(f"{when}_eyes_open")
        if not c or not o:
            continue
        skip = 5 * fs
        pc = band_power(raw[c[0] + skip:c[1]], fs, 8, 12)
        po = band_power(raw[o[0] + skip:o[1]], fs, 8, 12)
        if not (math.isnan(pc) or math.isnan(po) or po == 0):
            res[when] = {"alpha_closed": round(pc, 1), "alpha_open": round(po, 1),
                         "ratio": round(pc / po, 2)}
    return res
