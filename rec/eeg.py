"""TGAM 수신 스레드. 블루투스 COM 포트(또는 가짜 신호)에서 바이트를 읽어 해석하고 CSV로 저장한다.

저장 파일
  eeg_raw.csv     sample, t, raw     (512 Hz. t는 그 샘플이 든 바이트 묶음을 받은 시각)
  eeg_values.csv  t, poor_signal, attention, meditation, blink, delta … mid_gamma  (약 1초마다)

블루투스는 바이트를 몰아서 보내기 때문에 t는 몇 ms 단위로 계단처럼 같다. 정확한 시각은
분석할 때 sample 번호와 512 Hz로 다시 맞춘다 (sample 번호가 기준, t는 확인용).

수신 속도는 장치 시계 기준으로 센다 (2026-11-15). TGAM은 자기 시계로 1초마다 값 패킷(신호 품질·대역 파워)을
보내므로, 값 패킷 사이에 든 raw 개수 = 장치 1초당 샘플 수(정상이면 512). 노트북 시계로 세면 두 시계가 약 0.4%
달라서 514처럼 보인다(P00 확인). 두 시계 비율은 clock_ratio로 따로 남긴다.
"""
import csv
import math
import random
import threading
import time
from array import array
from collections import deque

from . import clock
from .thinkgear import BAND_NAMES, ThinkGearParser, raw_packet, values_packet

FS = 512


def list_serial_ports():
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [(p.device, p.description) for p in list_ports.comports()]


class SerialSource:
    def __init__(self, port, baud):
        import serial
        self.name = f"{port} @ {baud}"
        self._ser = serial.Serial(port, baud, timeout=0.2)

    def read(self):
        return self._ser.read(max(1, self._ser.in_waiting))

    def close(self):
        self._ser.close()


class FakeSource:
    """장비 없이 시험하는 가짜 TGAM. 진짜와 같은 패킷 바이트를 만들어 해석기까지 거치게 한다.
    sim['eyes_closed']가 True이면 10 Hz alpha를 크게 넣는다."""

    def __init__(self, sim):
        self.name = "가짜 EEG"
        self.sim = sim
        self._n = 0
        self._next = time.perf_counter()
        self._pink = 0.0

    def read(self):
        self._next += 16 / FS
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        out = bytearray()
        closed = self.sim.get("eyes_closed", False)
        for _ in range(16):
            t = self._n / FS
            self._pink = 0.97 * self._pink + random.gauss(0, 12)
            alpha = (60 if closed else 15) * math.sin(2 * math.pi * 10 * t)
            out += raw_packet(int(self._pink + alpha + random.gauss(0, 8)))
            self._n += 1
            if self._n % FS == 0:
                a = 30000 if closed else 8000
                out += values_packet(0, 50, 50, [90000, 30000, a, a // 2, 9000, 7000, 3000, 2000])
        return bytes(out)

    def close(self):
        pass


class EegRecorder(threading.Thread):
    def __init__(self, source, out_dir):
        super().__init__(daemon=True)
        self.source = source
        self.raw = array("h")                 # 전체 raw (alpha 확인용, 1시간 ≈ 3.7 MB)
        self.recent = deque(maxlen=FS * 4)    # 화면 표시용
        self.poor_signal = None
        self.last_values_t = None
        self.error = None
        self._halt = threading.Event()
        self._rate = deque()                 # (수신 시각, 이번에 받은 샘플 수), 최근 1초
        self._rate_lock = threading.Lock()
        self._f_raw = open(out_dir / "eeg_raw.csv", "w", newline="", encoding="utf-8")
        self._w_raw = csv.writer(self._f_raw)
        self._w_raw.writerow(["sample", "t", "raw"])
        self._f_val = open(out_dir / "eeg_values.csv", "w", newline="", encoding="utf-8")
        self._w_val = csv.writer(self._f_val)
        self._w_val.writerow(["t", "poor_signal", "attention", "meditation", "blink"] + BAND_NAMES)
        self._t_chunk = 0.0
        self._marks = deque(maxlen=3)        # 최근 값 패킷 때의 (노트북 시각, raw 개수)
        self._first_mark = None              # 첫 값 패킷 때의 (노트북 시각, raw 개수)
        self._dev_seconds = 0                # 첫 값 패킷 이후 흐른 장치 초 수
        self.parser = ThinkGearParser(self._on_raw, self._on_values)

    @property
    def n_samples(self):
        return len(self.raw)

    def samples_last_second(self):
        """호출 시점 직전 1초 동안 수신한 EEG 샘플 개수. 시간 비례 환산 없음."""
        with self._rate_lock:
            cutoff = clock.now() - 1.0
            while self._rate and self._rate[0][0] <= cutoff:
                self._rate.popleft()
            return sum(count for _, count in self._rate)

    @staticmethod
    def _n_seconds(dt):
        """값 패킷 간격(노트북 초) → 장치 초 수. 패킷이 체크섬 오류로 빠지면 2, 3초가 된다."""
        return max(1, round(dt))

    def samples_per_device_second(self):
        """마지막 두 값 패킷 사이 raw 개수 ÷ 장치 초 수. 아직 모르면 None."""
        if len(self._marks) < 2:
            return None
        (t0, n0), (t1, n1) = self._marks[-2], self._marks[-1]
        return (n1 - n0) / self._n_seconds(t1 - t0)

    def rate_summary(self):
        """세션 전체: 장치 시계 기준 Hz, 노트북 시계 기준 Hz, 노트북 초 / 장치 초."""
        if self._first_mark is None or not self._marks or self._dev_seconds == 0:
            return None
        (ta, na), (tb, nb) = self._first_mark, self._marks[-1]
        return {"device_hz": round((nb - na) / self._dev_seconds, 2),
                "laptop_hz": round((nb - na) / (tb - ta), 2) if tb > ta else None,
                "clock_ratio": round((tb - ta) / self._dev_seconds, 5)}

    def _on_raw(self, v):
        self._w_raw.writerow([len(self.raw), f"{self._t_chunk:.3f}", v])
        self.raw.append(v)
        self.recent.append(v)

    def _on_values(self, d):
        self.last_values_t = self._t_chunk
        if "poor_signal" in d or "bands" in d:            # 1초 값 패킷 (깜빡임만 담긴 패킷은 제외)
            mark = (self._t_chunk, len(self.raw))
            if self._marks:
                self._dev_seconds += self._n_seconds(mark[0] - self._marks[-1][0])
            else:
                self._first_mark = mark
            self._marks.append(mark)
        if "poor_signal" in d:
            self.poor_signal = d["poor_signal"]
        bands = d.get("bands") or [""] * 8
        self._w_val.writerow([f"{self._t_chunk:.3f}", d.get("poor_signal", ""), d.get("attention", ""),
                              d.get("meditation", ""), d.get("blink", "")] + bands)

    def run(self):
        last_flush = time.monotonic()
        try:
            while not self._halt.is_set():
                data = self.source.read()
                if not data:
                    continue
                self._t_chunk = clock.now()
                before = len(self.raw)
                self.parser.feed(data)
                received = len(self.raw) - before
                with self._rate_lock:
                    self._rate.append((self._t_chunk, received))
                    cutoff = self._t_chunk - 1.0
                    while self._rate and self._rate[0][0] <= cutoff:
                        self._rate.popleft()
                if time.monotonic() - last_flush > 1.0:
                    self._f_raw.flush()
                    self._f_val.flush()
                    last_flush = time.monotonic()
        except Exception as e:  # 블루투스 끊김 등. 지금까지 받은 데이터는 남긴다.
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.source.close()
            self._f_raw.close()
            self._f_val.close()

    def stop(self):
        self._halt.set()
        self.join(timeout=3)
