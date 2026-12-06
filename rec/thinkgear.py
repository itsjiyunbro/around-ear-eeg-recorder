"""TGAM(ThinkGear) 시리얼 패킷 해석기. android_app의 ThinkGearParser.kt를 Python으로 옮긴 것.

패킷: 0xAA 0xAA [길이 ≤169] [페이로드] [체크섬 = ~(페이로드 합) & 0xFF]
페이로드 안의 값: [0x55 확장 코드…] [코드] ([길이], 코드 ≥ 0x80일 때) [값]
  0x02 신호 품질 (0 좋음 ~ 200 전극이 피부에 닿지 않음)
  0x04 Attention, 0x05 Meditation (0~100, NeuroSky 자체 지표)
  0x16 눈 깜빡임 세기
  0x80 raw EEG 1샘플 (2바이트 부호 있는 정수, 512 Hz)
  0x83 대역 파워 8개 (각 3바이트), 1초마다
"""

BAND_NAMES = ["delta", "theta", "low_alpha", "high_alpha",
              "low_beta", "high_beta", "low_gamma", "mid_gamma"]

_SYNC1, _SYNC2, _LEN, _PAYLOAD, _CHECKSUM = range(5)


class ThinkGearParser:
    def __init__(self, on_raw, on_values):
        """on_raw(value:int), on_values(dict) — dict 키: poor_signal, attention,
        meditation, blink, bands(list[int] 8개). 패킷에 없는 값은 키가 없다."""
        self.on_raw = on_raw
        self.on_values = on_values
        self.packets = 0
        self.checksum_errors = 0
        self._st = _SYNC1
        self._payload = bytearray()
        self._len = 0

    def feed(self, data):
        for b in data:
            self._feed(b)

    def _feed(self, b):
        st = self._st
        if st == _SYNC1:
            if b == 0xAA:
                self._st = _SYNC2
        elif st == _SYNC2:
            self._st = _LEN if b == 0xAA else _SYNC1
        elif st == _LEN:
            if b == 0xAA:              # 동기 바이트가 더 이어지는 경우
                return
            if b > 169:
                self._st = _SYNC1
                return
            self._len = b
            self._payload = bytearray()
            self._st = _CHECKSUM if b == 0 else _PAYLOAD
        elif st == _PAYLOAD:
            self._payload.append(b)
            if len(self._payload) == self._len:
                self._st = _CHECKSUM
        else:
            if (~sum(self._payload)) & 0xFF == b:
                self.packets += 1
                self._parse(self._payload)
            else:
                self.checksum_errors += 1
            self._st = _SYNC1

    def _parse(self, p):
        vals = {}
        i, n = 0, len(p)
        while i < n:
            while i < n and p[i] == 0x55:   # 확장 코드는 TGAM에서 쓰지 않음
                i += 1
            if i >= n:
                break
            code = p[i]
            i += 1
            if code >= 0x80:
                if i >= n:
                    return
                vlen = p[i]
                i += 1
            else:
                vlen = 1
            if i + vlen > n:
                return
            if code == 0x02:
                vals["poor_signal"] = p[i]
            elif code == 0x04:
                vals["attention"] = p[i]
            elif code == 0x05:
                vals["meditation"] = p[i]
            elif code == 0x16:
                vals["blink"] = p[i]
            elif code == 0x80 and vlen == 2:
                v = (p[i] << 8) | p[i + 1]
                self.on_raw(v - 0x10000 if v >= 0x8000 else v)
            elif code == 0x83 and vlen == 24:
                vals["bands"] = [(p[i + 3 * k] << 16) | (p[i + 3 * k + 1] << 8) | p[i + 3 * k + 2]
                                 for k in range(8)]
            i += vlen
        if vals:
            self.on_values(vals)


def make_packet(payload):
    """시험용: 페이로드를 TGAM 패킷 바이트로 만든다."""
    payload = bytes(payload)
    return b"\xAA\xAA" + bytes([len(payload)]) + payload + bytes([(~sum(payload)) & 0xFF])


def raw_packet(value):
    v = value & 0xFFFF
    return make_packet([0x80, 2, v >> 8, v & 0xFF])


def values_packet(poor_signal, attention, meditation, bands):
    p = [0x02, poor_signal, 0x04, attention, 0x05, meditation, 0x83, 24]
    for x in bands:
        x = max(0, min(int(x), 0xFFFFFF))
        p += [x >> 16, (x >> 8) & 0xFF, x & 0xFF]
    return make_packet(p)
