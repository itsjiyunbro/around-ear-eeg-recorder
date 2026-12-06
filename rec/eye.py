"""웹캠 → MediaPipe Face Landmarker → 눈 열린 정도(EAR). 영상은 저장하지 않고 숫자만 남긴다.

EAR (Soukupová & Čech, 2016) = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)
MediaPipe 478점 중 눈꺼풀 점 6개(p1…p6)를 쓴다.

저장 파일
  eye_frames.csv  frame, t, face, ear_left, ear_right, ear, pitch, yaw, roll   (웹캠 한 장마다)
                  pitch/yaw/roll: 머리 각도(도). 고개 떨굼을 보려고 같이 남긴다.
"""
import csv
import math
import random
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from . import clock

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# p1(바깥 눈꼬리), p2, p3(위 눈꺼풀), p4(안쪽 눈꼬리), p5, p6(아래 눈꺼풀)
# 'left/right'는 사람 기준이 아니라 화면(영상) 기준 왼쪽/오른쪽.
EYE_LEFT = [33, 160, 158, 133, 153, 144]
EYE_RIGHT = [362, 385, 387, 263, 373, 380]


def ear(pts):
    d = math.dist
    return (d(pts[1], pts[5]) + d(pts[2], pts[4])) / (2.0 * d(pts[0], pts[3]))


def head_angles(m):
    """MediaPipe 얼굴 변환 행렬(4×4) → (pitch, yaw, roll) 도.
    부호와 0점은 카메라 위치에 따라 다르니, 같은 세션의 시작 눈 뜨기 구간과 비교해서 쓴다."""
    r = [[m[i][j] for j in range(3)] for i in range(3)]
    pitch = math.degrees(math.atan2(r[2][1], r[2][2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -r[2][0]))))
    roll = math.degrees(math.atan2(r[1][0], r[0][0]))
    return pitch, yaw, roll


def ensure_model(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".download")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


class FaceEar:
    """사진 한 장에서 EAR 계산. VIDEO 모드라 시각(ms)이 계속 증가해야 한다."""

    def __init__(self, model_path):
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(
            # 경로 대신 파일 내용을 넘긴다: MediaPipe는 Windows에서 한글 등이 들어간 경로를 못 연다
            base_options=BaseOptions(model_asset_buffer=Path(ensure_model(model_path)).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            output_facial_transformation_matrixes=True,
            num_faces=1)
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ms = -1

    def process(self, frame_bgr, t_ms):
        """→ (ear_left, ear_right, 눈 점 픽셀 좌표 목록, (pitch, yaw, roll)) / 얼굴이 없으면 None"""
        import cv2
        import mediapipe as mp
        t_ms = max(int(t_ms), self._last_ms + 1)
        self._last_ms = t_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        h, w = frame_bgr.shape[:2]
        # 정규화 좌표는 가로세로 비율이 달라서 픽셀 단위로 바꾼 뒤 거리를 잰다.
        left = [(lm[i].x * w, lm[i].y * h) for i in EYE_LEFT]
        right = [(lm[i].x * w, lm[i].y * h) for i in EYE_RIGHT]
        pose = (head_angles(res.facial_transformation_matrixes[0])
                if res.facial_transformation_matrixes else (float("nan"),) * 3)
        return ear(left), ear(right), left + right, pose

    def close(self):
        self._lm.close()


class EyeRecorder(threading.Thread):
    """프레임마다 EAR을 계산해 저장. 화면 미리보기용으로 최근 값과 작은 이미지를 들고 있다."""

    def __init__(self, out_dir, camera=0, model_path="models/face_landmarker.task",
                 width=640, height=480):
        super().__init__(daemon=True)
        self.camera = camera
        self.model_path = model_path
        self.size = (width, height)
        self.t = []        # 분석용으로 메모리에도 들고 있는다 (1시간 30 fps ≈ 10만 프레임)
        self.ear = []      # 얼굴이 없으면 nan
        self.pitch = []
        self.recent = deque(maxlen=300)
        self.preview_png = None
        self.show_preview = True
        self.error = None
        self.ready = threading.Event()
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._f = open(out_dir / "eye_frames.csv", "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["frame", "t", "face", "ear_left", "ear_right", "ear", "pitch", "yaw", "roll"])

    @property
    def n_frames(self):
        return len(self.t)

    def fps(self):
        if len(self.t) < 30:
            return 0.0
        dt = self.t[-1] - self.t[-30]
        return 29 / dt if dt > 0 else 0.0

    def face_ratio(self, seconds=5.0):
        r = [e for (tt, e) in list(self.recent) if tt > clock.now() - seconds]
        return sum(not math.isnan(e) for e in r) / len(r) if r else 0.0

    def _record(self, t, res):
        nan = float("nan")
        if res is None:
            el = er = e = nan
            pose = (nan, nan, nan)
        else:
            el, er, _, pose = res
            e = (el + er) / 2

        def fmt(x, d):
            return "" if math.isnan(x) else f"{x:.{d}f}"
        self._w.writerow([len(self.t), f"{t:.3f}", int(res is not None),
                          fmt(el, 4), fmt(er, 4), fmt(e, 4), fmt(pose[0], 1), fmt(pose[1], 1), fmt(pose[2], 1)])
        self.t.append(t)
        self.ear.append(e)
        self.pitch.append(pose[0])
        self.recent.append((t, e))

    def _open_camera(self):
        import cv2
        import sys
        if isinstance(self.camera, int) and sys.platform == "win32":
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)   # 윈도우에서 여는 속도가 빠름
        else:
            cap = cv2.VideoCapture(self.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            raise RuntimeError(f"카메라 {self.camera}를 열 수 없습니다")
        return cap

    def _make_preview(self, frame, res):
        import base64
        import cv2
        small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
        if res is not None:
            s = 320 / frame.shape[1]
            for (x, y) in res[2]:
                cv2.circle(small, (int(x * s), int(y * s)), 2, (0, 255, 0), -1)
        ok, buf = cv2.imencode(".png", small)
        if ok:
            with self._lock:
                self.preview_png = base64.b64encode(buf.tobytes())

    def run(self):
        cap = face = None
        video_file = not isinstance(self.camera, int)
        try:
            face = FaceEar(self.model_path)
            cap = self._open_camera()
            src_fps = cap.get(5) or 30   # 5 = CAP_PROP_FPS
            t_start = clock.now()
            self.ready.set()
            last_flush = time.monotonic()
            i = 0
            while not self._halt.is_set():
                ok, frame = cap.read()
                if not ok:
                    if video_file:
                        break
                    continue
                # 시험용 동영상 파일은 실제 시각 대신 영상 안의 시각을 쓴다.
                t = t_start + i / src_fps if video_file else clock.now()
                i += 1
                res = face.process(frame, (t - t_start) * 1000)
                self._record(t, res)
                if self.show_preview and i % 3 == 0:
                    self._make_preview(frame, res)
                if time.monotonic() - last_flush > 1.0:
                    self._f.flush()
                    last_flush = time.monotonic()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.ready.set()
            if cap is not None:
                cap.release()
            if face is not None:
                face.close()
            self._f.close()

    def get_preview(self):
        with self._lock:
            return self.preview_png

    def stop(self):
        self._halt.set()
        self.join(timeout=3)


class FakeEyeRecorder(EyeRecorder):
    """장비 없이 시험하는 가짜 웹캠. 30 fps로 EAR만 만든다 (MediaPipe를 거치지 않음).
    sim['eyes_closed']이면 감은 눈, 아니면 깜빡임을 섞고 sim['drowsy'](0~1)만큼 천천히 감는다."""

    def __init__(self, out_dir, sim):
        super().__init__(out_dir)
        self.sim = sim
        self.show_preview = False

    def run(self):
        self.ready.set()
        nxt = time.perf_counter()
        blink_left = 0
        try:
            while not self._halt.is_set():
                nxt += 1 / 30
                d = nxt - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                drowsy = self.sim.get("drowsy", 0.0)
                if self.sim.get("eyes_closed"):
                    e = 0.08
                elif blink_left > 0:
                    blink_left -= 1
                    e = 0.07
                else:
                    if random.random() < (0.3 + 0.3 * drowsy) / 30:     # 분당 18~36회 깜빡임
                        blink_left = int(4 + 20 * drowsy * random.random())
                    e = 0.30 - 0.15 * drowsy * random.random()
                e += random.gauss(0, 0.01)
                pose = (-10 - 15 * drowsy * random.random(), random.gauss(0, 2), random.gauss(0, 1))
                res = None if random.random() < 0.02 else (e, e, [], pose)
                self._record(clock.now(), res)
        finally:
            self._f.close()
