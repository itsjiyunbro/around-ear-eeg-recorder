"""EEG와 웹캠이 함께 쓰는 하나의 시계.

time.time()은 윈도우 시간 동기화로 중간에 뛸 수 있어서, 프로그램 시작 때 한 번만
Unix 시각을 읽고 그 뒤로는 perf_counter(단조 증가)로 흐른 시간을 더한다.
값은 Unix 초라서 다른 기록과도 맞출 수 있다.
"""
import time

_T0 = time.time()
_P0 = time.perf_counter()


def now():
    return _T0 + (time.perf_counter() - _P0)
