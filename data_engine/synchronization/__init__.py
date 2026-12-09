"""Session clock mapping, bounded correlation and gap-aware interpolation."""
from bisect import bisect_left
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, hypot, isfinite
from statistics import fmean, median
from typing import Iterable

NS = 1_000_000_000
TICKS_NS = {"ns": 1, "us": 1000, "ms": 1_000_000, "s": NS}
Series = list[tuple[int, float | None]]

def to_ns(stamp: int | float, unit: str) -> int:
    if unit not in TICKS_NS:
        raise ValueError(f"unknown timestamp unit: {unit}")
    return round(Decimal(str(stamp))*TICKS_NS[unit])

@dataclass(frozen=True)
class ClockMap:
    alpha: float
    device_origin_ns: int
    global_origin_ns: int
    residual_rms_s: float | None
    max_error_s: float | None
    method: str
    anchor_count: int = 0
    correlation: float | None = None
    device_valid_from_ns: int | None = None
    device_valid_to_ns: int | None = None

    def __post_init__(self):
        if not isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("clock slope must be finite and positive")
        for error in (self.residual_rms_s, self.max_error_s):
            if error is not None and (not isfinite(error) or error < 0):
                raise ValueError("clock errors must be finite and nonnegative")
        if (self.device_valid_from_ns is None) != (self.device_valid_to_ns is None):
            raise ValueError("clock validity requires both endpoints")
        if (self.device_valid_from_ns is not None
                and self.device_valid_from_ns > self.device_valid_to_ns):
            raise ValueError("invalid clock validity interval")

    @property
    def drift_ppm(self) -> float:
        return (self.alpha-1.)*1e6

    @property
    def beta_ns(self) -> int:
        # Rounded intercept for display. Mapping uses centered arithmetic.
        return self.global_origin_ns-self.device_origin_ns-round((self.alpha-1)*self.device_origin_ns)

    def map(self, device_ns: int) -> int:
        return self.global_origin_ns+round(self.alpha*(device_ns-self.device_origin_ns))

    def quality(self, max_error_s: float = 0.005) -> str:
        if self.max_error_s is None:
            return "unverified"
        return "good" if self.max_error_s <= max_error_s else "poor"

def fit_anchors(pairs: Iterable[tuple[int, int]]) -> ClockMap:
    """Pairs contain matched device/global ns for the same physical events."""
    pairs = sorted(pairs)
    if not pairs:
        raise ValueError("at least one synchronization anchor required")
    if (len({a for a, _ in pairs}) != len(pairs)
            or any(a[1] >= b[1] for a, b in zip(pairs, pairs[1:]))):
        raise ValueError("anchor times must be unique and increasing in both clocks")
    d0, g0 = pairs[0]
    if len(pairs) == 1:
        return ClockMap(1., d0, g0, None, None, "single_anchor", 1)
    x = [d-d0 for d, _ in pairs]
    y = [g-g0 for _, g in pairs]
    x_mean, y_mean = fmean(x), fmean(y)
    alpha = sum((a-x_mean)*(b-y_mean) for a, b in zip(x, y))/sum((a-x_mean)**2 for a in x)
    if not isfinite(alpha) or alpha <= 0:
        raise ValueError("invalid clock slope")
    origin = g0+round(y_mean-alpha*x_mean)
    errors = [g-origin-round(alpha*(d-d0)) for d, g in pairs]
    # Two points determine the line exactly and cannot verify its error.
    rms = hypot(*errors)/len(errors)**0.5/NS if len(errors) >= 3 else None
    maximum = max(map(abs, errors))/NS if rms is not None else None
    return ClockMap(alpha, d0, origin, rms, maximum, "affine_anchors", len(pairs),
                    device_valid_from_ns=d0, device_valid_to_ns=pairs[-1][0])

def _interpolate(series: Series, grid: Iterable[int], max_gap_ns: int) -> list[float | None]:
    if max_gap_ns <= 0:
        raise ValueError("maximum interpolation gap must be positive")
    times = [t for t, _ in series]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("resampling requires unique, increasing timestamps")
    values = []
    for tick in grid:
        right = bisect_left(times, tick)
        if right < len(times) and times[right] == tick:
            values.append(series[right][1])
        elif 0 < right < len(times) and times[right]-times[right-1] <= max_gap_ns:
            t0, y0 = series[right-1]
            t1, y1 = series[right]
            values.append(y0+(y1-y0)*(tick-t0)/(t1-t0)
                          if y0 is not None and y1 is not None else None)
        else:
            values.append(None)
    return values

def _lowpass(series: Series, input_period: float, target_hz: float, max_gap_ns: int) -> Series:
    try:
        from scipy.signal import firwin
    except ImportError as exc:
        raise ValueError("downsampling requires a prefilter or the dsp extra") from exc
    # The centered FIR uses only a fully observed, locally regular native window.
    # Sample-grid edges and windows intersecting gaps remain missing.
    ratio = NS/input_period/target_hz
    half = max(15, ceil(6*ratio))
    if 2*half+1 > len(series):
        return [(t, None) for t, _ in series]
    taps = firwin(2*half+1, 0.40*target_hz, fs=NS/input_period)
    result = [(t, None) for t, _ in series]
    regular_gap = min(max_gap_ns, 1.15*input_period)
    for i in range(half, len(series)-half):
        window = series[i-half:i+half+1]
        if (any(y is None for _, y in window)
                or any(not 0.85*input_period <= b[0]-a[0] <= regular_gap
                       for a, b in zip(window, window[1:]))):
            continue
        result[i] = (series[i][0], float(sum(w*y for w, (_, y) in zip(taps, window))))
    return result

def resample(series: Series, start_ns: int, end_ns: int, hz: float,
             max_gap_ns: int, *, allow_aliasing: bool = False) -> Series:
    if not isfinite(hz) or not 0 < hz <= NS or end_ns < start_ns:
        raise ValueError("invalid output grid")
    if len(series) >= 2 and not allow_aliasing:
        median_period = median(b[0]-a[0] for a, b in zip(series, series[1:]))
        if median_period > 0 and NS/hz > 1.01*median_period:
            series = _lowpass(series, median_period, hz, max_gap_ns)
    steps = int((end_ns-start_ns)*hz/NS)+1
    grid = list(dict.fromkeys(start_ns+round(i*NS/hz) for i in range(steps)))
    return list(zip(grid, _interpolate(series, grid, max_gap_ns)))

def _correlation(left: list[float], right: list[float]) -> float:
    mu_a, mu_b = fmean(left), fmean(right)
    a, b = [x-mu_a for x in left], [x-mu_b for x in right]
    product = hypot(*a)*hypot(*b)
    return sum(x*y for x, y in zip(a, b))/product if product > 1e-18 else -1.

def correlate(reference: Series, device: Series, *, center_offset_ns: int,
              max_lag_ns: int, step_ns: int, max_gap_ns: int,
              min_overlap: int = 20, min_correlation: float = 0.65,
              min_margin: float = 0.04) -> ClockMap:
    """Offset-only alignment on comparable features. No physical error guarantee."""
    if not reference or not device or step_ns <= 0 or max_lag_ns < step_ns or min_overlap < 3:
        raise ValueError("insufficient correlation inputs")
    grid = range(reference[0][0], reference[-1][0]+1, step_ns)
    left = _interpolate(reference, grid, max_gap_ns)
    offsets = range(-max_lag_ns//step_ns, max_lag_ns//step_ns+1)
    scores = []
    for shift in offsets:
        offset = center_offset_ns + shift*step_ns
        if abs(offset-center_offset_ns) > max_lag_ns:
            continue
        right = _interpolate(device, (t-offset for t in grid), max_gap_ns)
        paired = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
        if len(paired) < max(min_overlap, ceil(0.6*sum(x is not None for x in left))):
            continue
        a, b = zip(*paired)
        scores.append((_correlation(a, b), offset))
    if not scores:
        raise ValueError("no usable overlap for cross-correlation")
    score, offset = max(scores)
    alternate = max((s for s, o in scores if abs(offset-o) > 3*step_ns), default=-1.)
    if (score < min_correlation or score-alternate < min_margin
            or abs(offset-center_offset_ns)+step_ns > max_lag_ns):
        raise ValueError("weak, ambiguous, or search-edge correlation peak")
    return ClockMap(1., 0, offset, None, None, "cross_correlation_offset", correlation=score)
