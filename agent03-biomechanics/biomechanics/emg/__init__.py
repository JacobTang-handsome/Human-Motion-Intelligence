"""Offline, single-session EMG processing. MotionMuscle amplitudes must be in volts."""
from dataclasses import dataclass

import numpy as np

from ..common import BiomechanicsError, finite_array, time_seconds


@dataclass(frozen=True)
class EMGChannel:
    channel: str
    muscle: str
    reference_envelope_v: float
    delay_s: float


def activation_proxy(timestamps_ns, raw_v, channel: EMGChannel, *,
                     band_hz=(20.0, 400.0), envelope_hz=6.0):
    """Reflect-padded, zero-phase FFT-based filter, rectification and MVC normalization."""
    time = time_seconds(timestamps_ns)
    signal = finite_array(raw_v, time.shape)
    low, high = finite_array(band_hz, (2,))
    reference, delay, envelope_hz = finite_array([channel.reference_envelope_v, channel.delay_s, envelope_hz])
    if len(time) < 32 or not channel.channel or not channel.muscle or reference <= 0 or delay < 0:
        raise BiomechanicsError("EMG channel requires uniform data and a positive normalization reference")
    dt = float(np.median(np.diff(time)))
    if not np.allclose(np.diff(time), dt, rtol=1e-3, atol=1e-9) or not 0 < envelope_hz < low < high < 0.5 / dt:
        raise BiomechanicsError("Invalid uniform EMG rate or filter frequencies")
    pad = min(len(signal) - 1, int(np.ceil(1 / (dt * envelope_hz))))
    freq = np.fft.rfftfreq(len(signal) + 2 * pad, dt)

    def filtered(values, response):
        padded = np.pad(values, pad, mode="reflect")
        return np.fft.irfft(np.fft.rfft(padded) * response, n=len(padded))[pad:-pad]

    highpass = 1 - 1 / (1 + (freq / low) ** 8)
    bandpassed = filtered(signal, highpass / (1 + (freq / high) ** 8))
    envelope = np.maximum(filtered(np.abs(bandpassed), 1 / (1 + (freq / envelope_hz) ** 8)), 0)
    normalized = envelope / reference
    delayed = np.interp(time - delay, time, np.clip(normalized, 0, 1), left=np.nan)
    return {"muscle": channel.muscle, "envelope_v": envelope, "activation_proxy": delayed,
            "normalization_above_reference": normalized > 1, "edge_guard_s": pad * dt,
            "provenance": "estimated", "method": "rectified_fft_envelope_mvc_delayed"}


def motionmuscle_samples(samples, channel: EMGChannel, **settings):
    """Adapt synchronized Agent 01 Sample records with a source channel in volts."""
    samples = tuple(samples)
    if not samples or any(
        sample.modality != "emg" or sample.timestamp_ns is None or sample.quality_flags
        or sample.values.get(channel.channel) is None for sample in samples
    ):
        raise BiomechanicsError("EMG requires synchronized, unflagged samples with named amplitudes")
    if len({(sample.athlete_id, sample.session_id, sample.stream_id) for sample in samples}) != 1:
        raise BiomechanicsError("EMG samples must belong to the same athlete/session/stream")
    return activation_proxy([sample.timestamp_ns for sample in samples],
                            [sample.values[channel.channel] for sample in samples], channel, **settings)
