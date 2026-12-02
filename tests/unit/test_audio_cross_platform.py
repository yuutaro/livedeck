"""Unit tests for cross-platform audio capture (PCM normalization, Windows WASAPI mock, level monitor)."""

from __future__ import annotations

from array import array
import math
import sys

import pytest

from cheetsheet import audio
from cheetsheet.audio import (
    AudioLevelMonitor,
    PulseCapture,
    WasapiCapture,
    create_audio_capture,
    list_playback_streams,
    normalize_pcm_to_16k_mono,
    pcm_rms_level,
)
from cheetsheet.audio_wasapi import (
    DEFAULT_MONITOR_ID,
    DEFAULT_SOURCE_ID,
    WASAPI_INPUT_PREFIX,
    WASAPI_LOOPBACK_PREFIX,
    list_wasapi_sources,
    resolve_wasapi_device,
)


def _s16le(values: list[int]) -> bytes:
    arr = array('h', values)
    if sys.byteorder != 'little':
        arr.byteswap()
    return arr.tobytes()


def _from_s16le(raw: bytes) -> list[int]:
    arr = array('h')
    arr.frombytes(raw)
    if sys.byteorder != 'little':
        arr.byteswap()
    return list(arr)


class _FakeStream:
    def __init__(self, *, input_device_index: int, channels: int, rate: int, stream_callback=None, **_kw):
        self.device_index = input_device_index
        self.channels = channels
        self.rate = rate
        self.callback = stream_callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start_stream(self):
        self.started = True

    def stop_stream(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def push(self, pcm: bytes):
        assert self.callback is not None
        self.callback(pcm, len(pcm) // (2 * self.channels), {}, 0)


class _FakePyAudio:
    def __init__(self, devices: list[dict]):
        self._devices = devices
        self.opened: list[_FakeStream] = []
        self.terminated = False

    def get_host_api_info_by_type(self, api_type):
        assert api_type == _FakePyAudioMod.paWASAPI
        return {'index': 2, 'defaultInputDevice': 1, 'defaultOutputDevice': 0}

    def get_device_count(self):
        return len(self._devices)

    def get_device_info_by_index(self, idx: int):
        return self._devices[idx]

    def get_loopback_device_info_generator(self):
        for dev in self._devices:
            if dev.get('isLoopbackDevice'):
                yield dev

    def get_default_wasapi_loopback(self):
        for dev in self._devices:
            if dev.get('isLoopbackDevice'):
                return dev
        raise OSError('No loopback device')

    def open(self, **kwargs):
        stream = _FakeStream(**kwargs)
        self.opened.append(stream)
        return stream

    def terminate(self):
        self.terminated = True


class _FakePyAudioMod:
    paWASAPI = 13
    paInt16 = 8
    paContinue = 0

    def __init__(self, devices: list[dict]):
        self._devices = devices
        self.instances: list[_FakePyAudio] = []

    def PyAudio(self):
        inst = _FakePyAudio(self._devices)
        self.instances.append(inst)
        return inst


def _sample_wasapi_devices() -> list[dict]:
    return [
        # Index 0: regular output (not input) -> skipped
        {'index': 0, 'name': 'Speakers (Realtek)', 'hostApi': 2, 'maxInputChannels': 0, 'defaultSampleRate': 48000.0},
        # Index 1: WASAPI mic
        {'index': 1, 'name': 'USB Microphone', 'hostApi': 2, 'maxInputChannels': 1, 'defaultSampleRate': 48000.0},
        # Index 2: WASAPI loopback monitor
        {
            'index': 2,
            'name': 'Speakers (Realtek) [Loopback]',
            'hostApi': 2,
            'maxInputChannels': 2,
            'defaultSampleRate': 48000.0,
            'isLoopbackDevice': True,
        },
        # Index 3: Non-WASAPI (MME) mic -> skipped
        {'index': 3, 'name': 'Legacy MME Mic', 'hostApi': 0, 'maxInputChannels': 1, 'defaultSampleRate': 44100.0},
    ]


def test_pcm_rms_level_bounds_and_silence():
    assert pcm_rms_level(b'') == 0.0
    assert pcm_rms_level(b'\x00' * 320) == 0.0
    assert pcm_rms_level(b'\x00') == 0.0  # odd byte safely ignored

    loud = _s16le([int(30000 * math.sin(2 * math.pi * i / 32)) for i in range(320)])
    quiet = _s16le([int(2000 * math.sin(2 * math.pi * i / 32)) for i in range(320)])
    assert 0.8 <= pcm_rms_level(loud) <= 1.0
    assert 0.1 < pcm_rms_level(quiet) < pcm_rms_level(loud)


def test_normalize_pcm_to_16k_mono_downmix_and_resample():
    # 16kHz mono passthrough
    raw_16k = _s16le([100, -200, 300, -400])
    assert normalize_pcm_to_16k_mono(raw_16k, channels=1, sample_rate=16000) == raw_16k

    # 48kHz stereo (L=1000, R=3000 -> mono=2000), 480 frames -> 160 frames at 16kHz
    stereo_48k = _s16le([1000, 3000] * 480)
    out = _from_s16le(normalize_pcm_to_16k_mono(stereo_48k, channels=2, sample_rate=48000))
    assert len(out) == 160
    assert all(abs(v - 2000) <= 1 for v in out)

    # 44.1kHz mono -> 16kHz mono
    mono_44k = _s16le([500] * 441)
    out_44k = _from_s16le(normalize_pcm_to_16k_mono(mono_44k, channels=1, sample_rate=44100))
    assert len(out_44k) == 160
    assert all(abs(v - 500) <= 1 for v in out_44k)

    with pytest.raises(ValueError):
        normalize_pcm_to_16k_mono(raw_16k, channels=0, sample_rate=16000)


def test_list_and_resolve_wasapi_sources():
    mod = _FakePyAudioMod(_sample_wasapi_devices())
    sources = list_wasapi_sources(pyaudio_mod=mod)
    assert len(sources) == 2
    assert sources[0].name == f'{WASAPI_LOOPBACK_PREFIX}2' and sources[0].monitor is True
    assert sources[1].name == f'{WASAPI_INPUT_PREFIX}1' and sources[1].monitor is False
    assert mod.instances[0].terminated is True

    pa = mod.PyAudio()
    assert resolve_wasapi_device(pa, mod, DEFAULT_MONITOR_ID, loopback=True)['index'] == 2
    assert resolve_wasapi_device(pa, mod, DEFAULT_SOURCE_ID, loopback=False)['index'] == 1
    assert resolve_wasapi_device(pa, mod, f'{WASAPI_LOOPBACK_PREFIX}2', loopback=True)['index'] == 2
    assert resolve_wasapi_device(pa, mod, f'{WASAPI_INPUT_PREFIX}1', loopback=False)['index'] == 1
    with pytest.raises(ValueError):
        resolve_wasapi_device(pa, mod, f'{WASAPI_INPUT_PREFIX}1', loopback=True)


def test_wasapi_capture_streams_pads_loopback_silence_and_flushes(qt_app, monkeypatch):
    mod = _FakePyAudioMod(_sample_wasapi_devices())
    sent: list[tuple[str, int, bytes]] = []
    flushed: list[tuple[int, int]] = []
    cap = WasapiCapture(
        lambda spk, start, pcm: sent.append((spk, start, pcm)) or True,
        lambda cutoff, req_id, *_a: flushed.append((cutoff, req_id)) or True,
        pyaudio_mod=mod,
    )
    ready_fired = []
    failed_fired = []
    cap.ready.connect(lambda: ready_fired.append(True))
    cap.failed.connect(failed_fired.append)

    clock_frames = [0]
    monkeypatch.setattr(cap, 'current_frame', lambda: clock_frames[0])

    cap.start(DEFAULT_MONITOR_ID, DEFAULT_SOURCE_ID)
    assert cap.running is True
    pa = mod.instances[-1]
    mon_stream, mic_stream = pa.opened
    assert mon_stream.started and mic_stream.started

    # Only mic pushes audio for 200ms while Windows system output is silent (loopback emits nothing).
    mic_48k_40ms = _s16le([1200] * 1920)  # 40ms @ 48kHz mono -> 640 frames @ 16kHz
    for step in range(1, 6):
        clock_frames[0] = step * 640
        mic_stream.push(mic_48k_40ms)
        cap._tick()

    assert ready_fired == [True]
    assert failed_fired == []
    assert any(spk == 'u' for spk, _, _ in sent)
    assert any(spk == 'i' for spk, _, _ in sent)  # silence-padded loopback kept barrier alive

    # Request cutoff and advance both streams past cutoff.
    cutoff = cap.request_cut(7)
    mon_48k_stereo_40ms = _s16le([800, 800] * 1920)
    clock_frames[0] = cutoff + 1600
    mon_stream.push(mon_48k_stereo_40ms)
    mic_stream.push(mic_48k_40ms)
    cap._tick()
    assert flushed == [(cutoff, 7)]

    cap.stop()
    assert cap.running is False
    assert mon_stream.closed and mic_stream.closed and pa.terminated


def test_audio_level_monitor_emits_and_decays(qt_app):
    mod = _FakePyAudioMod(_sample_wasapi_devices())
    monitor = AudioLevelMonitor(pyaudio_mod=mod)
    emitted: list[tuple[float, float]] = []
    monitor.levels.connect(lambda a, b: emitted.append((a, b)))

    monitor.start(DEFAULT_MONITOR_ID, DEFAULT_SOURCE_ID)
    pa = mod.instances[-1]
    mon_stream, mic_stream = pa.opened

    loud_stereo = _s16le([20000, 20000] * 1920)
    quiet_mono = _s16le([4000] * 1920)
    mon_stream.push(loud_stereo)
    mic_stream.push(quiet_mono)
    monitor._emit_levels()
    assert len(emitted) == 1
    assert emitted[0][0] > emitted[0][1] > 0.1

    # Without new packets, levels decay smoothly.
    monitor._emit_levels()
    assert emitted[1][0] < emitted[0][0]

    monitor.stop()
    assert monitor.running is False
    assert pa.terminated is True


def test_platform_factory_dispatch(qt_app, monkeypatch):
    monkeypatch.setattr(audio, 'is_windows', lambda: True)
    assert list_playback_streams() == []
    assert isinstance(create_audio_capture(lambda *_: True, lambda *_: True), WasapiCapture)

    monkeypatch.setattr(audio, 'is_windows', lambda: False)
    assert isinstance(create_audio_capture(lambda *_: True, lambda *_: True), PulseCapture)
