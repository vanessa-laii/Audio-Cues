"""Download and decode clips, and measure how alike two clips sound."""
import subprocess
import time

import numpy as np
import requests
from scipy.signal import correlate, stft

SR = 16000
MAX_BYTES = 10_000_000
# Containers only. Playlist formats could make ffmpeg open other files or links.
FORMATS = "mp3,wav,ogg,flac,aac,mov,matroska"
# 401 and 403 are left out: they often mean "not from your server", not "gone".
DEAD = {400, 404, 410, 451}


class Blocked(RuntimeError):
    """Our own network refused the host. This says nothing about the link."""


class Unresolved(RuntimeError):
    """Temporary failure. The link may still work."""


class Dead(RuntimeError):
    """The link does not give usable audio."""


def download(url, session, tries=4, wait=2.0):
    error = None
    for attempt in range(tries):
        if attempt:
            time.sleep(wait * 2 ** (attempt - 1))
        try:
            with session.get(url, timeout=20, stream=True) as r:
                if r.status_code in DEAD:
                    raise Dead(f"HTTP {r.status_code}")
                if r.status_code != 200:
                    error = f"HTTP {r.status_code}"
                    continue
                body = bytearray()
                for chunk in r.iter_content(65536):
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise Dead("file too large")
                return bytes(body)
        except requests.exceptions.ProxyError as e:
            if any(f"Tunnel connection failed: {c}" in str(e) for c in (403, 407)):
                raise Blocked(f"Network settings refused {url}") from e
            error = "ProxyError"  # proxy busy, or it could not reach the site
        except requests.RequestException as e:
            error = type(e).__name__
    raise Unresolved(error)


def decode(path):
    """Decode to 16 kHz mono float32."""
    try:
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file",
             "-format_whitelist", FORMATS, "-i", str(path), "-map", "0:a:0",
             "-t", "6",  # enough to see that a clip is too long, without unpacking hours
             "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True, timeout=60)
    except subprocess.TimeoutExpired as e:
        raise Unresolved("decoding timed out") from e
    if p.returncode or not p.stdout:
        raise Dead("cannot decode")
    return np.frombuffer(p.stdout, dtype=np.float32)


def check(x, max_seconds):
    if not np.isfinite(x).all():
        raise Dead("invalid samples")
    if len(x) / SR >= max_seconds:
        raise Dead(f"decoded length {len(x) / SR:.2f} s is not under {max_seconds:g} s")
    if np.abs(x).max() < 1e-3:
        raise Dead("silent")


def trim(x, db=40):
    """Cut leading and trailing quiet, so padding does not affect matching."""
    loud = np.flatnonzero(np.abs(x) > np.abs(x).max() * 10 ** (-db / 20))
    return x[loud[0]:loud[-1] + 1]


def log_mel(x, bands=40, n=512, hop=160):
    x = trim(x)
    x = np.pad(x, (0, max(0, n - len(x))))
    _, _, z = stft(x, SR, nperseg=n, noverlap=n - hop, padded=False, boundary=None)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(60), mel(SR / 2), bands + 2) / 2595) - 1)
    freqs = np.linspace(0, SR / 2, n // 2 + 1)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    power = fb @ (np.abs(z) ** 2)
    m = 10 * np.log10(power + 1e-12)
    return np.maximum(m, m.max() - 60) - (m.max() - 60)  # 0..60 dB, volume-independent


def similarity(a, b, max_shift=50):
    """Best correlation of two log-mel images over +/- 0.5 s. 1 = same sound.

    Frames where only one clip has sound are compared with silence, so a short
    clip does not score highly just for matching part of a longer one.
    """
    best = -1.0
    for shift in range(-max_shift, max_shift + 1):
        start_a, start_b = max(0, shift), max(0, -shift)
        length = max(start_a + a.shape[1], start_b + b.shape[1])
        pa, pb = np.zeros((a.shape[0], length)), np.zeros((b.shape[0], length))
        pa[:, start_a:start_a + a.shape[1]] = a
        pb[:, start_b:start_b + b.shape[1]] = b
        pa, pb = pa - pa.mean(), pb - pb.mean()
        d = np.linalg.norm(pa) * np.linalg.norm(pb)
        if d > 0:
            best = max(best, float((pa * pb).sum() / d))
    return best


def waveform_match(a, b):
    """Best alignment of two trimmed waveforms, 0 to 1. True copies score near 1.

    Stricter than similarity(). Misses copies whose speed or pitch was changed,
    and two plain tones of the same pitch match even if made separately.
    """
    a, b = trim(a), trim(b)
    return float(np.abs(correlate(a, b, method="fft")).max() / (np.linalg.norm(a) * np.linalg.norm(b)))
