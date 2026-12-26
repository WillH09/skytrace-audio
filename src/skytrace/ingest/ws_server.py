"""Lightweight FastAPI WebSocket ingest server for live telephony audio.

The endpoint ``/ws/audio`` accepts either:

* binary frames containing raw little-endian signed 16-bit mono PCM, or
* JSON text frames in Twilio Media Streams style carrying base64 encoded
  G.711 μ-law audio in ``media.payload`` (also accepts plain base64 text).

Incoming audio is resampled into a 16 kHz rolling buffer.  Every completed
8-second window (2-second hop) is processed asynchronously with the shared
telephony DSP pipeline, matched against ADS-B traffic, and the ranked JSON
updates are streamed back over the same WebSocket connection.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from scipy import signal as scipy_signal

from skytrace.adsb import (
    AdsbProvider,
    create_provider,
    default_provider_name,
    normalize_provider_name,
)
from skytrace.adsb.priors import lookup_region, resolve_search_bbox
from skytrace.analysis import (
    DEFAULT_RECEIVER_LATITUDE_DEG,
    DEFAULT_RECEIVER_LONGITUDE_DEG,
    bbox_for_receiver,
    build_candidate_rows,
)
from skytrace.dsp import process_chunk
from skytrace.ingest.ring_buffer import (
    DEFAULT_HOP_S,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WINDOW_S,
    RingBuffer,
)
from skytrace.matcher import rank_candidates
from skytrace.matcher.location_estimator import (
    GridLocationEstimator,
    LocationEstimate,
)
from skytrace.models import AudioChunk, AudioMode

DEFAULT_AREA_CODE = "415"
DEFAULT_INPUT_SAMPLE_RATE = 8_000
DEFAULT_TWILIO_SAMPLE_RATE = 8_000
DEFAULT_RADIUS_KM = 100.0
DEFAULT_MIN_CURVE_CONFIDENCE = 0.5
DEFAULT_MAX_CANDIDATES = 10
LISTENING_MESSAGE = "Listening / Waiting for aircraft..."

_VOICE_TARGET_ENV_VARS = (
    "SKYTRACE_VOICE_TARGET",
    "SKYTRACE_TWILIO_TARGET",
    "SKYTRACE_DIAL_TARGET",
    "TWILIO_VOICE_TARGET",
    "TWILIO_DIAL_TARGET",
    "TWILIO_TARGET_NUMBER",
    "TWILIO_TARGET",
    "TWILIO_PHONE_NUMBER",
    "TWILIO_CALLER_ID",
    "SKYTRACE_TARGET_NUMBER",
    "SKYTRACE_PHONE_NUMBER",
    "SKYTRACE_CALLER_ID",
    "CALLER_ID_OR_TARGET",
    "CALLER_ID_OR_TARGET_FROM_ENV",
    "TARGET_PHONE_NUMBER",
    "TARGET_NUMBER",
    "DIAL_NUMBER",
    "DIAL_TARGET",
    "CALLEE_NUMBER",
    "SKYTRACE_CALLEE",
    "TWILIO_CALLEE",
    "CALLEE",
    "CALLER_NUMBER",
    "PHONE_NUMBER",
    "CALLER_ID",
    "VOICE_TARGET",
    "VOICE_NUMBER",
    "CALLER",
    "TARGET",
)


def _voice_dial_target() -> str:
    """Return the configured Dial target (caller ID/number) from the env."""
    for name in _VOICE_TARGET_ENV_VARS:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    return ""


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Polyphase-resample mono float32 samples to 16 kHz."""
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    rate = int(sample_rate)
    if not arr.size or rate <= 0 or rate == DEFAULT_SAMPLE_RATE:
        return arr
    divisor = math.gcd(rate, DEFAULT_SAMPLE_RATE)
    up = DEFAULT_SAMPLE_RATE // divisor
    down = rate // divisor
    resampled = scipy_signal.resample_poly(arr.astype(np.float64), up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def decode_twilio_media_payload(
    payload: Mapping[str, Any] | str | bytes,
    *,
    sample_rate: int = DEFAULT_TWILIO_SAMPLE_RATE,
) -> np.ndarray:
    """Decode Twilio JSON ``media`` audio to 16 kHz mono float32.

    Twilio Media Streams send base64-encoded 8 kHz G.711 μ-law audio in
    ``media.payload``.  This helper also accepts a bare base64/raw payload and
    resamples the decoded samples to Skytrace's 16 kHz internal rate.
    """
    encoding_name = "mulaw"
    effective_rate = int(sample_rate)
    if isinstance(payload, Mapping):
        b64, encoding, rate = _extract_media_payload(payload)
        if encoding:
            encoding_name = encoding.strip().lower()
        if rate:
            effective_rate = rate
        if not b64:
            return np.empty(0, dtype=np.float32)
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return np.empty(0, dtype=np.float32)
    elif isinstance(payload, str):
        try:
            raw = base64.b64decode(payload.strip())
        except Exception:
            return np.empty(0, dtype=np.float32)
    else:
        raw = bytes(payload)
    if not raw:
        return np.empty(0, dtype=np.float32)
    if (
        "pcm" in encoding_name
        and "mulaw" not in encoding_name
        and "ulaw" not in encoding_name
    ):
        samples = decode_pcm16(raw)
    else:
        samples = decode_mulaw(raw)
    return _resample_to_16k(samples, effective_rate)

_PHONE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SkyTrace Phone Mic</title>
<style>
  :root { color-scheme: light dark; }
  body {
    margin: 0;
    padding: 16px;
    font-family: system-ui, -apple-system, sans-serif;
    max-width: 720px;
    margin-inline: auto;
  }
  h1 { font-size: 1.25rem; margin: 0 0 12px; }
  label { display: block; font-size: 0.95rem; margin-bottom: 6px; }
  input, button {
    box-sizing: border-box;
    width: 100%;
    font: inherit;
    border-radius: 12px;
  }
  input {
    padding: 12px;
    font-size: 1.1rem;
    margin-bottom: 12px;
    border: 1px solid #9ca3af;
    background: transparent;
    color: inherit;
  }
  button {
    padding: 18px;
    font-size: 1.3rem;
    font-weight: 700;
    border: none;
    background: #2563eb;
    color: #fff;
    margin-bottom: 12px;
  }
  button:active { background: #1d4ed8; }
  #status { font-size: 0.9rem; min-height: 1.2em; margin-bottom: 10px; }
  #result {
    margin: 0;
    padding: 12px;
    border-radius: 8px;
    background: #111827;
    color: #e5e7eb;
    font-size: 12px;
    line-height: 1.4;
    white-space: pre-wrap;
    word-break: break-word;
    min-height: 200px;
    overflow-x: auto;
  }
  .hint { font-size: 0.8rem; opacity: 0.75; margin: 8px 0 0; }
</style>
</head>
<body>
<h1>SkyTrace Phone Mic</h1>
<label for="areaCode">Caller area code</label>
<input id="areaCode" type="tel" inputmode="numeric" placeholder="e.g. 415" autocomplete="postal-code">
<button id="startBtn" type="button">Start Mic Stream</button>
<div id="status">Idle</div>
<pre id="result">Waiting for audio…</pre>
<p class="hint">Microphone access requires HTTPS (or localhost). Audio is resampled to 16 kHz mono 16-bit PCM and sent to /ws/audio.</p>
<script>
(function () {
  const TARGET_RATE = 16000;
  const ctxCtor = window.AudioContext || window.webkitAudioContext;
  const startBtn = document.getElementById('startBtn');
  const statusEl = document.getElementById('status');
  const resultEl = document.getElementById('result');
  const areaCodeEl = document.getElementById('areaCode');

  let running = false;
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let socket = null;

  // Streaming linear resampler state.
  let leftover = new Float32Array(0);
  let resamplePos = 0;

  function resampleTo16k(input, inputRate) {
    if (!input.length) return input;
    if (Math.abs(inputRate - TARGET_RATE) < 1) {
      leftover = new Float32Array(0);
      resamplePos = 0;
      return input;
    }
    const ratio = inputRate / TARGET_RATE;
    const data = new Float32Array(leftover.length + input.length);
    data.set(leftover, 0);
    data.set(input, leftover.length);
    const out = [];
    let p = resamplePos;
    while (p + 1 < data.length) {
      const i = Math.floor(p);
      const frac = p - i;
      out.push(data[i] * (1 - frac) + data[i + 1] * frac);
      p += ratio;
    }
    const drop = Math.min(Math.floor(p), data.length);
    leftover = data.slice(drop);
    resamplePos = p - drop;
    return Float32Array.from(out);
  }

  function floatToPcm16(samples) {
    const buffer = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < samples.length; i++) {
      let s = samples[i];
      if (s > 1) s = 1;
      else if (s < -1) s = -1;
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return buffer;
  }

  function stopStream() {
    running = false;
    if (processorNode) {
      processorNode.onaudioprocess = null;
      try { processorNode.disconnect(); } catch (e) {}
      processorNode = null;
    }
    if (sourceNode) {
      try { sourceNode.disconnect(); } catch (e) {}
      sourceNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach(function (track) { track.stop(); });
      mediaStream = null;
    }
    if (socket) {
      socket.onclose = null;
      try { socket.close(); } catch (e) {}
      socket = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch (e) {}
      audioCtx = null;
    }
    leftover = new Float32Array(0);
    resamplePos = 0;
    startBtn.textContent = 'Start Mic Stream';
  }

  async function startStream() {
    if (running) {
      stopStream();
      statusEl.textContent = 'Stopped.';
      return;
    }
    if (!ctxCtor) {
      statusEl.textContent = 'Web Audio API is not supported in this browser.';
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      statusEl.textContent = 'Microphone access requires HTTPS or localhost.';
      return;
    }

    statusEl.textContent = 'Requesting microphone…';
    try {
      let ctx;
      try {
        ctx = new ctxCtor({ sampleRate: TARGET_RATE });
      } catch (e) {
        ctx = new ctxCtor();
      }
      audioCtx = ctx;
      if (ctx.state === 'suspended') {
        try { await ctx.resume(); } catch (e) {}
      }

      const media = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false
        }
      });
      mediaStream = media;

      const wsUrl = new URL('/ws/audio', window.location.href);
      wsUrl.protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      wsUrl.searchParams.set('sample_rate', String(TARGET_RATE));
      const areaCode = areaCodeEl.value.trim();
      if (areaCode) wsUrl.searchParams.set('area_code', areaCode);

      const ws = new WebSocket(wsUrl.toString());
      ws.binaryType = 'arraybuffer';
      socket = ws;
      ws.onopen = function () {
        statusEl.textContent = 'Streaming — waiting for the first analysis window…';
      };
      ws.onmessage = function (event) {
        try {
          const data = JSON.parse(event.data);
          resultEl.textContent = JSON.stringify(data, null, 2);
          if (data.status === 'ok') {
            const top = data.top_candidate;
            const label = top && (top.callsign || top.icao || top.hex || top.id);
            statusEl.textContent = 'Updated ' + new Date().toLocaleTimeString() +
              (label ? ' — top: ' + label : '');
          } else {
            statusEl.textContent = 'Update: ' + (data.status || 'received') +
              (data.message ? ' — ' + data.message : '');
          }
        } catch (e) {
          resultEl.textContent = typeof event.data === 'string' ? event.data : String(event.data);
        }
      };
      ws.onerror = function () {
        statusEl.textContent = 'WebSocket connection error.';
      };
      ws.onclose = function () {
        if (running) {
          stopStream();
          statusEl.textContent = 'Connection closed.';
        }
      };

      sourceNode = ctx.createMediaStreamSource(media);
      processorNode = ctx.createScriptProcessor(2048, 1, 1);
      processorNode.onaudioprocess = function (event) {
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        const inputBuffer = event.inputBuffer;
        const frames = inputBuffer.length;
        const mono = new Float32Array(frames);
        const channels = inputBuffer.numberOfChannels;
        for (let ch = 0; ch < channels; ch++) {
          const channelData = inputBuffer.getChannelData(ch);
          for (let i = 0; i < frames; i++) mono[i] += channelData[i] / channels;
        }
        const resampled = resampleTo16k(mono, ctx.sampleRate);
        if (resampled.length) {
          socket.send(floatToPcm16(resampled));
        }
      };
      sourceNode.connect(processorNode);
      processorNode.connect(ctx.destination);

      running = true;
      startBtn.textContent = 'Stop Mic Stream';
      statusEl.textContent = 'Connecting…';
    } catch (err) {
      statusEl.textContent = 'Error: ' + (err && err.message ? err.message : String(err));
      stopStream();
    }
  }

  startBtn.addEventListener('click', startStream);
})();
</script>
</body>
</html>
"""

_MAP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SkyTrace Live Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
      integrity="sha256-p4NxAoJBhIINfQ3ynhZla5cUPWPL50q7dYg1WEcG6b4=" crossorigin="">
<style>
  html, body { height: 100%; width: 100%; margin: 0; overflow: hidden; }
  body {
    font-family: system-ui, -apple-system, sans-serif;
    background: #f8fafc;
    color: #0f172a;
  }
  #app {
    display: flex;
    height: 100%;
    width: 100%;
    min-width: 0;
    overflow: hidden;
  }
  #app > * { min-width: 0; }
  #map {
    flex: 1 1 0;
    min-width: 0;
    width: auto;
    height: 100%;
    background: #eef2f7;
    z-index: 0;
    position: relative;
    overflow: hidden;
  }
  .leaflet-container { width: 100%; height: 100%; }
  #sidebar {
    flex: 0 0 320px;
    width: 320px;
    max-width: 320px;
    min-width: 0;
    box-sizing: border-box;
    padding: 18px;
    overflow-y: auto;
    overflow-x: hidden;
    background: #ffffff;
    border-left: 1px solid #e2e8f0;
    box-shadow: -4px 0 18px rgba(15, 23, 42, 0.06);
    z-index: 1;
  }
  #sidebar h1 { font-size: 1.2rem; margin: 0 0 4px; font-weight: 750; }
  #sidebar h1 span { color: #64748b; font-weight: 500; }
  #sidebar h2 { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; margin: 18px 0 8px; }
  #status { font-size: 0.82rem; color: #475569; margin-bottom: 14px; }
  .metric {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 0.88rem;
  }
  .metric span { color: #64748b; }
  .metric strong { font-variant-numeric: tabular-nums; color: #0f172a; }
  .flight {
    padding: 10px 12px;
    margin-bottom: 8px;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background: #fff;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
  }
  .flight:hover { background: #f8fafc; border-color: #bfdbfe; }
  .flight-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .flight-title { font-weight: 700; font-size: 0.95rem; overflow-wrap: anywhere; }
  .confidence { color: #1d4ed8; font-weight: 700; font-variant-numeric: tabular-nums; font-size: 0.9rem; }
  .flight-meta { color: #64748b; font-size: 0.78rem; margin-top: 4px; }
  .bar { height: 4px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-top: 7px; }
  .bar > div { height: 100%; background: #3b82f6; border-radius: 999px; }
  .empty { color: #94a3b8; font-size: 0.85rem; padding: 8px 0; }
  @keyframes uncertaintyPulse {
    0%, 100% { stroke-opacity: 0.9; fill-opacity: 0.12; stroke-width: 2px; }
    50% { stroke-opacity: 0.35; fill-opacity: 0.04; stroke-width: 4px; }
  }
  .uncertainty-pulse {
    animation: uncertaintyPulse 2.4s ease-in-out infinite;
  }
  @media (max-width: 720px) {
    #app { flex-direction: column; }
    #map { height: 56vh; min-height: 280px; flex: 0 0 56vh; width: 100%; }
    #sidebar { width: 100%; max-width: none; flex: 1 1 auto; min-height: 0; border-left: none; border-top: 1px solid #e2e8f0; padding: 14px; }
  }
</style>
</head>
<body>
<div id="app">
  <div id="map"></div>
  <aside id="sidebar">
    <h1>SkyTrace <span>Live Map</span></h1>
    <div id="status">Listening / Waiting for aircraft...</div>
    <div class="metric"><span>Estimated radius</span><strong id="radius">— km</strong></div>
    <div class="metric"><span>Center</span><strong id="center">—</strong></div>
    <div class="metric"><span>Curve confidence</span><strong id="curveConfidence">—</strong></div>
    <h2>Top ranked flights</h2>
    <div id="flights"><div class="empty">Listening / Waiting for aircraft...</div></div>
  </aside>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
        integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<script>
(function () {
  // OpenStreetMap standard tiles (light, no API key).
  const map = L.map('map', { zoomControl: true }).setView([37.7749, -122.4194], 9);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap contributors',
    subdomains: 'abc',
    maxZoom: 19
  }).addTo(map);

  function invalidateMapSize() {
    requestAnimationFrame(function () { map.invalidateSize({ pan: false }); });
  }

  map.whenReady(invalidateMapSize);
  window.addEventListener('load', function () {
    invalidateMapSize();
    setTimeout(invalidateMapSize, 120);
  });
  window.addEventListener('resize', invalidateMapSize);
  if (window.ResizeObserver) {
    new ResizeObserver(invalidateMapSize).observe(document.getElementById('app'));
  }

  const uncertaintyCircle = L.circle([37.7749, -122.4194], {
    radius: 100000,
    color: '#2563eb',
    weight: 2,
    fillColor: '#3b82f6',
    fillOpacity: 0.12,
    className: 'uncertainty-pulse'
  }).addTo(map);

  const aircraftLayer = L.layerGroup().addTo(map);
  const statusEl = document.getElementById('status');
  const radiusEl = document.getElementById('radius');
  const centerEl = document.getElementById('center');
  const curveConfidenceEl = document.getElementById('curveConfidence');
  const flightsEl = document.getElementById('flights');

  let circleAnimation = null;
  let socket = null;
  let didInitialFit = false;

  function easeInOut(t) {
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }

  function stepCircleAnimation(now) {
    if (!circleAnimation) return;
    const elapsed = Math.max(now - circleAnimation.start, 0);
    const t = Math.min(elapsed / circleAnimation.duration, 1);
    const e = easeInOut(t);
    const from = circleAnimation.from;
    const to = circleAnimation.to;
    const lat = from.lat + (to.lat - from.lat) * e;
    const lng = from.lng + (to.lng - from.lng) * e;
    const radius = from.radius + (to.radius - from.radius) * e;
    uncertaintyCircle.setLatLng([lat, lng]);
    uncertaintyCircle.setRadius(Math.max(radius, 50));
    if (t < 1) {
      requestAnimationFrame(stepCircleAnimation);
    } else {
      circleAnimation = null;
    }
  }

  function pulseCircle() {
    const el = uncertaintyCircle.getElement();
    if (!el) return;
    el.classList.remove('uncertainty-pulse');
    void el.getBoundingClientRect();
    el.classList.add('uncertainty-pulse');
  }

  function animateCircleTo(lat, lng, radiusKm) {
    const center = uncertaintyCircle.getLatLng();
    pulseCircle();
    circleAnimation = {
      from: { lat: center.lat, lng: center.lng, radius: uncertaintyCircle.getRadius() },
      to: { lat: lat, lng: lng, radius: Math.max(radiusKm * 1000, 50) },
      start: performance.now(),
      duration: 850
    };
    requestAnimationFrame(stepCircleAnimation);
  }

  function renderCandidates(candidates) {
    aircraftLayer.clearLayers();
    flightsEl.innerHTML = '';
    if (!Array.isArray(candidates) || candidates.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = 'Listening / Waiting for aircraft...';
      flightsEl.appendChild(empty);
      return;
    }

    candidates.forEach(function (candidate, index) {
      const rank = candidate.rank || index + 1;
      const callsign = candidate.callsign || candidate.icao24 || 'Unknown';
      const probability = Number(candidate.probability || candidate.confidence || 0);
      const pct = Math.max(0, Math.min(1, probability)) * 100;
      const distance = Number(candidate.distance_km);
      const lat = Number(candidate.latitude_deg);
      const lon = Number(candidate.longitude_deg);

      const card = document.createElement('div');
      card.className = 'flight';

      const top = document.createElement('div');
      top.className = 'flight-top';
      const title = document.createElement('div');
      title.className = 'flight-title';
      title.textContent = rank + '. ' + callsign;
      const confidence = document.createElement('div');
      confidence.className = 'confidence';
      confidence.textContent = pct.toFixed(1) + '%';
      top.appendChild(title);
      top.appendChild(confidence);
      card.appendChild(top);

      const meta = document.createElement('div');
      meta.className = 'flight-meta';
      let metaText = 'ICAO ' + (candidate.icao24 || '—');
      if (Number.isFinite(distance)) metaText += ' · ' + distance.toFixed(1) + ' km';
      meta.textContent = metaText;
      card.appendChild(meta);

      const bar = document.createElement('div');
      bar.className = 'bar';
      const fill = document.createElement('div');
      fill.style.width = pct.toFixed(1) + '%';
      bar.appendChild(fill);
      card.appendChild(bar);

      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        card.addEventListener('click', function () {
          map.panTo([lat, lon], { animate: true });
        });

        const marker = L.circleMarker([lat, lon], {
          radius: index === 0 ? 8 : 5,
          color: index === 0 ? '#1d4ed8' : '#64748b',
          weight: 2,
          fillColor: index === 0 ? '#3b82f6' : '#94a3b8',
          fillOpacity: 0.9
        });
        const popup = document.createElement('div');
        popup.textContent = callsign + ' — ' + pct.toFixed(1) + '%';
        marker.bindPopup(popup);
        marker.bindTooltip(callsign + ' ' + pct.toFixed(0) + '%', { direction: 'top' });
        marker.addTo(aircraftLayer);
      }
      flightsEl.appendChild(card);
    });
  }

  function handleState(data) {
    const location = data.location || data.estimate || data.receiver;
    if (location && Number.isFinite(Number(location.latitude_deg)) &&
        Number.isFinite(Number(location.longitude_deg)) &&
        Number.isFinite(Number(location.radius_km))) {
      const lat = Number(location.latitude_deg);
      const lon = Number(location.longitude_deg);
      const radiusKm = Number(location.radius_km);
      radiusEl.textContent = radiusKm.toFixed(1) + ' km';
      centerEl.textContent = lat.toFixed(4) + ', ' + lon.toFixed(4);
      animateCircleTo(lat, lon, radiusKm);
      if (!didInitialFit) {
        didInitialFit = true;
        map.fitBounds(L.latLng(lat, lon).toBounds(Math.max(radiusKm * 2000, 1000)), {
          padding: [24, 24]
        });
      }
    }

    if (data.curve && Number.isFinite(Number(data.curve.confidence))) {
      curveConfidenceEl.textContent = (Number(data.curve.confidence) * 100).toFixed(1) + '%';
    }

    if (data.status) {
      const status = String(data.status).toLowerCase();
      if (status === 'listening' || status === 'waiting' || status === 'idle') {
        statusEl.textContent = 'Listening / Waiting for aircraft...';
      } else if (status === 'no_signal') {
        statusEl.textContent = 'Listening / Waiting for aircraft...';
      } else if (status === 'ok') {
        const count = Array.isArray(data.candidates) ? data.candidates.length : 0;
        const at = data.timestamp_utc ? ' · ' + new Date(data.timestamp_utc).toLocaleTimeString() : '';
        statusEl.textContent = 'Tracking ' + count + ' candidate' + (count === 1 ? '' : 's') + at;
      } else {
        statusEl.textContent = (data.message ? data.message : 'Status: ' + data.status);
      }
    }

    const candidates = data.candidates || data.detections || data.matches || [];
    renderCandidates(candidates);
  }

  function connect() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    socket = new WebSocket(protocol + '//' + window.location.host + '/ws/state');
    socket.onopen = function () {
      statusEl.textContent = 'Listening / Waiting for aircraft...';
    };
    socket.onmessage = function (event) {
      try {
        handleState(JSON.parse(event.data));
      } catch (err) {
        statusEl.textContent = 'Bad state message';
      }
    };
    socket.onerror = function () {
      statusEl.textContent = 'WebSocket error — retrying…';
    };
    socket.onclose = function () {
      statusEl.textContent = 'Disconnected — reconnecting…';
      setTimeout(connect, 1500);
    };
  }

  connect();
})();
</script>
</body>
</html>
"""


def _build_mulaw_decode_table() -> np.ndarray:
    """Return a 256-entry G.711 μ-law -> int16 lookup table."""
    table = np.empty(256, dtype=np.int16)
    for byte in range(256):
        u = (~byte) & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        if sign:
            sample = -sample
        table[byte] = np.int16(np.clip(sample, -32768, 32767))
    return table


_MULAW_DECODE_TABLE = _build_mulaw_decode_table()


def decode_mulaw(data: bytes | bytearray | memoryview | str) -> np.ndarray:
    """Decode G.711 μ-law audio (base64 string, raw bytes) to float32."""
    if isinstance(data, str):
        text = data.strip()
        if text.startswith("data:") and "," in text:
            text = text.split(",", 1)[1]
        raw = base64.b64decode(text)
    else:
        raw = bytes(data)
    if not raw:
        return np.empty(0, dtype=np.float32)
    encoded = np.frombuffer(raw, dtype=np.uint8)
    decoded = _MULAW_DECODE_TABLE[encoded].astype(np.float32) / 32768.0
    return np.ascontiguousarray(decoded, dtype=np.float32)


def decode_pcm16(data: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode little-endian signed 16-bit PCM mono bytes to float32."""
    raw = bytes(data)
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    pcm = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(pcm, dtype=np.float32)


def encode_mulaw(samples: np.ndarray) -> bytes:
    """Encode float samples in ``[-1, 1]`` to G.711 μ-law bytes (utility)."""
    arr = np.asarray(samples, dtype=np.float64)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = np.clip(np.round(arr * 32768.0), -32768, 32767).astype(np.int16)
    sign = np.where(pcm < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(pcm.astype(np.int32)), 32635)
    magnitude = magnitude + 0x84
    exponent = np.clip(
        np.floor(np.log2(magnitude.astype(np.float64))).astype(np.int32) - 7,
        0,
        7,
    )
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    encoded = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return encoded.astype(np.uint8).tobytes()


@dataclass(slots=True)
class StreamSettings:
    """Server-wide defaults and optional config object for the WS endpoint."""

    provider_name: str = field(default_factory=default_provider_name)
    provider: AdsbProvider | None = None
    area_code: str | None = DEFAULT_AREA_CODE
    receiver_latitude_deg: float | None = None
    receiver_longitude_deg: float | None = None
    window_s: float = DEFAULT_WINDOW_S
    hop_s: float = DEFAULT_HOP_S
    sample_rate: int = DEFAULT_SAMPLE_RATE
    input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE
    mode: AudioMode = "telephony"
    radius_km: float = DEFAULT_RADIUS_KM
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    min_curve_confidence: float = DEFAULT_MIN_CURVE_CONFIDENCE


@dataclass(slots=True)
class WsStreamConfig:
    """Configuration accepted by :func:`create_app` as a positional object.

    ``provider`` may be either a provider name (``"adsblol"``, ``"opensky"``)
    or an :class:`AdsbProvider` instance.  When omitted, the default is
    ``adsb.lol`` unless ``SKYTRACE_PROVIDER`` overrides it.
    """

    provider: str | AdsbProvider | None = None
    area_code: str | None = DEFAULT_AREA_CODE
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    receiver_latitude_deg: float | None = None
    receiver_longitude_deg: float | None = None
    radius_km: float = DEFAULT_RADIUS_KM
    window_s: float = DEFAULT_WINDOW_S
    hop_s: float = DEFAULT_HOP_S
    sample_rate: int = DEFAULT_SAMPLE_RATE
    input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE
    mode: AudioMode = "telephony"
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    min_curve_confidence: float = DEFAULT_MIN_CURVE_CONFIDENCE


StreamConfig = WsStreamConfig
WsServerConfig = WsStreamConfig


def _resolve_receiver_coordinates(
    settings: StreamSettings,
    area_code: str | None,
) -> tuple[float, float]:
    if (
        settings.receiver_latitude_deg is not None
        and settings.receiver_longitude_deg is not None
    ):
        return (
            float(settings.receiver_latitude_deg),
            float(settings.receiver_longitude_deg),
        )
    code = area_code if area_code is not None else settings.area_code
    if code:
        box = resolve_search_bbox(area_code=code)
        return float(box.center_lat), float(box.center_lon)
    return DEFAULT_RECEIVER_LATITUDE_DEG, DEFAULT_RECEIVER_LONGITUDE_DEG


def _resolve_receiver_prior(
    settings: StreamSettings,
    area_code: str | None,
) -> tuple[float, float, float]:
    """Return (lat, lon, radius_km) for the area-code or explicit prior."""
    if (
        settings.receiver_latitude_deg is not None
        and settings.receiver_longitude_deg is not None
    ):
        return (
            float(settings.receiver_latitude_deg),
            float(settings.receiver_longitude_deg),
            float(settings.radius_km),
        )
    code = area_code if area_code is not None else settings.area_code
    if code:
        box = resolve_search_bbox(area_code=code)
        radius = float(settings.radius_km)
        try:
            entry = lookup_region(str(code).strip())
        except Exception:
            entry = None
        if entry is not None:
            radius = float(entry.radius_km)
        return float(box.center_lat), float(box.center_lon), radius
    return (
        DEFAULT_RECEIVER_LATITUDE_DEG,
        DEFAULT_RECEIVER_LONGITUDE_DEG,
        float(settings.radius_km),
    )


def _initial_state_payload(settings: StreamSettings) -> dict[str, Any]:
    lat, lon, radius_km = _resolve_receiver_prior(settings, settings.area_code)
    estimate = LocationEstimate(
        latitude_deg=lat,
        longitude_deg=lon,
        radius_km=radius_km,
        iteration=0,
        prior_latitude_deg=lat,
        prior_longitude_deg=lon,
        prior_radius_km=radius_km,
    )
    location = estimate.as_dict()
    return {
        "type": "state",
        "event": "state",
        "status": "listening",
        "message": LISTENING_MESSAGE,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": settings.mode,
        "area_code": settings.area_code,
        "receiver": {
            "latitude_deg": lat,
            "longitude_deg": lon,
            "radius_km": radius_km,
        },
        "location": location,
        "estimate": location,
        "curve": None,
        "candidates": [],
        "detections": [],
        "matches": [],
        "top_candidate": None,
    }


class _StateHub:
    """Fan-out latest location/candidate state to ``/ws/state`` clients."""

    def __init__(self, initial_state: Mapping[str, Any]) -> None:
        self._latest: dict[str, Any] = dict(initial_state)
        self._subscribers: list[WebSocket] = []

    @property
    def latest(self) -> dict[str, Any]:
        return dict(self._latest)

    async def register(self, websocket: WebSocket) -> None:
        self._subscribers.append(websocket)
        try:
            await websocket.send_json(self._latest)
        except Exception:
            self.unregister(websocket)
            raise

    def unregister(self, websocket: WebSocket) -> None:
        try:
            self._subscribers.remove(websocket)
        except ValueError:
            pass

    async def publish(self, state: Mapping[str, Any]) -> None:
        self._latest = dict(state)
        for websocket in list(self._subscribers):
            try:
                await websocket.send_json(self._latest)
            except Exception:
                self.unregister(websocket)


def _make_provider(provider_name: str) -> AdsbProvider:
    return create_provider(provider_name)


class _StreamSession:
    """Per-connection ingest, DSP, and ADS-B matching state."""

    def __init__(
        self,
        settings: StreamSettings,
        *,
        provider_name: str,
        area_code: str | None,
        input_sample_rate: int,
    ) -> None:
        self.settings = settings
        resolved_provider_name = (
            provider_name if provider_name is not None else settings.provider_name
        )
        self.provider_name = str(resolved_provider_name).strip().lower()
        self.input_sample_rate = int(input_sample_rate)
        if self.input_sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.encoding = "mulaw"
        self.area_code = area_code if area_code is not None else settings.area_code
        self.receiver_latitude_deg, self.receiver_longitude_deg = (
            _resolve_receiver_coordinates(settings, area_code)
        )
        prior_lat, prior_lon, prior_radius_km = _resolve_receiver_prior(
            settings, area_code
        )
        self.location_estimator = GridLocationEstimator(
            latitude_deg=prior_lat,
            longitude_deg=prior_lon,
            radius_km=prior_radius_km,
        )
        self.ring = RingBuffer(
            sample_rate=settings.sample_rate,
            window_s=settings.window_s,
            hop_s=settings.hop_s,
            mode=settings.mode,
            source_id="ws-audio",
        )
        self.provider: AdsbProvider | None = settings.provider
        self._owns_provider = False

    def _ensure_provider(self) -> AdsbProvider:
        if self.provider is not None:
            return self.provider
        self.provider_name = normalize_provider_name(self.provider_name)
        self.provider = create_provider(self.provider_name)
        self._owns_provider = True
        return self.provider

    def _update_payload(
        self,
        chunk: AudioChunk,
        *,
        status: str,
        curve: Any | None = None,
        rows: list[dict[str, Any]] | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        location = self.location_estimator.current.as_dict()
        stream_start = self.ring.stream_start_utc or chunk.timestamp_utc
        window_end = chunk.timestamp_utc + timedelta(seconds=chunk.duration_s)
        candidate_rows = list(rows) if rows else []
        payload: dict[str, Any] = {
            "type": "update",
            "event": "update",
            "status": status,
            "timestamp_utc": chunk.timestamp_utc.isoformat(),
            "window_start_utc": chunk.timestamp_utc.isoformat(),
            "window_end_utc": window_end.isoformat(),
            "window_duration_s": float(chunk.duration_s),
            "stream_start_utc": stream_start.isoformat(),
            "stream_duration_s": float(self.ring.total_duration_s),
            "mode": chunk.mode,
            "area_code": self.area_code,
            "receiver": {
                "latitude_deg": self.receiver_latitude_deg,
                "longitude_deg": self.receiver_longitude_deg,
            },
            "location": location,
            "estimate": location,
            "curve": None,
            "candidates": candidate_rows,
            # Aliases to stay forgiving about downstream naming.
            "detections": candidate_rows,
            "matches": candidate_rows,
            "top_candidate": candidate_rows[0] if candidate_rows else None,
        }
        if curve is not None:
            payload["curve"] = {
                "confidence": float(curve.confidence),
                "duration_s": float(curve.duration_s),
                "min_freq_hz": float(curve.min_freq_hz),
                "max_freq_hz": float(curve.max_freq_hz),
                "start_relative_shift": float(curve.relative_shift[0]),
                "end_relative_shift": float(curve.relative_shift[-1]),
            }
        if message is not None:
            payload["message"] = message
        return payload

    def analyze_window(self, chunk: AudioChunk) -> dict[str, Any]:
        """Run telephony DSP + ADS-B matching for one completed window."""
        try:
            curve = process_chunk(chunk)
        except ValueError as exc:
            return self._update_payload(
                chunk,
                status="no_signal",
                message=str(exc),
            )

        if float(curve.confidence) < self.settings.min_curve_confidence:
            return self._update_payload(
                chunk,
                status="listening",
                curve=curve,
                message=LISTENING_MESSAGE,
            )

        provider = self._ensure_provider()
        bbox = bbox_for_receiver(
            self.receiver_latitude_deg,
            self.receiver_longitude_deg,
            self.settings.radius_km,
        )
        window_end = chunk.timestamp_utc + timedelta(seconds=chunk.duration_s)
        tracks = provider.fetch_tracks(
            bbox,
            start_time=chunk.timestamp_utc,
            end_time=window_end,
        )
        if not tracks:
            return self._update_payload(
                chunk,
                status="listening",
                curve=curve,
                message=LISTENING_MESSAGE,
            )

        results = rank_candidates(
            curve,
            tracks,
            receiver_latitude_deg=self.receiver_latitude_deg,
            receiver_longitude_deg=self.receiver_longitude_deg,
            reference_time_utc=chunk.timestamp_utc,
        )
        rows = build_candidate_rows(
            results[: self.settings.max_candidates],
            curve,
            reference_time_utc=chunk.timestamp_utc,
            receiver_latitude_deg=self.receiver_latitude_deg,
            receiver_longitude_deg=self.receiver_longitude_deg,
        )
        if not rows:
            return self._update_payload(
                chunk,
                status="listening",
                curve=curve,
                message=LISTENING_MESSAGE,
            )

        try:
            self.location_estimator.update(rows[0])
        except Exception:  # pragma: no cover - location update is best effort
            pass
        return self._update_payload(
            chunk,
            status="ok",
            curve=curve,
            rows=rows,
        )

    def close(self) -> None:
        if self._owns_provider and self.provider is not None:
            try:
                self.provider.close()
            except Exception:  # pragma: no cover - defensive cleanup
                pass
            self.provider = None
            self._owns_provider = False


def analyze_window(
    chunk: AudioChunk,
    *,
    session: _StreamSession | None = None,
    config: WsStreamConfig | None = None,
    provider: AdsbProvider | None = None,
    provider_name: str | None = None,
    area_code: str | None = None,
    receiver_latitude_deg: float | None = None,
    receiver_longitude_deg: float | None = None,
    radius_km: float = DEFAULT_RADIUS_KM,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    min_curve_confidence: float = DEFAULT_MIN_CURVE_CONFIDENCE,
) -> dict[str, Any]:
    """Analyze one window with telephony DSP + ADS-B matching.

    This convenience wrapper is useful for tests and custom transports that
    want to reuse the same pipeline as the WebSocket endpoint.
    """
    if session is not None:
        return session.analyze_window(chunk)

    if config is not None:
        if isinstance(config, StreamSettings):
            if config.provider is not None:
                provider = config.provider
                provider_name = "custom"
            else:
                provider_name = config.provider_name
            if receiver_latitude_deg is None:
                receiver_latitude_deg = config.receiver_latitude_deg
            if receiver_longitude_deg is None:
                receiver_longitude_deg = config.receiver_longitude_deg
            if area_code is None:
                area_code = config.area_code
            radius_km = config.radius_km
            max_candidates = config.max_candidates
            min_curve_confidence = config.min_curve_confidence
        else:
            if config.provider is None:
                pass
            elif isinstance(config.provider, str):
                provider_name = config.provider
            else:
                provider = config.provider
                provider_name = "custom"
            if receiver_latitude_deg is None:
                receiver_latitude_deg = (
                    config.receiver_latitude_deg
                    if config.receiver_latitude_deg is not None
                    else config.latitude_deg
                )
            if receiver_longitude_deg is None:
                receiver_longitude_deg = (
                    config.receiver_longitude_deg
                    if config.receiver_longitude_deg is not None
                    else config.longitude_deg
                )
            if area_code is None:
                area_code = config.area_code
            radius_km = config.radius_km
            max_candidates = config.max_candidates
            min_curve_confidence = config.min_curve_confidence

    if provider is None:
        provider_name = normalize_provider_name(provider_name)
    else:
        provider_name = (provider_name or "custom").strip().lower()

    settings = StreamSettings(
        provider_name=provider_name,
        provider=provider,
        area_code=area_code if area_code is not None else DEFAULT_AREA_CODE,
        receiver_latitude_deg=receiver_latitude_deg,
        receiver_longitude_deg=receiver_longitude_deg,
        radius_km=radius_km,
        max_candidates=max_candidates,
        min_curve_confidence=min_curve_confidence,
    )
    new_session = _StreamSession(
        settings,
        provider_name=settings.provider_name,
        area_code=area_code,
        input_sample_rate=DEFAULT_INPUT_SAMPLE_RATE,
    )
    new_session.ring.push(
        chunk.samples,
        sample_rate=chunk.sample_rate,
        timestamp_utc=chunk.timestamp_utc,
    )
    try:
        return new_session.analyze_window(chunk)
    finally:
        new_session.close()


def _extract_media_payload(
    payload: Mapping[str, Any],
) -> tuple[str | None, str | None, int | None]:
    """Extract (base64 payload, encoding, sample_rate) from a JSON frame."""
    media = payload.get("media")
    b64: str | None = None
    if isinstance(media, Mapping):
        raw_payload = media.get("payload")
        if isinstance(raw_payload, str):
            b64 = raw_payload
    if b64 is None:
        raw_payload = payload.get("payload")
        if isinstance(raw_payload, str):
            b64 = raw_payload

    encoding = payload.get("encoding")
    sample_rate = payload.get("sampleRate", payload.get("sample_rate"))

    start = payload.get("start")
    if isinstance(start, Mapping):
        media_format = start.get("mediaFormat") or start.get("media_format")
        if isinstance(media_format, Mapping):
            encoding = encoding or media_format.get("encoding")
            sample_rate = (
                sample_rate
                or media_format.get("sampleRate")
                or media_format.get("sample_rate")
            )
    if isinstance(media, Mapping):
        encoding = encoding or media.get("encoding")
        sample_rate = sample_rate or media.get("sampleRate") or media.get("sample_rate")

    parsed_rate: int | None = None
    if sample_rate is not None:
        try:
            value = int(float(sample_rate))
            if value > 0:
                parsed_rate = value
        except (TypeError, ValueError):
            parsed_rate = None
    return (
        b64,
        str(encoding) if encoding is not None else None,
        parsed_rate,
    )


def _event_name(payload: Mapping[str, Any]) -> str:
    event = payload.get("event")
    if event is None:
        event = payload.get("type")
    return str(event).strip().lower() if event is not None else ""


async def _feed_and_send(
    websocket: WebSocket,
    session: _StreamSession,
    samples: np.ndarray,
    sample_rate: int,
    *,
    state_hub: _StateHub | None = None,
) -> None:
    windows = session.ring.push(samples, sample_rate=sample_rate)
    for window in windows:
        try:
            payload = await asyncio.to_thread(session.analyze_window, window)
        except Exception as exc:  # noqa: BLE001 - keep the socket alive on bad windows
            location = session.location_estimator.current.as_dict()
            payload = {
                "type": "update",
                "event": "update",
                "status": "error",
                "message": str(exc),
                "timestamp_utc": window.timestamp_utc.isoformat(),
                "window_start_utc": window.timestamp_utc.isoformat(),
                "window_end_utc": (
                    window.timestamp_utc + timedelta(seconds=window.duration_s)
                ).isoformat(),
                "mode": window.mode,
                "area_code": session.area_code,
                "location": location,
                "estimate": location,
                "curve": None,
                "candidates": [],
                "detections": [],
                "matches": [],
                "top_candidate": None,
            }
        if "location" not in payload:
            location = session.location_estimator.current.as_dict()
            payload["location"] = location
            payload["estimate"] = location
        await websocket.send_json(payload)
        if state_hub is not None:
            state_payload = dict(payload)
            state_payload["type"] = "state"
            state_payload["event"] = "state"
            await state_hub.publish(state_payload)


def create_app(
    config: WsStreamConfig | None = None,
    *,
    provider: AdsbProvider | None = None,
    provider_name: str | None = None,
    area_code: str | None = DEFAULT_AREA_CODE,
    receiver_latitude_deg: float | None = None,
    receiver_longitude_deg: float | None = None,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    input_sample_rate: int = DEFAULT_INPUT_SAMPLE_RATE,
    mode: AudioMode = "telephony",
    radius_km: float = DEFAULT_RADIUS_KM,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    min_curve_confidence: float = DEFAULT_MIN_CURVE_CONFIDENCE,
    voice_target: str | None = None,
) -> FastAPI:
    """Build the live telephony WebSocket FastAPI application."""
    if isinstance(config, StreamSettings):
        settings = config
    else:
        if config is not None:
            if config.provider is None:
                pass
            elif isinstance(config.provider, str):
                provider_name = config.provider
            else:
                provider = config.provider
                provider_name = "custom"
            area_code = config.area_code if area_code is None else area_code
            if receiver_latitude_deg is None:
                receiver_latitude_deg = (
                    config.receiver_latitude_deg
                    if config.receiver_latitude_deg is not None
                    else config.latitude_deg
                )
            if receiver_longitude_deg is None:
                receiver_longitude_deg = (
                    config.receiver_longitude_deg
                    if config.receiver_longitude_deg is not None
                    else config.longitude_deg
                )
            window_s = config.window_s
            hop_s = config.hop_s
            sample_rate = config.sample_rate
            input_sample_rate = config.input_sample_rate
            mode = config.mode
            radius_km = config.radius_km
            max_candidates = config.max_candidates
            min_curve_confidence = config.min_curve_confidence

        if provider is None:
            provider_name = normalize_provider_name(provider_name)
        else:
            provider_name = (provider_name or "custom").strip().lower()

        settings = StreamSettings(
            provider_name=provider_name,
            provider=provider,
            area_code=area_code,
            receiver_latitude_deg=receiver_latitude_deg,
            receiver_longitude_deg=receiver_longitude_deg,
            window_s=window_s,
            hop_s=hop_s,
            sample_rate=sample_rate,
            input_sample_rate=input_sample_rate,
            mode=mode,
            radius_km=radius_km,
            max_candidates=max_candidates,
            min_curve_confidence=min_curve_confidence,
        )
    application = FastAPI(
        title="skytrace live telephony ingest",
        version="0.1.0",
    )
    application.state.stream_settings = settings
    state_hub = _StateHub(_initial_state_payload(settings))
    application.state.state_hub = state_hub

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": settings.mode,
            "window_s": settings.window_s,
            "hop_s": settings.hop_s,
            "sample_rate": settings.sample_rate,
        }

    @application.post("/voice")
    async def voice(request: Request) -> Response:
        """TwiML webhook: fork unidirectional call audio to /ws/audio."""
        hostname = request.url.hostname or "localhost"
        stream_url = f"wss://{hostname}/ws/audio"
        if voice_target is not None and voice_target.strip():
            target = voice_target.strip()
        else:
            target = _voice_dial_target()
        stream_attr = xml_escape(stream_url, {'"': "&quot;"})
        body = (
            "<Response>"
            "<Start>"
            f'<Stream url="{stream_attr}" />'
            "</Start>"
            f"<Dial>{xml_escape(target)}</Dial>"
            "</Response>"
        )
        return Response(content=body, media_type="application/xml")

    @application.get("/phone", response_class=HTMLResponse)
    def phone() -> HTMLResponse:
        return HTMLResponse(_PHONE_HTML)

    @application.get("/map", response_class=HTMLResponse)
    def map_view() -> HTMLResponse:
        return HTMLResponse(_MAP_HTML)

    @application.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await state_hub.register(websocket)
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            state_hub.unregister(websocket)

    @application.websocket("/ws/audio")
    async def ws_audio(websocket: WebSocket) -> None:
        params = websocket.query_params
        area_code_param = params.get("area_code", params.get("areaCode"))
        provider_param = params.get("provider")
        if provider_param is None:
            provider_param = (
                settings.provider_name
                if settings.provider is None
                else "custom"
            )
        rate_param = params.get("sample_rate", params.get("sampleRate"))
        try:
            connection_rate = (
                int(float(rate_param))
                if rate_param is not None
                else settings.input_sample_rate
            )
            session = _StreamSession(
                settings,
                provider_name=provider_param,
                area_code=area_code_param,
                input_sample_rate=connection_rate,
            )
        except Exception as exc:
            await websocket.close(code=1008, reason=str(exc))
            return

        await websocket.accept()
        try:
            while True:
                message = await websocket.receive()
                message_type = message.get("type")
                if message_type == "websocket.disconnect":
                    break
                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    if raw_bytes:
                        samples = decode_pcm16(raw_bytes)
                        await _feed_and_send(
                            websocket,
                            session,
                            samples,
                            session.input_sample_rate,
                            state_hub=state_hub,
                        )
                    continue

                text = message.get("text")
                if text is None or not text.strip():
                    continue

                try:
                    parsed = json.loads(text)
                except (TypeError, ValueError):
                    # Also accept a bare base64 μ-law frame.
                    try:
                        samples = decode_mulaw(text.strip())
                    except Exception:
                        continue
                    if samples.size:
                        await _feed_and_send(
                            websocket,
                            session,
                            samples,
                            session.input_sample_rate,
                            state_hub=state_hub,
                        )
                    continue

                if not isinstance(parsed, Mapping):
                    continue
                event = _event_name(parsed)
                if event in ("stop", "end", "close"):
                    break
                b64, encoding, frame_rate = _extract_media_payload(parsed)
                if encoding:
                    session.encoding = encoding.strip().lower()
                if frame_rate:
                    session.input_sample_rate = frame_rate
                if event in ("connected", "start") and b64 is None:
                    continue

                if not b64:
                    continue
                try:
                    raw = base64.b64decode(b64)
                except Exception:
                    continue
                if not raw:
                    continue

                encoding_name = session.encoding.lower()
                is_pcm = (
                    "pcm" in encoding_name
                    and "mulaw" not in encoding_name
                    and "ulaw" not in encoding_name
                )
                if event == "media" and not is_pcm:
                    # Twilio Media Streams: base64 8 kHz μ-law -> 16 kHz float32.
                    mulaw_samples = decode_mulaw(raw)
                    if not mulaw_samples.size:
                        continue
                    source_rate = (
                        frame_rate
                        or session.input_sample_rate
                        or DEFAULT_TWILIO_SAMPLE_RATE
                    )
                    samples = _resample_to_16k(mulaw_samples, source_rate)
                    await _feed_and_send(
                        websocket,
                        session,
                        samples,
                        DEFAULT_SAMPLE_RATE,
                        state_hub=state_hub,
                    )
                else:
                    if is_pcm:
                        samples = decode_pcm16(raw)
                    else:
                        samples = decode_mulaw(raw)
                    if samples.size:
                        await _feed_and_send(
                            websocket,
                            session,
                            samples,
                            session.input_sample_rate,
                            state_hub=state_hub,
                        )
        except WebSocketDisconnect:
            pass
        finally:
            session.close()

    return application


# Module-level app for ``uvicorn skytrace.ingest.ws_server:app``.
app = create_app()

__all__ = [
    "DEFAULT_AREA_CODE",
    "DEFAULT_INPUT_SAMPLE_RATE",
    "DEFAULT_TWILIO_SAMPLE_RATE",
    "StreamConfig",
    "StreamSettings",
    "WsServerConfig",
    "WsStreamConfig",
    "analyze_window",
    "app",
    "create_app",
    "decode_mulaw",
    "decode_pcm16",
    "decode_twilio_media_payload",
    "encode_mulaw",
]
