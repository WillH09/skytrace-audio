# skytrace-audio

Geolocate aircraft from ambient audio Doppler shifts matched against live ADS-B
trajectories. Skytrace extracts a narrowband engine-tone Doppler curve from a
recording or live audio stream, predicts the radial-velocity curve for each
nearby aircraft from ADS-B state/history, and ranks the best matches.

Skytrace is **real-data-first**: the runtime defaults to the public
`https://api.adsb.lol` API (no API key required), honours an optional
`SKYTRACE_PROVIDER=adsblol|opensky` override, and contains no mock flight
injection. If no real aircraft are returned, or no Doppler curve crosses the
confidence threshold, the live UI stays cleanly at
**“Listening / Waiting for aircraft...”** instead of fabricating candidates.

Offline WAV analysis and live audio streaming share the same preprocessing,
harmonic-comb detector, Viterbi tracker, and Doppler matcher.

## Architecture

```text
                    OFFLINE FILE MODE                      LIVE STREAM MODE
              ┌──────────────────────────┐        ┌────────────────────────────────┐
              │  WAV / audio recording   │        │  PC Line-In · PipeWire/Pulse   │
              │  ingest/file_loader.py   │        │  VB-Cable · BlackHole · /phone │
              └────────────┬─────────────┘        │  /ws/audio (PCM16 · μ-law)     │
                           │                      │  ingest/live_device.py         │
                           │                      │  ingest/ws_server.py           │
                           │                      └───────────────┬────────────────┘
                           │                                      │
                           │                      ┌───────────────▼────────────────┐
                           │                      │  ingest/ring_buffer.py         │
                           │                      │  16 kHz · 8 s window · 2 s hop │
                           │                      └───────────────┬────────────────┘
                           │                                      │
                           └──────────────────┬───────────────────┘
                                              │  AudioChunk (immutable, mono 16 kHz)
                                              ▼
                            ┌─────────────────────────────────────────┐
                            │  dsp/preprocess.py                      │
                            │  resample → telephony bandpass →        │
                            │  rolling-median spectral whitening      │
                            └───────────────────┬─────────────────────┘
                                                ▼
                            ┌─────────────────────────────────────────┐
                            │  dsp/detector.py                        │
                            │  STFT → harmonic-comb f0 candidates →   │
                            │  speech/transient noise gate            │
                            └───────────────────┬─────────────────────┘
                                                ▼
                            ┌─────────────────────────────────────────┐
                            │  dsp/tracker.py                         │
                            │  Viterbi smooth ridge → DopplerCurve    │
                            └───────────────────┬─────────────────────┘
                                                ▼
          ADS-B provider (adsb.lol default / OpenSky) ──► matcher/doppler_matcher.py
          predicted f_obs / f_rest = c / (c + v_r)    ──► ranked candidates + probabilities
                                                ▼
                            ┌─────────────────────────────────────────┐
                            │  matcher/location_estimator.py          │
                            │  Bayesian grid posterior →              │
                            │  receiver uncertainty circle            │
                            └─────────────────────────────────────────┘
```

Each completed 8-second window (2-second hop by default) is processed
independently. Live transports publish ranked JSON updates over the active
WebSocket and to `/ws/state`, which drives the `/map` view.

## DSP & Localization Pipeline

### Telephony harmonic-comb filter + Viterbi ridge tracking

Telephony audio is band-limited (roughly 300–3200 Hz), noisy, and often lacks a
clean fundamental. Skytrace exploits the fact that an engine/propeller tone has
many harmonics that all shift together during a flyover:

1. **Preprocess** (`dsp/preprocess.py`): resample to 16 kHz, apply a zero-phase
   4th-order Butterworth 300–3200 Hz bandpass, then flatten fixed channel
   colouration with rolling-median spectral whitening. Whitening divides each
   STFT magnitude bin by a local frequency median, preserving narrowband
   harmonic peaks while suppressing broadband noise.
2. **High-resolution STFT**: 4096-point Hann windows with a 256-sample hop.
3. **Harmonic-comb scoring** (`dsp/detector.py`): for candidate fundamentals
   from 50–400 Hz in 0.25 Hz steps, sum in-band power at integer multiples
   `2f0, 3f0, …` inside 300–3200 Hz. Harmonics are weighted by `1 / N**0.1` so
   sub-harmonics do not win by accumulating noise across many empty comb teeth,
   while true fundamentals still collect their full harmonic series.
4. **Speech/transient gate**: frames with high positive spectral flux (plosives,
   clicks) or high spectral flatness (broadband noise/speech) are down-weighted
   so they cannot dominate tracking.
5. **Viterbi ridge tracking** (`dsp/tracker.py`): a dynamic program picks the
   smoothest high-scoring sequence of candidate frequencies with a quadratic
   jump penalty, rejecting isolated jumps and outliers. The emitter rest
   frequency is estimated as the harmonic mean of observed frequencies, and the
   extracted ridge yields
   `DopplerCurve.relative_shift = f_observed / f_rest - 1`.
6. **Doppler matching** (`matcher/doppler_matcher.py`): each ADS-B track predicts
   the radial velocity `v_r(t)` relative to the receiver, then

   ```text
   f_observed / f_rest = c / (c + v_r(t)),   c = 343 m/s
   ```

   Candidates are ranked by normalized curve correlation and RMSE, then
   converted to probabilities with a temperature-scaled softmax. A curve below
   the confidence threshold is treated as “Listening / Waiting for aircraft...”
   rather than matched against noise.

### Bayesian narrowing circle

`matcher/location_estimator.py` keeps a discrete grid posterior over receiver
latitude/longitude centred on the configured area-code prior. Every confident
aircraft match contributes a Gaussian likelihood based on the residual between
the grid cell’s distance to the matched aircraft and the observed closest-
approach distance. Repeated consistent matches concentrate posterior mass and
shrink the credible radius, while inconsistent observations leave the estimate
broad. The current mean and radius are published as `location`/`estimate` in
every update and rendered as the animated uncertainty circle on `/map`.

## Quickstart

### Local virtualenv

```bash
git clone <repo-url> skytrace-audio
cd skytrace-audio
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Generate the deterministic 10-second synthetic flyover fixtures when needed
(tests generate their own temporary copies):

```bash
python tests/generate_synthetic_audio.py
```

Analyze a telephony recording against live ADS-B data (network required;
`adsb.lol` is the default provider):

```bash
skytrace analyze tests/fixtures/flyover_telephony.wav \
  --timestamp 2026-12-21T12:00:00Z \
  --lat 37.7749 --lon -122.4194 \
  --telephony-mode --provider adsblol
```

Use OpenSky instead with `--provider opensky` or `SKYTRACE_PROVIDER=opensky`
(optional `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` improve rate limits).

### Docker

```bash
docker build -t skytrace-audio .

# Offline analysis (mount the fixture/audio directory)
docker run --rm -v "$PWD/tests/fixtures:/data:ro" skytrace-audio \
  skytrace analyze /data/flyover_telephony.wav \
  --timestamp 2026-12-21T12:00:00Z \
  --lat 37.7749 --lon -122.4194 \
  --telephony-mode --provider adsblol

# Live WebSocket ingest server
docker run --rm -p 8000:8000 skytrace-audio \
  skytrace stream --source ws --port 8000 --area-code 303 --provider adsblol
```

The image includes `libsndfile1` and `libportaudio2`. For local hardware audio
capture in Docker, pass the host audio device/socket (for example
`--device /dev/snd` and the PipeWire/Pulse socket mounts); WebSocket ingest and
`/phone` need no audio device inside the container.

### Live `adsb.lol` mode

```bash
# adsb.lol is the default; SKYTRACE_PROVIDER=adsblol makes it explicit.
SKYTRACE_PROVIDER=adsblol skytrace stream \
  --source ws --port 8000 --area-code 303

# Open http://localhost:8000/map and http://localhost:8000/phone
```

Serve `/ws/audio` for remote or Twilio-style streams. `/ws/audio` accepts either:

- **Binary frames**: raw little-endian signed 16-bit mono PCM (8 kHz default;
  override with `?sample_rate=16000`).
- **Twilio Media Streams JSON frames**: base64 G.711 μ-law in
  `{"event":"media","media":{"payload":"..."}}`, optionally preceded by a
  `start` event declaring `mediaFormat.sampleRate`/`encoding`.

Other endpoints:

- `GET /map` — light-mode Leaflet map with OpenStreetMap tiles (no API key),
  live Bayesian uncertainty circle with subtle pulse animation on updates,
  ranked aircraft markers, and the clean “Listening / Waiting for aircraft...”
  state when no real matches are available.
- `GET /phone` — browser microphone streamer (16 kHz mono PCM16).
- `POST /voice` — optional TwiML webhook that forks unidirectional call audio
  to `wss://<host>/ws/audio` and dials a target configured through environment
  variables (`SKYTRACE_VOICE_TARGET` or compatible aliases); no phone numbers
  are hardcoded.
- `GET /ws/state` — state fan-out consumed by `/map`.
- `python tests/simulate_twilio_call.py` — replays the generated telephony
  fixture as 20 ms Twilio media frames against `ws://localhost:8000/ws/audio`.

Ranked JSON updates look like:

```json
{
  "type": "update",
  "status": "ok",
  "timestamp_utc": "2026-12-21T12:00:00+00:00",
  "window_duration_s": 8.0,
  "mode": "telephony",
  "curve": {"confidence": 0.87, "min_freq_hz": 110.5, "max_freq_hz": 138.0},
  "candidates": [
    {"rank": 1, "icao24": "abc001", "callsign": "SKY1", "probability": 0.94}
  ]
}
```

When no real flights are returned or confidence stays below the threshold:

```json
{
  "type": "update",
  "status": "listening",
  "message": "Listening / Waiting for aircraft...",
  "candidates": []
}
```

For offline analysis, `--json` emits the same curve, receiver, and ranked
candidate data as machine-readable JSON.

## Real-World Audio Input

### PC Line-In (phone → 3.5 mm TRS aux → desktop line-in)

This is the simplest way to feed real phone/call audio into Skytrace on a
desktop:

1. Use a standard **3.5 mm TRS stereo aux cable** from the phone’s output to
   the desktop’s **line-in** jack (usually blue on a motherboard/sound card) or
   a USB audio interface’s line input. If the phone has no 3.5 mm jack, use a
   **USB-C to 3.5 mm audio adapter/DAC** that supports audio output (not a
   charge-only adapter).
2. On the phone, set media/call volume to roughly 70–80% to avoid clipping,
   start the call/audio, and route it to the adapter or speaker as your phone
   allows. Some USB-C adapters do not carry cellular call audio; in that case
   use speakerphone into a line-in/microphone input or a supported headset path.
3. In the desktop sound settings, select the line-in device, disable
   microphone boost, AGC, noise suppression, and “listen to this device,” and
   set input gain so loud speech does not clip.
4. List devices and capture:

   ```bash
   skytrace stream --list-devices
   skytrace stream --source device --device-index <line-in-index> \
     --area-code 303 --telephony-mode
   ```

   By default this starts the FastAPI `/map` server in-process on port 8000 and
   forwards the captured 16 kHz audio into `/ws/audio`, so
   `http://localhost:8000/map` updates live. To forward to an already-running
   ingest server instead, pass `--ws-url`:

   ```bash
   # Terminal 1: run the ingest + /map server
   skytrace stream --source ws --port 8000 --area-code 303 --provider adsblol

   # Terminal 2: capture a local device and forward 16 kHz PCM16 to it
   skytrace stream --source device --device-index <line-in-index> \
     --area-code 303 --telephony-mode \
     --ws-url ws://localhost:8000/ws/audio
   ```

5. Point the area code at (or pass `--lat`/`--lon` where supported) your actual
   receiver region so ADS-B and the Bayesian prior are centred near you.

**Mobile OS restriction:** iOS and Android do not permit ordinary apps to
silently tap native cellular call audio. Call recording/streaming requires
platform-supported call recording, speakerphone into a microphone, external
hardware/line-in, or a carrier/telephony media stream (such as Twilio Media
Streams) that you are authorised to use. Only capture audio you have consent
and legal permission to record.

### Virtual audio (no cables)

Use a loopback/monitor input to feed any radio, SDR, or telephony app into
Skytrace without physical cables.

**Linux: PipeWire / PulseAudio**

```bash
pactl load-module module-null-sink \
  sink_name=skytrace_sink \
  sink_properties=device.description=SkytraceSink

pactl list short sources | grep skytrace_sink
```

Route the source app to `SkytraceSink` with `pavucontrol` or `qpwgraph`, then:

```bash
skytrace stream --list-devices
skytrace stream --source device --device-index <monitor-index> --area-code 303
```

To remove the temporary sink later, reset audio with `pactl unload-module
module-null-sink` or unload the specific module index.

**macOS: BlackHole**

```bash
brew install blackhole-2ch
```

Create a **Multi-Output Device** in Audio MIDI Setup containing BlackHole 2ch
and your speakers/headphones, route the source app there, then select
**BlackHole 2ch** as Skytrace’s input with `skytrace stream --source device`.

**Windows: VB-Cable**

Route the source app’s output to `CABLE Input` and select `CABLE Output` as
Skytrace’s input device.

## Configuration

| Variable | Purpose |
| --- | --- |
| `SKYTRACE_PROVIDER` | Optional default ADS-B provider: `adsblol` (default) or `opensky`. |
| `OPENSKY_CLIENT_ID`, `OPENSKY_CLIENT_SECRET` | Optional OAuth2 credentials for OpenSky; anonymous access is used otherwise. |
| `SKYTRACE_VOICE_TARGET` | Dial target for the optional `/voice` TwiML webhook. |
| `SKYTRACE_CACHE_DIR` | Directory for the OpenSky SQLite response cache. |

## Development

```bash
source .venv/bin/activate
pytest -v
```

Key layout:

```text
src/skytrace/
  models/frames.py            AudioChunk, DopplerCurve, AircraftMatch
  ingest/file_loader.py       offline WAV/multi-channel loading
  ingest/ring_buffer.py       thread-safe 16 kHz rolling windows
  ingest/live_device.py       sounddevice capture + device listing
  ingest/ws_server.py         FastAPI /ws/audio, /ws/state, /map, /phone, /voice
  dsp/preprocess.py           resampling, telephony bandpass, whitening
  dsp/detector.py             harmonic-comb candidates + transient gate
  dsp/tracker.py              Viterbi Doppler ridge extraction
  adsb/client.py              adsb.lol/OpenSky providers + default factory
  adsb/priors.py              area-code priors and bounding boxes
  matcher/doppler_matcher.py  predicted Doppler ratio + ranking
  matcher/location_estimator.py  Bayesian narrowing circle
  analysis.py                 geometry and candidate-row helpers
  cli.py                      analyze / stream commands
tests/                        unit/integration tests + test-only MockProvider
```

Deterministic mock aircraft helpers live only in `tests/mock_provider.py`;
production runtime code has no mock provider or simulated flight injection.
Generated WAV fixtures, caches, virtualenvs, and `.env` files are ignored by
`.gitignore`.
