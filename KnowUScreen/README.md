# KnowUScreen for ACE

A phone interaction viewer for **ACE**: live screen preview, the input snapshot,
action/bbox overlays, four parsed output fields, history, and model inference
time. The web UI is English; ACE answers can be Chinese or English.
This project uses the ACE compact question/answer protocol, not a generic model
interface. Supply your own ACE checkpoint; weights and adapters are not included.

**System-action recognition currently supports the existing vivo gesture-navigation
setup only.** It is rule-based, not an OS-reported semantic action and not an ACE
prediction. Other phone systems need their own adaptations, even if their video
stream and ordinary touches can already be read.

## Setup

Use Python 3.11 or 3.12. The phone-connected computer needs ADB, scrcpy, and FFmpeg.
Enable USB debugging on the Android phone and authorize the computer.

On macOS:

```sh
brew install android-platform-tools scrcpy ffmpeg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
adb devices
```

On Linux, install the same system tools with your package manager. The bridge
detects the installed scrcpy server and version. For custom installations set
`SCRCPY_SERVER_JAR` and `SCRCPY_SERVER_VERSION` to matching values.
The reference scrcpy version is 3.3.4.

### ACE Service

On the GPU computer, in this source directory:

```sh
python3 -m venv .model-venv
source .model-venv/bin/activate
python -m pip install -r requirements-model.txt
export ACE_MODEL_PATH=/path/to/your/ACE-checkpoint
export ACE_DEVICE=cuda
python -m uvicorn ace_service:app --host 127.0.0.1 --port 8012
```

Use a merged ACE checkpoint, or its matching base checkpoint plus
`ACE_ADAPTER_DIR=/path/to/your/ACE-adapter`. No adapter is needed for merged weights.
Without `ACE_MODEL_PATH`, the service looks in `models/ACE`; it does not silently
download another model. Loading is lazy, so the first request also loads weights.
`ACE_DEVICE=auto` selects CUDA, MPS, or CPU; CPU inference is much slower.
Install a matching PyTorch/torchvision CUDA build if your GPU needs a different wheel.

For a remote GPU, run this on the phone-connected computer:

```sh
ssh -N -L 8012:127.0.0.1:8012 user@gpu-host
```

### Phone Bridge

In another terminal on the phone-connected computer:

```sh
source .venv/bin/activate
export ACE_GENERATE_URL=http://127.0.0.1:8012/generate
python -m uvicorn real_phone_bridge:app --host 127.0.0.1 --port 8020
```

Open [http://127.0.0.1:8020/](http://127.0.0.1:8020/) and operate the phone itself.
No native scrcpy window is needed. **Answer language** switches future answers
and resets previous-step context after an in-flight inference finishes.
Already captured actions waiting for inference use the newly selected language;
existing history is unchanged. **Clear** clears history and queued action snapshots;
the live frame cache continues running.

Check `/api/health` on port 8020 and `/health` on port 8012. Stop each service
or the SSH tunnel with Ctrl+C.

## How Screenshots Are Collected

**Capture is continuous. A touch does not start a new screenshot command.**
The bridge selects images from a video-frame cache; touch detection and visual
change detection determine whether a selected image is sent to ACE.

```text
Android display
  -> scrcpy-server on the phone encodes H.264
  -> ADB reverse connection carries the video to the computer
  -> FFmpeg decodes RGB frames
  -> Python encodes JPEG frames
  -> bounded in-memory frame cache
       |-> browser Live Screen (MJPEG)
       |-> per-action input snapshot -> ACE
```

The image comes from the phone display, not from a Mac screenshot, the native
scrcpy window, or a DOM reconstruction. No html-to-image is used. The model gets
the cached, unannotated JPEG. The browser alone draws action markers and bbox.

The default capture dimension is the phone's original resolution, with JPEG quality
65. H.264 and JPEG are compressed formats, so this is not a lossless pixel copy.
The scrcpy stream requests at most 60 fps; **the current FFmpeg-to-RGB stage is
capped at 12 fps**. A 60 fps stream setting therefore does not mean 60 distinct
model-ready screenshots per second.

The frame cache holds up to 180 entries by default and overwrites older entries.
When no new decoded frame arrives, a heartbeat may reuse the previous JPEG with
a new host timestamp while the capture processes are alive. These entries are
**repeated pixels, not newly captured screen content**, and must not be counted as
fresh visual frames.

### Ordinary Touch Actions

1. **Read the touch.** `adb shell getevent -lt` provides touch down, movement,
   and release events. The bridge groups them into click, long-press, or scroll.
   Drag/swipe gestures are represented as `scroll`.
2. **Select the pre-action image A.** When the gesture is completed, the bridge
   looks back in the frame cache using the recorded touch-start time, selecting
   the latest entry at or before that time. It retains A with this action, so
   waiting for the model does not normally replace A with a later screen.
3. **Check for a changed image B.** Compare A against buffered/new frames whose
   timestamps fall between release and release + **0.6 seconds**. The first
   qualifying change makes the action ready for inference immediately; there
   is no fixed 0.6-second wait after every action.
4. **Queue or skip.** If no comparison passes within that window, mark the action
   `skipped` and release its retained input image. Otherwise retain A and queue
   the action. A serial worker takes the oldest ready action, using its stored
   image and action coordinates.
5. **Send A, not B.** B is evidence that the screen changed. **ACE receives the
   pre-action image A** plus the action query, so it can explain the element the
   user acted on. Input Snapshot displays that same A, optionally annotated.

```text
touch down (t0)            release (t1)         t1 + 0.6 s
      |                         |                  |
select cached A <= t0           |-- inspect B -----|
                                first passing B -> queue A + action
                                no passing B    -> skip
```

The normal touch path aligns decoded-frame arrival and touch-event receipt using
the **same host monotonic clock**. It does not assume that scrcpy PTS and Android
getevent timestamps share an origin. This avoids comparing unrelated clocks,
but USB transfer and decoding latency still mean A is an approximation of the
physical touch instant. With an insufficient/overwritten cache the code may fall
back to an available frame; with no frame it skips the action.

### What Counts As A Change

Both images are converted to grayscale. Global difference `G` is the mean
absolute pixel difference after resizing each image to 64 x 64. Local difference
`L` is computed the same way after first cropping a touch-centered region:
**one third of the screen width by one quarter of its height**. Near an edge,
the crop is shifted inward instead of made smaller.

With the default settings:

```text
score = max(G, 0.25 * G + 0.75 * L)
threshold = max(DIFF_THRESHOLD, DIFF_NOISE_FLOOR) = 0.05
send only if score > threshold
```

The score ranges from 0 to 255 in grayscale intensity units; **0.05 is not 5%**.
It is a visual threshold, not semantic understanding of whether an action
succeeded. Cursor blinking, touch feedback, animations, or compression differences
can pass it; a real change too small or too late can be missed.

### Typing And Manual Description

Typing has a different selection rule. The bridge polls Android keyboard state,
keeps a baseline when the keyboard becomes visible, and updates the most recent
frame observed while it remains visible. Individual touches inside the keyboard
do not each trigger ACE. When it closes, the bridge compares that last
keyboard-visible frame with the baseline using the **global** change score.
If it passes, **that last keyboard-visible frame** is sent for a single TYPE
action, not the post-hide page or the ordinary touch-start frame.
ACE reads the entered text from the image; ADB does not supply the typed string.

Touches outside the keyboard remain ordinary actions. If such a touch closes
the keyboard within the current 1.5-second association window, the extra TYPE
request is suppressed. Keyboard polling is approximate and may miss the final
text before a fast page transition; without a retained visible frame, the code
falls back to an available frame around keyboard close.

**Describe Screen** is a manual exception: it sends the latest cached image with
only a screen-description query, without requiring a touch or a changed frame.

## System Actions: vivo Rules

Different phone systems and navigation modes use different edge regions,
gesture distances, hold timings, and keyboard/window reports.
**Only the current vivo gesture-navigation rules are supported.** The bridge
does not automatically detect the OS and choose a matching rule set.

The current rules run on gestures already classified as `scroll`:

| Gesture | Rule-generated description |
| --- | --- |
| Start at the bottom, swipe upward, release without an endpoint hold | Return to the home screen |
| Start at the bottom, swipe upward, hold the endpoint for at least 100 ms | Open recent apps |
| Swipe inward from the left or right edge | Go back to the previous page |

The hold is estimated from the last significant movement to release, not from
the total gesture duration. Current boundaries are the outer 3.5% on each side
and bottom 1.5%; minimum inward travel is 4% of width and minimum upward travel
is 3.5% of height. These values are heuristics, not universal Android definitions.

When a rule matches, the action explanation comes from local rules in the selected
answer language. ACE is still called for **screen description only**; it is not
asked to predict that system action. The normal visual change gate still applies.

To adapt another system, inspect its actual gestures and update
`BridgeState.fixed_system_gesture_action_desc` in `real_phone_bridge.py`.
The `PHONE_BRIDGE_SYSTEM_GESTURE_*` environment variables expose the edge,
travel, and hold thresholds. More substantial differences require changing the
rules, not just these numbers. Also verify `PhoneTouchListener._detect_device`,
`_norm_point`, and `read_ime_state` for that phone's touch axes, orientation,
navigation mode, and keyboard visibility/bounds before claiming support.

## ACE Input And Output

The request contains one unannotated image and compact JSON
(question strings abbreviated below):

```json
{"context":{"current_app":"...","previous_screen":null,"previous_action":null},"queries":[{"id":"s1","type":"screen_description","question":"..."},{"id":"a1","type":"action_description","question":"..."}]}
```

Ordinary actions use `s1/screen_description` and `a1/action_description`.
The two answers contain `current_page`, `action_relevant_screen_info`,
`action_ui_bbox`, `action_ui_target`, and `action_purpose`.
The browser visualizes bbox and displays the other four fields.
App switches reset previous-step context. Each generated question ends with
`Answer in Chinese.` or `Answer in English.`.

**Model inference** is the service's synchronized `llm_ms`: generation plus
output decoding, excluding preprocessing, queueing, and network latency.
Missing timing is shown as `N/A`.

## Configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `ACE_MODEL_PATH` | `models/ACE` | Local ACE checkpoint directory |
| `ACE_GENERATE_URL` | `http://127.0.0.1:8012/generate` | Model endpoint used by the phone bridge |
| `ADB_SERIAL` | auto | Required when multiple phones are attached |
| `PHONE_BRIDGE_OUTPUT_LANGUAGE` | `Chinese` | Initial answer language |
| `PHONE_BRIDGE_MAX_SIZE` | `0` | Original capture resolution; otherwise longest dimension |
| `PHONE_BRIDGE_JPEG_QUALITY` | `65` | Input JPEG quality |
| `PHONE_BRIDGE_FRAME_BUFFER` | `180` | Maximum cached frame entries, including repeats |
| `PHONE_BRIDGE_POST_DELAY` | `0.6` | Post-release change window in seconds |
| `PHONE_BRIDGE_DIFF_THRESHOLD` | `0.05` | Change threshold |
| `PHONE_BRIDGE_DIFF_NOISE_FLOOR` | `0.05` | Minimum effective threshold |
| `PHONE_BRIDGE_DIFF_LOCAL_WEIGHT` | `0.75` | Touch-region weight |
| `PHONE_BRIDGE_MODEL_HISTORY` | `20` | Maximum completed history records |
| `PHONE_BRIDGE_PACKAGE_APP_MAP` | unset | Optional package-to-app-name JSON object |
| `ACE_REQUEST_LOG` | disabled | Optional request/response JSONL path |

## Limits And Privacy

Use portrait orientation and one primary touch. Some Android builds restrict
`adb shell getevent -lt`; the touch listener requires permission to read it.
The action queue/cache is bounded, not a lossless recorder: very fast input,
long inference times, or reconnects can lose records. The browser preview is
MJPEG, not native WebRTC video.

Keep both services on loopback: they have no authentication. Use an SSH tunnel
for a remote GPU. Screenshots and prompts go to the configured ACE service.
Request logging is disabled by default; enabled logs may contain user input.
Load only trusted model code. The source package contains no device inventory,
screenshots, logs, credentials, weights, or machine-specific configuration.

## License

Licensed under Apache-2.0.
