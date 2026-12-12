# Pigeonator

Pigeonator deters pigeons by friendly means, such as playing a sound recording.
It finds them with a YOLOv5 object detector trained specifically for pigeons and
other birds. It is written in C++ and runs on a Raspberry Pi with its camera
module; it used to be a Python project.

In the following video, you can see pigeonator in action, detecting a pigeon and
playing a recorded window knocking sound that causes the pigeon to fly away:

https://github.com/Mittmich/pigeonator/assets/29502987/ac47c2f7-e768-4a52-a34e-1f839ba1b0da

## Detection logic

To save compute, `deter` detects in two stages. A simple motion detector runs on
every frame. Only while it sees motion (and for `--slack` frames after) are the
frames passed to the YOLOv5 bird detector. A bird is reported once the same
bird has been detected `--minimum_detections` times. A report of one of the
`--target_classes` (default `Pigeon,Crow`) triggers the effector, such as the
sound, at most once per cooldown, and starts a recording of the event with the
detections drawn in. Detections, effector activations and recordings can be
sent to a [birdhub server](https://github.com/Mittmich/birdhub-server).

## Building

Requirements: a C++17 compiler, CMake ≥ 3.22, Ninja, and [Conan 2](https://conan.io).
Conan builds some dependencies with Meson, which needs Python ≥ 3.10 as `python3`.

```sh
conan profile detect            # once
conan install . --output-folder=build --build=missing \
    -c tools.cmake.cmaketoolchain:generator=Ninja
cmake -S . -B build -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=build/conan_toolchain.cmake \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The first `conan install` builds OpenCV and its codecs from source and takes a while
(about 50 minutes on a Raspberry Pi 5).

On 64-bit ARM Linux (Raspberry Pi) add `-pr:h conan/profiles/linux-armv8` to
`conan install`. It builds OpenCV so that bird detection can run in FP16
(about 1.3x faster on a Pi 5, same detections); see the comments in the profile.
Without it, detection runs in FP32.

## Tests

```sh
ctest --test-dir build --output-on-failure   # unit tests (run from the repo root)
./build/tests/e2e_tests                       # end-to-end tests on the videos in tests/test_videos
./build/tests/perf_tests                      # performance tests
```

## Running

```sh
./build/pgn deter <device> <outputdir> --effector sound --minimum_detections 5
./build/pgn record motion <device> <outputdir>
```

`<device>` is a camera index (`0`), a V4L2 device (`/dev/video0`, Linux only) or a stream URL.
Run `./build/pgn --help` for all commands and options.

### Bird detection model

`deter` and `record birds` use `weights/bh_v5_320n.onnx` (YOLOv5n at 320x320, classes in
`weights/bh_v5_320n_classes.txt`); pick another with `--model`. The input size is
read from the ONNX file. On 64-bit ARM, detection runs in FP16 where the CPU and
OpenCV build support it (logged as `detector_configured ... target=cpu_fp16`);
`--fp32` turns that off.

| Model | Architecture | Input | Size | Test set mAP@0.5 | Pi 5 inference (FP32 / FP16) |
|---|---|---|---|---|---|
| `bh_v3.onnx` | YOLOv5s | 640 | 28 MB | 0.867 | ~350–400 ms / ~325 ms |
| `bh_v4_320.onnx` | YOLOv5s | 320 | 28 MB | 0.939 | ~80–93 ms / ~60–72 ms |
| `bh_v5_320n.onnx` | YOLOv5n | 320 | 7 MB | 0.944 | ~28 ms / ~24 ms |
| `bh_v5_256n.onnx` | YOLOv5n | 256 | 7 MB | 0.935 | ~18 ms / ~15 ms |

`bh_v5_320n` was trained from `yolov5n.pt` with no frozen layers (the 4x larger
`bh_v4_320` froze the first 10). On the test set it has precision 0.939 and
recall 0.903 (`bh_v4_320`: 0.916 / 0.874); for pigeons alone 0.887 / 0.908
(`bh_v4_320`: 0.857 / 0.943).

`bh_v5_256n` is the same recipe at 256x256, for slower boards such as the Pi
Zero 2 W (`--model weights/bh_v5_256n.onnx`). It is 1.6x faster than
`bh_v5_320n` and as good on pigeons (mAP@0.5 0.947, precision 0.938, recall
0.897) but misses more small birds: recall 0.879 over all classes, blue tits
0.814 (`bh_v5_320n`: 0.845).

### Cameras on Linux

Frames are 640x480 by default (`--width`, `--height`): the detector works on
320x320, so more pixels would only cost memory and CPU. V4L2 devices are asked
for that size; frames from any source that are larger are scaled down to fit,
keeping their aspect ratio. `--crop x,y,w,h` keeps only a window of each
frame (fractions of it) before that, and `--frame_width`/`--frame_height` set
the size it is scaled to (default: `--width` x `--height`). The Raspberry Pi
camera module's wide lens sees more than the balcony and its edges are dark
and tinted, so `pigeonator.sh` takes the whole field at 1296x972, keeps a 74 %
x 56 % window right of centre (`PGN_CROP`) and scales it to 640x360.
Recordings are written in the final size as H.264, which
browsers play, and uploaded to the birdhub server as they are. If the OpenCV
build cannot encode H.264 it logs `h264_unavailable` and writes MPEG-4 Part 2.

V4L2 devices accept `--width`, `--height` and `--pixel_format`
(`auto`, `mjpeg`, `yuyv`, `nv12`, `yuv420`, `rgb24`, `bgr24`). With `auto` the
best format the device offers is used; the format and size the driver actually
chose are logged as `camera_configured`. List what a device offers with
`v4l2-ctl -d /dev/video0 --list-formats-ext`.

- **USB webcam (UVC):** works directly, usually as MJPEG.
  `./build/pgn deter /dev/video0 out`
- **Raspberry Pi camera module (Bookworm):** the camera is driven by libcamera;
  its own `/dev/video*` nodes only carry raw sensor data. Run `pgn` under
  libcamera's V4L2 compatibility layer, which presents the processed camera as
  a normal V4L2 device:
  ```sh
  sudo apt install libcamera-v4l2
  libcamerify ./build/pgn deter /dev/video0 out --fps 10
  ```
  Under `libcamerify` the camera usually appears as `/dev/video0`. If `auto`
  fails, try `--pixel_format bgr24` or `--pixel_format yuv420`.

### Running on the Raspberry Pi

`pigeonator.sh` runs `deter` with the camera module, the sound effector and
uploads to the birdhub server (`start`, `stop`, `status`). `stop` lets `pgn`
finish the current recording. Settings go in `~/pigeonator/.env`, which git
ignores; at least the server login:

```sh
PGN_BH_USER=...
PGN_BH_PASSWORD=...
PGN_LATITUDE=47.50N   # your location, for the day/night switch
PGN_LONGITUDE=8.50E
```

The script's header lists the other settings. The log is `logs/pgn.log`.

To run `pgn` only by day, install [sunwait](https://github.com/risacher/sunwait)
(not packaged for Debian; build it and copy the binary to `~/.local/bin`) and
add the line from `pigeonator.crontab` with `crontab -e`. Every 5 minutes
`pigeonator.sh auto` starts `pgn` between dawn and dusk (civil twilight; change
it with `PGN_TWILIGHT`) and stops it at night.

### Health reports

With `--bh_server`, `deter` also tells the birdhub server how it and the Pi
are doing (`POST /diagnostics/`; the server's *Pi health* page shows it):
`hello` at start, a `heartbeat` every `--health_interval` seconds (default 60;
0 turns reports off) with CPU usage and temperature, load, memory, disk,
`vcgencmd get_throttled`, camera fps and detection time, `bottleneck` when
detection falls behind the camera, frames are dropped, the camera delivers
less than half the requested fps or the CPU is throttled (each at most every
10 minutes), `error` when `deter` stops on an error, and `goodbye` on a clean
stop. The device is named after the host unless `--device_name` is given.

### Live view

With `--bh_server`, `deter` also feeds the server's *Live* page, but only
while someone has it open. It keeps one request waiting at the server
(`GET /live/wait`), which answers as soon as a viewer opens the page. Then pgn
uploads the newest frame as a JPEG (`POST /live/frame`) `--live_fps` times a
second (default 2; 0 turns the live view off), together with the boxes of the
birds the detector has confirmed. Each reply says whether anyone is still
watching; when nobody is, pgn goes back to waiting. Nothing is encoded or sent
while nobody watches. In `pigeonator.sh` the rate is `PGN_LIVE_FPS`.

### Review mode

Normally `deter` only records when a bird is confirmed, so the server sees
what the detector flagged but never what it missed. With `--review`
(`PGN_REVIEW=1` in `pigeonator.sh`) it also records motion the detector found
no confirmed bird in, so videos can be labelled on the server's *Review* page
and true/false positives and negatives counted. Deterrence works as usual.

- A motion-only recording lasts while motion goes on, at most
  `--review_max_seconds` (default 60); motion is then ignored for half as long.
  Detections still start recordings at any time.
- Each upload carries `review_meta`, a JSON summary of what the system decided:
  `trigger` (`motion` or `detection`), `predicted_positive` (a track of a
  `--target_classes` class reached `--minimum_detections`: the sound decision,
  whatever the effector's cooldown did), `predicted_class`, the confirmed
  `tracks`, `longest_tracks` per class (also those that never reached
  consensus) and `longest_target_track`, `effector_actions`, `frames`,
  `truncated`, and the model, version, device and `minimum_detections`.

A track only reaches consensus if the bird stays roughly in place: the tracker
links a detection to a track when the boxes overlap (IoU > 0.3) and the centre
moved at most 100 px. A bird flying through starts new short tracks, which is
why the sound needs a bird that sits or walks; `longest_target_track` shows
whether a missed bird was not seen at all or not long enough.

## Training the detection model

The models recognise blue tits, crows, pigeons and sparrows. The training data is
on Roboflow: https://universe.roboflow.com/michael-mitter-6ffsp/pigeonator

The model is trained with the `yolov5` submodule on a Roboflow export in the
"YOLOv5 PyTorch" format, unpacked to `train_model/dataset_v9/` (not in git;
set `path:` in its `data.yaml` to that folder). `train_model/run_yolov5.py` runs
the June 2024 yolov5 scripts with current NumPy and PyTorch, including on Apple
GPUs (`--device mps`):

```sh
git submodule update --init yolov5
python3 -m venv env && env/bin/pip install -r yolov5/requirements.txt "setuptools<81" onnxscript onnxruntime
cd train_model
../env/bin/python run_yolov5.py train.py --data dataset_v9/data.yaml --weights yolov5n.pt \
    --img 320 --epochs 150 --batch 32 --device mps --cache ram --name v9_320n_unfrozen
../env/bin/python run_yolov5.py export.py --weights ../yolov5/runs/train/v9_320n_unfrozen/weights/best.pt \
    --imgsz 320 --include onnx
../env/bin/python run_yolov5.py val.py --weights ../yolov5/runs/train/v9_320n_unfrozen/weights/best.onnx \
    --img 320 --data dataset_v9/data.yaml --task test
```

The exporter may write the weights to a separate `best.onnx.data`; OpenCV needs
a single file:

```sh
../env/bin/python -c "import onnx; onnx.save(onnx.load('best.onnx'), 'model.onnx', save_as_external_data=False)"
```
