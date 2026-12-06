# Pigeonator

WIP -> porting to C++.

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

The first `conan install` builds OpenCV and its codecs from source and takes a while.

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

### Cameras on Linux

V4L2 devices accept `--width`, `--height` and `--pixel_format`
(`auto`, `mjpeg`, `yuyv`, `nv12`, `yuv420`, `rgb24`, `bgr24`). With `auto` the
best format the device offers is used; the format and size the driver actually
chose are logged as `camera_configured`. List what a device offers with
`v4l2-ctl -d /dev/video0 --list-formats-ext`.

- **USB webcam (UVC):** works directly, usually as MJPEG.
  `./build/pgn deter /dev/video0 out --width 1280 --height 720`
- **Raspberry Pi camera module (Bookworm):** the camera is driven by libcamera;
  its own `/dev/video*` nodes only carry raw sensor data. Run `pgn` under
  libcamera's V4L2 compatibility layer, which presents the processed camera as
  a normal V4L2 device:
  ```sh
  sudo apt install libcamera-v4l2
  libcamerify ./build/pgn deter /dev/video0 out --width 1280 --height 720 --fps 10
  ```
  Under `libcamerify` the camera usually appears as `/dev/video0`. If `auto`
  fails, try `--pixel_format bgr24` or `--pixel_format yuv420`.
