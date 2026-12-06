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
