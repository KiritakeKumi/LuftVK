# LuftVK

As KNLMeansCL has long been unmaintained and suffers from numerous issues on platforms other than NVIDIA GPUs, this project was created.

The underlying logic is essentially the same, though specific implementations differ.

This program was developed targeting the following graphics processors:

1. NVIDIA RTX 4060
2. Qualcomm Adreno X1-85
3. PowerVR B-Series BXT-32-1024 MC1
(Minimum driver version: later than IMG DDK 1.19; recommended driver version: IMG DDK 24.2 RTM2 or later; issues reported on drivers older than IMG DDK 1.19 will not be accepted.)

The minimum Vulkan API version requirement is Vulkan 1.3

## Build

### Requirements

- Meson
- Ninja
- Python 3
- A C/C++ compiler with C++17 support
- Vulkan headers and loader development files
- Vulkan Memory Allocator
- `glslc`
- VapourSynth API 3 and API 4 headers

The Vulkan loader is loaded dynamically at runtime. The build links only against the Vulkan headers.

### Windows x86_64 with MSYS2 MinGW64

Install the build dependencies:

```sh
pacman -S --needed \
  mingw-w64-x86_64-vulkan-devel \
  mingw-w64-x86_64-vulkan-memory-allocator \
  mingw-w64-x86_64-shaderc \
  mingw-w64-x86_64-vapoursynth
```

Configure and build from an MSYS2 MinGW64 shell:

```sh
meson setup build . --buildtype=release
ninja -C build
```

The resulting plugin is `build/LuftVK.dll`.

### Windows ARM64 with MSYS2 ClangARM64

Install the build dependencies:

```sh
pacman -S --needed \
  mingw-w64-clang-aarch64-vulkan-devel \
  mingw-w64-clang-aarch64-vulkan-memory-allocator \
  mingw-w64-clang-aarch64-shaderc \
  mingw-w64-clang-aarch64-vapoursynth
```

Configure and build from an MSYS2 ClangARM64 shell:

```sh
meson setup build . --buildtype=release
ninja -C build
```

The resulting plugin is `build/LuftVK.dll`.

### Linux x86_64 / ARM64 (Debian, Ubuntu 24.04 or later)

Install the required packages:

```sh
sudo apt install -y \
  build-essential meson ninja-build pkg-config python3 \
  libvulkan-dev libvulkan-memory-allocator-dev glslc
```

Configure and build:

```sh
git clone --depth 1 --branch R78 https://github.com/vapoursynth/vapoursynth.git
meson setup build . --buildtype=release \
  -Dvs3_include="$PWD/vapoursynth/include" \
  -Dvs4_include="$PWD/vapoursynth/include"
ninja -C build
```

Ubuntu does not package VapourSynth, hence the source checkout above. When VapourSynth is instead installed from source, its `vapoursynth.pc` lands under `/usr/local` and both options may be omitted.

The resulting plugin is `build/LuftVK.so`.

## Use

core.luftvk.LuftVK(src16, d=2, a=2, s=1, channels="Y",  h=0.6, device_type="GPU")

core.luftvk.LuftVK(src16, d=1, a=1, s=1, channels="UV", h=0.4, device_type="GPU")

### PNLM

core.luftvk.PNLM(clip, d=2, a=2, sigma=3.0, mc=1, channels="auto", device_id=0, info=0)

NLMeans on overlapping 6×6 patches, with a search in the neighbouring frames that follows the motion. It keeps more detail than `LuftVK` and is several times faster. Accepts 8 to 16 bit integer, half and single precision clips.

- `d`: frames used on either side, 0 to 7. 0 denoises every frame on its own.
- `a`: search radius within a frame, 1 to 8.
- `sigma`: standard deviation of the noise, on a scale of 0 to 255 for every format. Set it to the noise that is there; up to 1.2 times that for a smoother picture.
- `mc`: 1 to follow motion, 0 to search the same place in every frame. 0 is faster and as good for still pictures.
- `channels`: as for `LuftVK`. For 4:2:0 clips run it twice, with "Y" and "UV".

Slow fades that stay below the noise are averaged over the neighbouring frames; use a smaller `d` there. The function needs VapourSynth API 4.

### Deinterlacing

core.luftvk.Deinterlace(clip, order=-1, rate=1, detect=1, device_id=0)

BWDIF as a compute shader. Integer clips give the same output as the CPU filter of FFmpeg's master branch. Deinterlace before denoising.

- `order`: field order, 1 for top field first, 0 for bottom field first, -1 to find out from the pictures. Where they leave it open, `_FieldBased` decides.
- `rate`: 1 for one frame per frame, 2 for one frame per field.
- `detect`: 1 to deinterlace only the frames found to be interlaced and pass the others through untouched, 0 to deinterlace every frame.

Output frames carry `LuftVK_Deinterlaced` and, when that is 1, `LuftVK_TopFieldFirst`.

Telecined film is better served by field matching and decimation (IVTC), which this filter does not do. Combing buried in very strong noise is not detected; use `detect=0` for such clips. The function needs VapourSynth API 4.


## Performance

Measured end-to-end through `vspipe` (VapourSynth R78) on deterministic input, release builds, 120 frames, median of three runs. Common workload unless noted: **1920×1080 YUV444P8, `d=1, a=2, s=4, h=25`, `channels="YUV"`**.

| GPU | LuftVK | ms/frame | KNLMeansCL |
|-----|-------:|---------:|------------|
| NVIDIA RTX 4060 | 31.09 fps | 32.2 | 32.63 fps |
| Qualcomm Adreno X1-85 (Snapdragon X Elite) | 23.2 fps | ~43 | does not run |
| Moore Threads MTT S30 (PowerVR BXT-32-1024 MC2, PCIe x1) | 8.8 fps | ~114 | not tested |
| PowerVR B-Series BXT-32-1024 MC1 | 2.17 fps | ~461 | not tested |

The Adreno and S30 rows are for the fused pass (`shaders/tile.comp`), the others from before it; the same two GPUs did 6.2 and 1.06 fps without it. The Adreno row was taken through VapourSynth's Python API, the S30 row with `nlm_bench`, the engine alone.

`nlm_bench` needs no VapourSynth: build it with `-Dtools=true`, or with `tools/build_bench.sh` where Meson and glslc are missing. `nlm_bench ref=1` compares the fused pass with the separate passes, which give the same output. Setting `ocl_x`, `ocl_y` and `ocl_r` selects the separate passes.

PNLM at 1920×1080 8 bit, frames per second. The Adreno rows were taken through VapourSynth's Python API; the S30 rows are the engine alone, 4:2:0 computed from separate runs for luma and chroma.

| GPU | Clip | `d=1, mc=0` | `d=1` | `d=2, mc=0` | `d=2` |
|-----|------|---:|---:|---:|---:|
| Qualcomm Adreno X1-85 | Gray | 142 | 103 | 110 | 69 |
| | 4:2:0 | 106 | 76 | 86 | 52 |
| | 4:4:4 | 60 | 43 | 50 | 36 |
| Moore Threads MTT S30 | Gray | 29.9 | 24.2 | 25.7 | 18.2 |
| | 4:2:0 | 20.2 | 16.6 | 17.4 | 12.7 |
| | 4:4:4 | 10.9 | 9.5 | 9.4 | 7.7 |


## Tips

VapourSynth ships the API3 and API4 headers side by side in its `include/` directory, so `-Dvs3_include` and `-Dvs4_include` may point at the same path. Both options may be omitted entirely when VapourSynth's `vapoursynth.pc` is installed, since the build then reads the header directory from pkg-config.