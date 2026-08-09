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


## Performance

Measured end-to-end through `vspipe` (VapourSynth R78) on deterministic input, release builds, 120 frames, median of three runs. Common workload unless noted: **1920×1080 YUV444P8, `d=1, a=2, s=4, h=25`, `channels="YUV"`**.

| GPU | LuftVK | ms/frame | KNLMeansCL |
|-----|-------:|---------:|------------|
| NVIDIA RTX 4060 | 31.09 fps | 32.2 | 32.63 fps |
| Qualcomm Adreno X1-85 (Snapdragon X Elite) | 5.71 fps | ~175 | does not run |
| PowerVR B-Series BXT-32-1024 MC1 | 2.17 fps | ~461 | not tested |


## Tips

VapourSynth ships the API3 and API4 headers side by side in its `include/` directory, so `-Dvs3_include` and `-Dvs4_include` may point at the same path. Both options may be omitted entirely when VapourSynth's `vapoursynth.pc` is installed, since the build then reads the header directory from pkg-config.