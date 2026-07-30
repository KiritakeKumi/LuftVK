# LuftVK

As KNLMeansCL has long been unmaintained and suffers from numerous issues on platforms other than NVIDIA GPUs, this project was created.

The underlying logic is essentially the same, though specific implementations differ.

This program was developed targeting the following graphics processors:

1. NVIDIA RTX 4060
2. Qualcomm Adreno X1-85
3. PowerVR B-Series BXT-32-1024 MC1
(Minimum driver version: later than IMG DDK 1.19; recommended driver version: IMG DDK 24.2 RTM2 or later; issues reported on drivers older than IMG DDK 1.19 will not be accepted.)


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

Install the required Vulkan packages:

```sh
pacman -S --needed \
  mingw-w64-x86_64-vulkan-devel \
  mingw-w64-x86_64-vulkan-memory-allocator \
  mingw-w64-x86_64-shaderc
```

Configure and build from an MSYS2 MinGW64 shell:

```sh
meson setup build . --buildtype=release \
  -Dvs3_include=/path/to/vapoursynth-api3/include \
  -Dvs4_include=/path/to/vapoursynth-api4/include
ninja -C build
```

The resulting plugin is `build/LuftVK.dll`.

### Windows ARM64 with MSYS2 ClangARM64

Install the required Vulkan packages:

```sh
pacman -S --needed \
  mingw-w64-clang-aarch64-vulkan-devel \
  mingw-w64-clang-aarch64-vulkan-memory-allocator \
  mingw-w64-clang-aarch64-shaderc
```

Configure and build from an MSYS2 ClangARM64 shell:

```sh
meson setup build . --buildtype=release \
  -Dvs3_include=/clangarm64/include/vapoursynth \
  -Dvs4_include=/clangarm64/include/vapoursynth
ninja -C build
```

The resulting plugin is `build/LuftVK.dll`.


## Use

core.luftvk.LuftVK(src16, d=2, a=2, s=1, channels="Y",  h=0.6, device_type="GPU")

core.luftvk.LuftVK(src16, d=1, a=1, s=1, channels="UV", h=0.4, device_type="GPU")