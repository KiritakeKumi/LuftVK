project('luftvk', 'c', 'cpp',
  version : '0.1.0',
  license : 'GPL-3.0-or-later',
  default_options : [
    'c_std=c11',
    'cpp_std=c++17',
    'warning_level=2',
    'buildtype=debugoptimized',
    'b_ndebug=if-release',
  ])

cxx = meson.get_compiler('cpp')
host_system = host_machine.system()
is_windows  = host_system == 'windows'

vulkan_full = dependency('vulkan')
vulkan_headers = vulkan_full.partial_dependency(compile_args : true, includes : true)

# VMA is packaged as <vma/vk_mem_alloc.h> by MSYS2 and as <vk_mem_alloc.h> by
# Debian/Ubuntu. Probe both and let the sources pick via LUFTVK_VMA_SUBDIR.
vma_args = []
vma_layout = 'vk_mem_alloc.h'
if cxx.has_header('vma/vk_mem_alloc.h', dependencies : vulkan_headers)
  vma_args += '-DLUFTVK_VMA_SUBDIR=1'
  vma_layout = 'vma/vk_mem_alloc.h'
elif not cxx.has_header('vk_mem_alloc.h', dependencies : vulkan_headers)
  error('vk_mem_alloc.h not found -- install the Vulkan Memory Allocator package')
endif

# LuftVK is compute-only and never creates a surface, but volk still gates its
# platform loader block behind these defines.
volk_args = []
if is_windows
  volk_args += '-DVK_USE_PLATFORM_WIN32_KHR'
endif

volk_lib = static_library('volk',
  'third_party/volk/volk.c',
  include_directories : include_directories('third_party/volk'),
  c_args : volk_args,
  dependencies : vulkan_headers,
  pic : true)

volk_dep = declare_dependency(
  link_with : volk_lib,
  include_directories : include_directories('third_party/volk'),
  compile_args : volk_args + vma_args,
  dependencies : vulkan_headers)

glslc = find_program('glslc', required : true)
python = find_program('python3', 'python', required : true)
embed_spv = files('tools/embed_spv.py')

shader_args = ['--target-env=vulkan1.3', '-O']
shader_inc  = ['-I', meson.current_source_dir() / 'shaders']

nlm_shaders = ['pack', 'distance', 'hblur', 'vblur', 'accum', 'finish', 'unpack',
               'tile', 'bwdif',
               'pnlm_load', 'pnlm_group', 'pnlm_merge',
               'motion_down', 'motion_search', 'motion_refine']
shader_common = files('shaders/common.glsl', 'shaders/bwdif_kernel.glsl',
                      'shaders/pnlm_common.glsl')

nlm_spv_headers = []
foreach name : nlm_shaders
  spv = custom_target(name + '.spv',
    input : 'shaders' / (name + '.comp'),
    output : name + '.spv',
    depend_files : shader_common,
    command : [glslc, shader_args, shader_inc, '@INPUT@', '-o', '@OUTPUT@'])

  nlm_spv_headers += custom_target(name + '_spv.h',
    input : spv,
    output : name + '_spv.h',
    command : [python, embed_spv, '@INPUT@', '@OUTPUT@', name + '_spv'])
endforeach

# -Wno-nullability-completeness is Clang-only; drop whatever the compiler in use
# does not recognise so the VMA translation unit stays quiet on both toolchains.
vma_warning_args = cxx.get_supported_arguments([
  '-Wno-unused-variable',
  '-Wno-unused-parameter',
  '-Wno-missing-field-initializers',
  '-Wno-nullability-completeness',
])

vma_lib = static_library('luftvk_vma',
  'src/vma_impl.cpp',
  dependencies : [volk_dep],
  cpp_args : vma_warning_args,
  pic : true)

vma_dep = declare_dependency(
  link_with : vma_lib,
  dependencies : [volk_dep])

if is_windows
  # Fold libgcc/libstdc++/winpthread into the DLL so the plugin does not depend
  # on the MSYS2 bin directory being on PATH.
  static_runtime_args = [
    '-static-libgcc',
    '-static-libstdc++',
    '-Wl,-Bstatic,--whole-archive',
    '-lwinpthread',
    '-Wl,--no-whole-archive',
  ]
else
  # Nothing is linked at load time except libc/libm -- the Vulkan loader is
  # opened by volk at runtime -- so --no-undefined is a cheap correctness check.
  static_runtime_args = [
    '-Wl,--no-undefined',
    '-Wl,-z,relro',
    '-Wl,-z,now',
  ]
endif

fs = import('fs')

# VapourSynth's pkg-config file points at a single directory holding both the
# API3 and API4 headers, so it covers vs3 and vs4 at once. Prefer it: hardcoding
# the MSYS2 prefixes cannot work, because MSYS2 ships a native Windows meson
# that has no way to resolve the shell's /mingw64-style POSIX paths.
vs_pkg_inc = ''
vs_pkg = dependency('vapoursynth', required : false)
if vs_pkg.found()
  vs_pkg_inc = vs_pkg.get_variable(pkgconfig : 'includedir', default_value : '')
endif

vs3_candidates = [
  get_option('vs3_include'),
  vs_pkg_inc,
  'C:/Program Files (x86)/VapourSynth/sdk/include/vapoursynth',
  'C:/Program Files/VapourSynth/sdk/include/vapoursynth',
  '/usr/include/vapoursynth',
  '/usr/local/include/vapoursynth',
]
vs4_candidates = [
  get_option('vs4_include'),
  vs_pkg_inc,
  'C:/Program Files/VapourSynth/sdk/include/vapoursynth',
  '/usr/include/vapoursynth',
  '/usr/local/include/vapoursynth',
]

vs3_dir = ''
foreach c : vs3_candidates
  if vs3_dir == '' and c != '' and fs.exists(c / 'VapourSynth.h')
    vs3_dir = c
  endif
endforeach
vs4_dir = ''
foreach c : vs4_candidates
  if vs4_dir == '' and c != '' and fs.exists(c / 'VapourSynth4.h')
    vs4_dir = c
  endif
endforeach

if vs3_dir == ''
  error('VapourSynth.h (API3) not found -- pass -Dvs3_include=<dir>')
endif
if vs4_dir == ''
  error('VapourSynth4.h (API4) not found -- pass -Dvs4_include=<dir>')
endif

# include_directories() rejects an absolute path that lands inside the source
# tree, which is exactly where a VapourSynth checkout sits in CI. Passing
# -isystem directly is layout-agnostic and still silences warnings from those
# headers, which is all is_system bought us.
vs_inc_args = ['-isystem', vs3_dir]
if vs4_dir != vs3_dir
  vs_inc_args += ['-isystem', vs4_dir]
endif

luftvk_engine = static_library('luftvk_engine',
  'src/luftvk_core.cpp',
  'src/vk_context.cpp',
  'src/vk_pipeline.cpp',
  'src/nlm_engine.cpp',
  'src/deint_engine.cpp',
  'src/comb_detect.cpp',
  'src/pnlm_engine.cpp',
  nlm_spv_headers,
  include_directories : include_directories('src'),
  dependencies : [vma_dep],
  pic : true)

engine_dep = declare_dependency(
  link_with : luftvk_engine,
  include_directories : include_directories('src'),
  dependencies : [vma_dep])

luftvk = shared_library('LuftVK',
  'src/vs_api3.cpp',
  'src/vs_api4.cpp',
  'src/vs_deint4.cpp',
  'src/vs_pnlm4.cpp',
  cpp_args : vs_inc_args,
  dependencies : [engine_dep],
  name_prefix : '',
  gnu_symbol_visibility : 'hidden',
  link_args : static_runtime_args,
  install : false)

if get_option('tools')
  executable('nlm_bench', 'tools/nlm_bench.cpp',
    dependencies : [engine_dep],
    link_args : is_windows ? static_runtime_args : [])
endif

summary({
  'host system'    : host_system,
  'vulkan headers' : vulkan_full.version(),
  'vma header'     : vma_layout,
  'glslc'          : glslc.full_path(),
  'python'         : python.full_path(),
  'API3 headers'   : vs3_dir,
  'API4 headers'   : vs4_dir,
}, section : 'LuftVK')
