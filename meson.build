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

vulkan_full = dependency('vulkan')
vulkan_headers = vulkan_full.partial_dependency(compile_args : true, includes : true)

if not cxx.has_header('vma/vk_mem_alloc.h', dependencies : vulkan_headers)
  error('vma/vk_mem_alloc.h not found -- install the Vulkan Memory Allocator package')
endif

volk_lib = static_library('volk',
  'third_party/volk/volk.c',
  include_directories : include_directories('third_party/volk'),
  c_args : ['-DVK_USE_PLATFORM_WIN32_KHR'],
  dependencies : vulkan_headers,
  pic : true)

volk_dep = declare_dependency(
  link_with : volk_lib,
  include_directories : include_directories('third_party/volk'),
  compile_args : ['-DVK_USE_PLATFORM_WIN32_KHR'],
  dependencies : vulkan_headers)

glslc = find_program('glslc', required : true)
python = find_program('python3', 'python', required : true)
embed_spv = files('tools/embed_spv.py')

shader_args = ['--target-env=vulkan1.3', '-O']
shader_inc  = ['-I', meson.current_source_dir() / 'shaders']

nlm_shaders = ['pack', 'distance', 'hblur', 'vblur', 'accum', 'finish', 'unpack']
shader_common = files('shaders/common.glsl')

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

vma_lib = static_library('luftvk_vma',
  'src/vma_impl.cpp',
  dependencies : [volk_dep],
  cpp_args : ['-Wno-unused-variable', '-Wno-unused-parameter',
              '-Wno-missing-field-initializers', '-Wno-nullability-completeness'],
  pic : true)

vma_dep = declare_dependency(
  link_with : vma_lib,
  dependencies : [volk_dep])

static_runtime_args = [
  '-static-libgcc',
  '-static-libstdc++',
  '-Wl,-Bstatic,--whole-archive',
  '-lwinpthread',
  '-Wl,--no-whole-archive',
]

fs = import('fs')

vs3_candidates = [
  get_option('vs3_include'),
  'C:/Program Files (x86)/VapourSynth/sdk/include/vapoursynth',
  'C:/Program Files/VapourSynth/sdk/include/vapoursynth',
  '/mingw64/include/vapoursynth',
  '/clangarm64/include/vapoursynth',
]
vs4_candidates = [
  get_option('vs4_include'),
  'C:/Program Files/VapourSynth/sdk/include/vapoursynth',
  '/mingw64/include/vapoursynth',
  '/clangarm64/include/vapoursynth',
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

vs_inc = include_directories(vs3_dir, vs4_dir, is_system : true)

luftvk_engine = static_library('luftvk_engine',
  'src/luftvk_core.cpp',
  'src/vk_context.cpp',
  'src/vk_pipeline.cpp',
  'src/nlm_engine.cpp',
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
  include_directories : [vs_inc],
  dependencies : [engine_dep],
  name_prefix : '',
  gnu_symbol_visibility : 'hidden',
  link_args : static_runtime_args,
  install : false)

summary({
  'vulkan headers' : vulkan_full.version(),
  'glslc'          : glslc.full_path(),
  'python'         : python.full_path(),
  'API3 headers'   : vs3_dir,
  'API4 headers'   : vs4_dir,
}, section : 'LuftVK')
