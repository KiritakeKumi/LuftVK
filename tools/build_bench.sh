#!/bin/sh
# Builds nlm_bench with nothing but a C++ compiler, for machines that lack
# Meson and glslc.
#
#   tools/build_bench.sh <dir with *_spv.h> <dir with vk_mem_alloc.h> <output dir>
#
# The headers come out of any Meson build directory; they do not depend on the
# machine. Running it again only relinks what changed.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
spv=$(cd "$1" && pwd); vma=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
flags="-O2 -std=c++17 -I$root/src -I$root/third_party/volk -I$spv -I$vma"

[ -f "$out/volk.o" ] || ${CC:-cc} -O2 -I"$root/third_party/volk" -c "$root/third_party/volk/volk.c" -o "$out/volk.o"
[ -f "$out/vma.o" ] || ${CXX:-c++} $flags -w -c "$root/src/vma_impl.cpp" -o "$out/vma.o"
for f in src/luftvk_core src/vk_context src/vk_pipeline src/nlm_engine tools/nlm_bench; do
    ${CXX:-c++} $flags -c "$root/$f.cpp" -o "$out/$(basename $f).o" &
done
wait
${CXX:-c++} "$out"/luftvk_core.o "$out"/vk_context.o "$out"/vk_pipeline.o "$out"/nlm_engine.o \
    "$out"/nlm_bench.o "$out"/volk.o "$out"/vma.o -ldl -lpthread -o "$out/nlm_bench"
