#include <volk.h>

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#if defined(LUFTVK_VMA_SUBDIR)
#  include <vma/vk_mem_alloc.h>
#else
#  include <vk_mem_alloc.h>
#endif
