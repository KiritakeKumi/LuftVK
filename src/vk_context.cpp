#include "vk_context.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace luftvk {
namespace {

std::once_flag g_volkOnce;
bool           g_volkOk = false;

std::once_flag g_instanceOnce;
VkInstance     g_instance   = VK_NULL_HANDLE;
bool           g_validation = false;

bool wantValidation()
{
    const char *e = std::getenv("LUFTVK_VALIDATION");
    return e && e[0] && e[0] != '0';
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *)
{
    const char *level = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR"
                      : (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) ? "WARNING"
                      : nullptr;
    if (!level)
        return VK_FALSE;
    std::fprintf(stderr, "[luftvk/validation/%s] %s\n", level,
                 data->pMessage ? data->pMessage : "(null)");
    std::fflush(stderr);
    return VK_FALSE;
}

std::string driverVersionString(uint32_t vendorID, uint32_t v)
{
    char buf[64];
    if (vendorID == 0x10de) {

        std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u",
                      (v >> 22) & 0x3ff, (v >> 14) & 0x0ff, (v >> 6) & 0x0ff, v & 0x03f);
    } else {
        std::snprintf(buf, sizeof(buf), "%u.%u.%u",
                      VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    }
    return buf;
}

struct BlacklistEntry {
    uint32_t vendorId;
    uint32_t driverVersionMin;
    uint32_t driverVersionMax;
    const char *reason;
};
const BlacklistEntry kBlacklist[] = {

};

const char *blacklistReason(uint32_t vendorId, uint32_t driverVersion)
{
    for (const auto &e : kBlacklist)
        if (e.vendorId == vendorId &&
            driverVersion >= e.driverVersionMin && driverVersion <= e.driverVersionMax)
            return e.reason;
    return nullptr;
}

bool ensureInstance(std::string &err)
{
    std::call_once(g_volkOnce, [] { g_volkOk = (volkInitialize() == VK_SUCCESS); });
    if (!g_volkOk) {

        err = "no Vulkan loader on this system (vulkan-1.dll not found)";
        return false;
    }

    std::call_once(g_instanceOnce, [] {
        const bool want = wantValidation();

        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> layers(layerCount);
        if (layerCount)
            vkEnumerateInstanceLayerProperties(&layerCount, layers.data());
        bool haveValidation = false;
        for (const auto &l : layers)
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
                haveValidation = true;

        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        if (extCount)
            vkEnumerateInstanceExtensionProperties(nullptr, &extCount, exts.data());
        bool haveDebugUtils = false;
        for (const auto &e : exts)
            if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0)
                haveDebugUtils = true;

        bool haveValidationFeatures = false;
        if (haveValidation) {
            uint32_t validationExtCount = 0;
            vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation",
                                                   &validationExtCount, nullptr);
            std::vector<VkExtensionProperties> validationExts(validationExtCount);
            if (validationExtCount)
                vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation",
                                                       &validationExtCount, validationExts.data());
            for (const auto &e : validationExts)
                if (std::strcmp(e.extensionName, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) == 0)
                    haveValidationFeatures = true;
        }

        std::vector<const char *> enabledLayers;
        std::vector<const char *> enabledExts;
        if (want && haveValidation) {
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
            g_validation = true;
            if (haveDebugUtils)
                enabledExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (haveValidationFeatures)
                enabledExts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        } else if (want && !haveValidation) {
            std::fprintf(stderr, "[luftvk] LUFTVK_VALIDATION=1 but VK_LAYER_KHRONOS_validation "
                                 "not found -- set VK_LAYER_PATH (e.g. C:\\msys64\\mingw64\\bin)\n");
        }

        VkApplicationInfo app{};
        app.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "LuftVK";
        app.pEngineName      = "LuftVK";
        app.apiVersion       = VK_API_VERSION_1_3;

        VkDebugUtilsMessengerCreateInfoEXT dbgCI{};
        dbgCI.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dbgCI.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbgCI.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbgCI.pfnUserCallback = debugCallback;

        VkInstanceCreateInfo ci{};
        ci.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo        = &app;
        ci.enabledLayerCount       = (uint32_t)enabledLayers.size();
        ci.ppEnabledLayerNames     = enabledLayers.data();
        ci.enabledExtensionCount   = (uint32_t)enabledExts.size();
        ci.ppEnabledExtensionNames = enabledExts.data();
        VkValidationFeatureEnableEXT syncValidation =
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
        VkValidationFeaturesEXT validationFeatures{};
        validationFeatures.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
        validationFeatures.enabledValidationFeatureCount = 1;
        validationFeatures.pEnabledValidationFeatures = &syncValidation;
        if (g_validation && haveValidationFeatures) {
            validationFeatures.pNext = (g_validation && haveDebugUtils) ? &dbgCI : nullptr;
            ci.pNext = &validationFeatures;
            std::fprintf(stderr, "[luftvk] synchronization validation enabled\n");
        } else if (g_validation && haveDebugUtils) {
            ci.pNext = &dbgCI;
            std::fprintf(stderr, "[luftvk] synchronization validation unavailable; basic validation only\n");
        }

        if (vkCreateInstance(&ci, nullptr, &g_instance) != VK_SUCCESS) {
            g_instance = VK_NULL_HANDLE;
            return;
        }
        volkLoadInstanceOnly(g_instance);

        if (g_validation && haveDebugUtils) {
            VkDebugUtilsMessengerEXT m = VK_NULL_HANDLE;
            vkCreateDebugUtilsMessengerEXT(g_instance, &dbgCI, nullptr, &m);

        }
    });

    if (g_instance == VK_NULL_HANDLE) {
        err = "vkCreateInstance failed (driver present but instance creation refused)";
        return false;
    }
    return true;
}

}

std::unique_ptr<VkContext> VkContext::create(int deviceId, const std::string &deviceTypeHint,
                                             std::string &err)
{

    if (!ensureInstance(err))
        return nullptr;

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(g_instance, &devCount, nullptr);
    if (!devCount) {
        err = "no Vulkan physical device found";
        return nullptr;
    }
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(g_instance, &devCount, devs.data());

    const bool preferCpu = (deviceTypeHint == "CPU");

    VkPhysicalDevice picked      = VK_NULL_HANDLE;
    uint32_t         pickedQueue = 0;
    VkQueueFamilyProperties pickedQueueProps{};
    int              pickedIndex = -1;
    int              pickedScore = -1;
    std::string      rejectNotes;

    for (uint32_t i = 0; i < devCount; ++i) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(devs[i], &props);

        auto reject = [&](const char *why) {
            rejectNotes += "\n  device[" + std::to_string(i) + "] " + props.deviceName + ": " + why;
        };

        if (props.apiVersion < VK_API_VERSION_1_3) { reject("apiVersion < 1.3"); continue; }

        if (const char *why = blacklistReason(props.vendorID, props.driverVersion)) {
            reject(why);
            continue;
        }

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, qs.data());
        uint32_t computeFamily = UINT32_MAX;
        for (uint32_t q = 0; q < qCount; ++q)
            if (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { computeFamily = q; break; }
        if (computeFamily == UINT32_MAX) { reject("no compute-capable queue family"); continue; }

        int score;
        switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   score = preferCpu ? 1 : 3; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score = preferCpu ? 1 : 2; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    score = preferCpu ? 4 : 1; break;
            default:                                     score = 1; break;
        }

        if (deviceId >= 0) {
            if ((int)i != deviceId) continue;
            score = 1000;
        }

        if (score > pickedScore) {
            pickedScore = score;
            picked      = devs[i];
            pickedQueue = computeFamily;
            pickedQueueProps = qs[computeFamily];
            pickedIndex = (int)i;
        }
    }

    if (picked == VK_NULL_HANDLE) {
        if (deviceId >= 0)
            err = "device_id " + std::to_string(deviceId) +
                  " is not a usable Vulkan 1.3 compute device (" +
                  std::to_string(devCount) + " device(s) present)" + rejectNotes;
        else
            err = "no usable device (need Vulkan 1.3 + compute queue)" + rejectNotes;
        return nullptr;
    }

    std::unique_ptr<VkContext> ctx(new VkContext());
    ctx->physical      = picked;
    ctx->queueFamily   = pickedQueue;
    ctx->physicalIndex = pickedIndex;

    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    subgroup.pNext = &driver;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(picked, &props2);

    DeviceCaps &c = ctx->caps;
    std::memcpy(c.deviceName, props2.properties.deviceName, sizeof(c.deviceName));
    c.vendorId      = props2.properties.vendorID;
    c.deviceId      = props2.properties.deviceID;
    c.driverVersion = props2.properties.driverVersion;
    c.apiVersion    = props2.properties.apiVersion;
    c.driverId      = driver.driverID;
    c.deviceType    = props2.properties.deviceType;
    c.driverVersionStr = driverVersionString(c.vendorId, c.driverVersion);

    const VkPhysicalDeviceLimits &lim = props2.properties.limits;
    c.maxComputeSharedMemorySize     = lim.maxComputeSharedMemorySize;
    c.maxComputeWorkGroupInvocations = lim.maxComputeWorkGroupInvocations;
    c.maxComputeWorkGroupSize[0]     = lim.maxComputeWorkGroupSize[0];
    c.maxComputeWorkGroupSize[1]     = lim.maxComputeWorkGroupSize[1];
    c.maxComputeWorkGroupSize[2]     = lim.maxComputeWorkGroupSize[2];
    c.maxStorageBufferRange          = lim.maxStorageBufferRange;
    c.maxPerStageStorageBuffers      = lim.maxPerStageDescriptorStorageBuffers;
    c.minStorageBufferOffsetAlignment = lim.minStorageBufferOffsetAlignment;
    c.subgroupSize                   = subgroup.subgroupSize ? subgroup.subgroupSize : 32;
    // Imagination's driver reports 1 for some Rogue GPUs, which are 32 wide.
    if (c.isPowerVR() && c.subgroupSize < 32)
        c.subgroupSize = 32;
    c.timestampPeriod                = lim.timestampPeriod;
    c.timestampComputeAndGraphics    = lim.timestampComputeAndGraphics == VK_TRUE;
    c.timestampValidBits             = pickedQueueProps.timestampValidBits;

    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(picked, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = mem.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            c.unifiedMemory = true;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qCI{};
    qCI.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qCI.queueFamilyIndex = pickedQueue;
    qCI.queueCount       = 1;
    qCI.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.synchronization2 = VK_TRUE;
    f13.maintenance4     = VK_TRUE;

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.scalarBlockLayout = VK_TRUE;
    f12.pNext             = &f13;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f12;

    f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;

    VkDeviceCreateInfo devCI{};
    devCI.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devCI.pNext                = &f2;
    devCI.queueCreateInfoCount = 1;
    devCI.pQueueCreateInfos    = &qCI;

    if (vkCreateDevice(picked, &devCI, nullptr, &ctx->device) != VK_SUCCESS) {
        err = std::string("vkCreateDevice failed on '") + c.deviceName + "'";
        return nullptr;
    }
    volkLoadDeviceTable(&ctx->vk, ctx->device);
    ctx->vk.vkGetDeviceQueue(ctx->device, pickedQueue, 0, &ctx->queue);

    VmaVulkanFunctions fns{};
    fns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;

    fns.vkGetDeviceProcAddr   = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo aci{};
    aci.vulkanApiVersion = VK_API_VERSION_1_3;
    aci.physicalDevice   = picked;
    aci.device           = ctx->device;
    aci.instance         = g_instance;
    aci.pVulkanFunctions = &fns;
    if (vmaCreateAllocator(&aci, &ctx->allocator) != VK_SUCCESS) {
        err = "vmaCreateAllocator failed";
        return nullptr;
    }

    VkCommandPoolCreateInfo cpCI{};
    cpCI.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpCI.queueFamilyIndex = pickedQueue;
    if (ctx->vk.vkCreateCommandPool(ctx->device, &cpCI, nullptr, &ctx->commandPool) != VK_SUCCESS) {
        err = "vkCreateCommandPool failed";
        return nullptr;
    }

    return ctx;
}

VkContext::~VkContext()
{
    if (device) {
        vk.vkDeviceWaitIdle(device);
        if (commandPool)
            vk.vkDestroyCommandPool(device, commandPool, nullptr);
    }
    if (allocator)
        vmaDestroyAllocator(allocator);
    if (device)
        vk.vkDestroyDevice(device, nullptr);
}

}
