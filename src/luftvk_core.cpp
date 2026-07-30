#include "luftvk_core.h"
#include "nlm_engine.h"

namespace luftvk {

bool Params::validate(std::string &err) const
{
    if (d < 0)               { err = "'d' must be greater than or equal to 0!"; return false; }
    if (a < 1)               { err = "'a' must be greater than or equal to 1!"; return false; }
    if (s < 0 || s > 8)      { err = "'s' must be in range [0, 8]!";            return false; }
    if (!(h > 0.0f))         { err = "'h' must be greater than 0!";             return false; }
    if (wmode < 0 || wmode > 3) { err = "'wmode' must be in range [0, 3]!";     return false; }
    if (wref < 0.0f)         { err = "'wref' must be greater than or equal to 0!"; return false; }
    if (deviceId < 0)        { err = "'device_id' must be greater than or equal to 0!"; return false; }

    if (oclX < 0 || oclY < 0 || oclR < 0) {
        err = "'ocl_x', 'ocl_y' and 'ocl_r' must be greater than 0!";
        return false;
    }
    if (!(oclX == 0 && oclY == 0 && oclR == 0) && !(oclX > 0 && oclY > 0 && oclR > 0)) {
        err = "'ocl_x', 'ocl_y' and 'ocl_r' must be set!";
        return false;
    }

    if (width <= 0 || height <= 0) { err = "clip has no dimensions!"; return false; }
    if (width > 8192 || height > 8192) {

        err = "8192x8192 is the highest resolution supported!";
        return false;
    }

    if (sampleType == SampleType::Integer) {
        if (bitsPerSample < 8 || bitsPerSample > 16) {
            err = "P8 to P16, Half and Single are supported!";
            return false;
        }
    } else if (bitsPerSample != 32) {

        err = "half-float (16 bit float) clips are not supported yet, use 32 bit float!";
        return false;
    }
    return true;
}

std::unique_ptr<Core> Core::create(const Params &params, std::string &err)
{
    if (!params.validate(err))
        return nullptr;
    return NlmEngine::create(params, err);
}

}
