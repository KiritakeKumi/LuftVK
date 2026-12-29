// BWDIF line filter, after FFmpeg's libavfilter/bwdifdsp.c
// (Copyright (C) 2016 Thomas Mundt, LGPL-2.1-or-later).
// Included once per sample type with T, HALF, SHR2 and SHR13 defined, so that
// integer clips get the same shifts, and thus the same output, as FFmpeg.

// up/dn: rows y-1/y+1 of the current frame, up3/dn3: rows y-3/y+3.
T bwdifIntra(T up, T dn, T up3, T dn3)
{
    return SHR13(T(5077) * (up + dn) - T(981) * (up3 + dn3));
}

// before/after: rows y-4, y-2, y, y+2, y+4 of the fields that carry the missing
// lines just before and just after the field being completed.
T bwdifLine(T up, T dn, T up3, T dn3, T prevUp, T prevDn, T nextUp, T nextDn,
            T before[5], T after[5], bool edge, bool spatialCheck)
{
    T d     = HALF(before[2] + after[2]);
    T diff0 = abs(before[2] - after[2]);
    T diff1 = HALF(abs(prevUp - up) + abs(prevDn - dn));
    T diff2 = HALF(abs(nextUp - up) + abs(nextDn - dn));
    T diff  = max(HALF(diff0), max(diff1, diff2));
    if (diff == T(0))
        return d;

    if (spatialCheck) {
        T b  = HALF(before[1] + after[1]) - up;
        T f  = HALF(before[3] + after[3]) - dn;
        T dc = d - up;
        T de = d - dn;
        T hi = max(max(de, dc), min(b, f));
        T lo = min(min(de, dc), max(b, f));
        diff = max(diff, max(lo, -hi));
    }

    T v;
    if (edge) {
        v = HALF(up + dn);
    } else if (abs(up - dn) > diff0) {
        v = SHR13(SHR2(T(5570) * (before[2] + after[2])
                     - T(3801) * (before[1] + after[1] + before[3] + after[3])
                     + T(1016) * (before[0] + after[0] + before[4] + after[4]))
                  + T(4309) * (up + dn) - T(213) * (up3 + dn3));
    } else {
        v = bwdifIntra(up, dn, up3, dn3);
    }
    return clamp(v, d - diff, d + diff);
}
