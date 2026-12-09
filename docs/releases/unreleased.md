# Unreleased

## Corrected integer overlap coefficients

Overlap, K1 and K2 now widen selected integer and boolean pixels to float64 before
products and sums in both NumPy and Numba, regardless of `precision`. Thresholds
and comparisons still use the original values; floating-point behavior is unchanged.
This intentionally corrects results affected by integer overflow. Recompute any
previously generated overlap/K1/K2 features affected by that overflow.

## Numba colocalization runs on 8- and 16-bit integer images

The Numba Pearson, Manders, RWC and overlap/K1/K2 measurements now run in the
compiled kernel for `uint8`, `int8`, `uint16` and `int16` images; previously these
fell back to the NumPy implementation. The kernel reads the integer pixels directly,
widening each to float64 as it is gathered, so no float64 copy of the image is made.
On a 1080×1080 `uint16` image with 900 objects this is 2.6–5.1× faster than NumPy.
Manders and overlap/K1/K2 match NumPy exactly for objects of up to 2**21 pixels;
Pearson's correlation and slope and RWC agree to float64 rounding, as they do for
float64 images, as do larger objects. Wider integers, boolean images, and a
float16/float32 NumPy `thr` that NumPy combines with the image into a float16 or
float32 threshold still use the NumPy implementation.
