#![no_std]

use core::arch::x86_64::*;

mod affine_blocks;

// MSVC marks objects that use floating point. This DLL has no CRT dependency.
#[no_mangle]
static _fltused: i32 = 0;

#[no_mangle]
pub extern "C" fn affine_has_fma() -> bool {
    __cpuid(1).ecx & (1 << 12) != 0
}

/// Compare a rectangular destination region with nearest-neighbor samples.
///
/// The caller supplies contiguous byte masks, three bytes of trailing source
/// padding for the gathers, and ROI bounds inside the destination. The
/// inverse transform and pixel rounding follow OpenCV 5's AVX2 warp.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA. All pointers must be valid for the call.
/// `inverse` and `roi` refer to aligned arrays of six and four values.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn affine_roi_mismatches(
    source: *const u8,
    source_width: i32,
    source_height: i32,
    target: *const u8,
    target_width: i32,
    inverse: *const f32,
    roi: *const i32,
) -> u32 {
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let [left, top, right, bottom] = roi.cast::<[i32; 4]>().read();
    let vector_end = target_width / 16 * 16;
    let vector_right = right.min(vector_end);
    let width = _mm256_set1_epi32(source_width);
    let height = _mm256_set1_epi32(source_height);
    let column_scale_x = _mm256_set1_ps(a);
    let column_scale_y = _mm256_set1_ps(d);
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let first_columns = _mm256_add_ps(_mm256_set1_ps(left as f32), lanes);
    let step = _mm256_set1_ps(8.0);
    let mut total = 0;
    for y in top..bottom {
        let row_x = (y as f32) * b;
        let row_y = (y as f32) * e;
        let offset_x = _mm256_set1_ps(row_x + c);
        let offset_y = _mm256_set1_ps(row_y + f);
        let row = target.add((y as usize) * target_width as usize);
        let mut x = left;
        let mut columns = first_columns;
        while x + 8 <= vector_right {
            let sx = round_coordinates(_mm256_fmadd_ps(columns, column_scale_x, offset_x));
            let sy = round_coordinates(_mm256_fmadd_ps(columns, column_scale_y, offset_y));
            total += mismatch8(source, row.add(x as usize), sx, sy, width, height);
            x += 8;
            columns = _mm256_add_ps(columns, step);
        }
        while x < right {
            let column = _mm_set_ss(x as f32);
            let (sx, sy) = if x < vector_end {
                (
                    _mm_fmadd_ss(column, _mm_set_ss(a), _mm_set_ss(row_x + c)),
                    _mm_fmadd_ss(column, _mm_set_ss(d), _mm_set_ss(row_y + f)),
                )
            } else {
                (
                    _mm_set_ss(((x as f32) * a + row_x) + c),
                    _mm_set_ss(((x as f32) * d + row_y) + f),
                )
            };
            let sx = round_coordinate(sx);
            let sy = round_coordinate(sy);
            total += pixel_loss(
                source,
                source_width,
                source_height,
                sx,
                sy,
                *row.add(x as usize),
            );
            x += 1;
        }
    }
    total
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mismatch8(
    source: *const u8,
    target: *const u8,
    sx: __m256i,
    sy: __m256i,
    width: __m256i,
    height: __m256i,
) -> u32 {
    let low = _mm256_set1_epi32(-1);
    let valid_x = _mm256_and_si256(_mm256_cmpgt_epi32(sx, low), _mm256_cmpgt_epi32(width, sx));
    let valid_y = _mm256_and_si256(_mm256_cmpgt_epi32(sy, low), _mm256_cmpgt_epi32(height, sy));
    let valid = _mm256_and_si256(valid_x, valid_y);
    let indices = _mm256_add_epi32(_mm256_mullo_epi32(sy, width), sx);
    let samples =
        _mm256_mask_i32gather_epi32::<1>(_mm256_setzero_si256(), source.cast(), indices, valid);
    let samples = _mm256_and_si256(samples, _mm256_set1_epi32(255));
    let expected = _mm256_cvtepu8_epi32(_mm_loadl_epi64(target.cast()));
    let equal = _mm256_castsi256_ps(_mm256_cmpeq_epi32(samples, expected));
    8 - (_mm256_movemask_ps(equal) as u32).count_ones()
}

#[inline]
unsafe fn pixel_loss(source: *const u8, sw: i32, sh: i32, sx: i32, sy: i32, target: u8) -> u32 {
    let value = if (sx as u32) < sw as u32 && (sy as u32) < sh as u32 {
        *source.add((sy * sw + sx) as usize)
    } else {
        0
    };
    u32::from(value != target)
}

/// Score all configured regions for one candidate transform.
///
/// # Safety
/// The single-region requirements apply to each box. `rois` points to
/// `count` boxes of four i32 values. `output` holds `count` writable u32s.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn affine_rois_mismatches(
    source: *const u8,
    source_width: i32,
    source_height: i32,
    target: *const u8,
    target_width: i32,
    inverse: *const f32,
    rois: *const i32,
    count: usize,
    output: *mut u32,
) {
    for index in 0..count {
        // SAFETY: the caller supplies complete rectangle and output arrays.
        output.add(index).write(affine_roi_mismatches(
            source,
            source_width,
            source_height,
            target,
            target_width,
            inverse,
            rois.add(index * 4),
        ));
    }
}

/// Build exact OpenCV 5 AVX2 nearest-neighbor `(source_x, source_y)` int16 tables.
///
/// # Safety
/// Dimensions must be positive and below 32767. `out_x` and `out_y` must hold
/// `dw * dh` writable `i16` elements.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn build_affine_projection_grid(
    sw: i32,
    sh: i32,
    dw: i32,
    dh: i32,
    oob_x: i16,
    inverse: *const f32,
    out_x: *mut i16,
    out_y: *mut i16,
) {
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let vector_end = dw / 16 * 16;
    let vx = _mm256_set1_ps(a);
    let vy = _mm256_set1_ps(d);
    let low = _mm256_set1_epi32(-1);
    let vsw = _mm256_set1_epi32(sw);
    let vsh = _mm256_set1_epi32(sh);
    let voob_x = _mm256_set1_epi32(oob_x as i32);
    let voob_y = _mm256_set1_epi32(-1);
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let step = _mm256_set1_ps(8.0);
    for y in 0..dh {
        let row_x = (y as f32) * b;
        let row_y = (y as f32) * e;
        let vbx = _mm256_set1_ps(row_x + c);
        let vby = _mm256_set1_ps(row_y + f);
        let row_offset = (y as usize) * (dw as usize);
        let rx = out_x.add(row_offset);
        let ry = out_y.add(row_offset);
        let mut x = 0;
        let mut cols = lanes;
        while x + 8 <= vector_end {
            let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
            let sy = round_coordinates(_mm256_fmadd_ps(cols, vy, vby));
            let valid_x =
                _mm256_and_si256(_mm256_cmpgt_epi32(sx, low), _mm256_cmpgt_epi32(vsw, sx));
            let valid_y =
                _mm256_and_si256(_mm256_cmpgt_epi32(sy, low), _mm256_cmpgt_epi32(vsh, sy));
            let valid = _mm256_and_si256(valid_x, valid_y);
            let fx = _mm256_blendv_epi8(voob_x, sx, valid);
            let fy = _mm256_blendv_epi8(voob_y, sy, valid);
            let px = _mm_packs_epi32(_mm256_castsi256_si128(fx), _mm256_extracti128_si256::<1>(fx));
            let py = _mm_packs_epi32(_mm256_castsi256_si128(fy), _mm256_extracti128_si256::<1>(fy));
            _mm_storeu_si128(rx.add(x as usize).cast(), px);
            _mm_storeu_si128(ry.add(x as usize).cast(), py);
            cols = _mm256_add_ps(cols, step);
            x += 8;
        }
        while x < dw {
            let (sx, sy) = if x < vector_end {
                let col = _mm_set_ss(x as f32);
                (
                    round_coordinate(_mm_fmadd_ss(col, _mm_set_ss(a), _mm_set_ss(row_x + c))),
                    round_coordinate(_mm_fmadd_ss(col, _mm_set_ss(d), _mm_set_ss(row_y + f))),
                )
            } else {
                (
                    round_coordinate(_mm_set_ss(((x as f32) * a + row_x) + c)),
                    round_coordinate(_mm_set_ss(((x as f32) * d + row_y) + f)),
                )
            };
            if (sx as u32) < (sw as u32) && (sy as u32) < (sh as u32) {
                *rx.add(x as usize) = sx as i16;
                *ry.add(x as usize) = sy as i16;
            } else {
                *rx.add(x as usize) = oob_x;
                *ry.add(x as usize) = -1;
            }
            x += 1;
        }
    }
}

/// Warp a binary (`0` / non-zero) source mask into destination sub-window `[wx0..wx1, wy0..wy1)`
/// using global destination coordinates matching OpenCV 5 AVX2 `warpAffine` (`0` / `255` output).
///
/// # Safety
/// `source` has `sw * sh` readable bytes (no extra padding required). `output`
/// has `(wx1 - wx0) * (wy1 - wy0)` writable bytes.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn warp_binary_mask_window(
    source: *const u8,
    sw: i32,
    sh: i32,
    dw: i32,
    wx0: i32,
    wy0: i32,
    wx1: i32,
    wy1: i32,
    inverse: *const f32,
    output: *mut u8,
) {
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let vector_end = dw / 16 * 16;
    let vector_right = wx1.min(vector_end);
    let vx = _mm256_set1_ps(a);
    let vy = _mm256_set1_ps(d);
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let first_cols = _mm256_add_ps(_mm256_set1_ps(wx0 as f32), lanes);
    let step = _mm256_set1_ps(8.0);
    let out_w = (wx1 - wx0) as usize;
    let mut sx_buf = [0i32; 8];
    let mut sy_buf = [0i32; 8];
    for y in wy0..wy1 {
        let row_x = (y as f32) * b;
        let row_y = (y as f32) * e;
        let vbx = _mm256_set1_ps(row_x + c);
        let vby = _mm256_set1_ps(row_y + f);
        let out_row = output.add(((y - wy0) as usize) * out_w);
        let mut x = wx0;
        let mut cols = first_cols;
        while x + 8 <= vector_right {
            let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
            let sy = round_coordinates(_mm256_fmadd_ps(cols, vy, vby));
            _mm256_storeu_si256(sx_buf.as_mut_ptr().cast(), sx);
            _mm256_storeu_si256(sy_buf.as_mut_ptr().cast(), sy);
            let mut packed = 0u64;
            for k in 0..8usize {
                let px = sx_buf[k];
                let py = sy_buf[k];
                if (px as u32) < (sw as u32) && (py as u32) < (sh as u32) {
                    if *source.add((py * sw + px) as usize) != 0 {
                        packed |= 0xFFu64 << (k * 8);
                    }
                }
            }
            out_row.add((x - wx0) as usize).cast::<u64>().write_unaligned(packed);
            cols = _mm256_add_ps(cols, step);
            x += 8;
        }
        while x < wx1 {
            let (sx, sy) = if x < vector_end {
                let col = _mm_set_ss(x as f32);
                (
                    round_coordinate(_mm_fmadd_ss(col, _mm_set_ss(a), _mm_set_ss(row_x + c))),
                    round_coordinate(_mm_fmadd_ss(col, _mm_set_ss(d), _mm_set_ss(row_y + f))),
                )
            } else {
                (
                    round_coordinate(_mm_set_ss(((x as f32) * a + row_x) + c)),
                    round_coordinate(_mm_set_ss(((x as f32) * d + row_y) + f)),
                )
            };
            let val = if (sx as u32) < (sw as u32)
                && (sy as u32) < (sh as u32)
                && *source.add((sy * sw + sx) as usize) != 0
            {
                255u8
            } else {
                0u8
            };
            *out_row.add((x - wx0) as usize) = val;
            x += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn round_coordinates(values: __m256) -> __m256i {
    _mm256_cvttps_epi32(_mm256_round_ps::<
        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
    >(values))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn round_coordinate(value: __m128) -> i32 {
    _mm_cvttss_si32(_mm_round_ss::<
        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
    >(value, value))
}
