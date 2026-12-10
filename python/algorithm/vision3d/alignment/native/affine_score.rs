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

/// Exact local-window equivalent of `CropMaskProjection.warp_local(..., compact=True)`:
/// computes `crop`-space `(sx, sy)` with the exact same float32 FMA + round-to-nearest-even
/// order as `build_affine_projection_grid`, then indexes `patch` at `(sx - left, sy - top)`.
///
/// # Safety
/// `patch` has `pw * ph` readable bytes. `output` has `(wx1 - wx0) * (wy1 - wy0)` writable bytes.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn warp_compact_patch_window(
    patch: *const u8,
    left: i32,
    top: i32,
    pw: i32,
    ph: i32,
    dw: i32,
    wx0: i32,
    wy0: i32,
    wx1: i32,
    wy1: i32,
    crop_inverse: *const f32,
    output: *mut u8,
) {
    let [a, b, c, d, e, f] = crop_inverse.cast::<[f32; 6]>().read();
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
                let px = sx_buf[k] - left;
                let py = sy_buf[k] - top;
                if (px as u32) < (pw as u32) && (py as u32) < (ph as u32) {
                    let v = *patch.add((py * pw + px) as usize) as u64;
                    packed |= v << (k * 8);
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
            let px = sx - left;
            let py = sy - top;
            let val = if (px as u32) < (pw as u32) && (py as u32) < (ph as u32) {
                *patch.add((py * pw + px) as usize)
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

#[inline]
fn abs_f64(v: f64) -> f64 {
    if v < 0.0 { -v } else { v }
}

#[inline]
fn abs_f32(v: f32) -> f32 {
    if v < 0.0 { -v } else { v }
}

/// Evaluate the exact 6-parameter affine loss with branch-and-bound early exit.
/// Returns `f64::INFINITY` if singular, out of range, or provably >= `cutoff`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_pattern_candidate<const PACKED: bool>(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    rois: *const i32,
    roi_order: &mut [usize; 16],
    roi_block_bases: &[usize; 16],
    areas: &[f64; 16],
    roi_count: usize,
    p: &[f64; 6],
    penalty_weight: f64,
    inv_shear_sq: f64,
    cutoff: f64,
) -> f64 {
    let sx = p[0];
    let sy = p[1];
    let kxy = p[2];
    let kyx = p[3];
    let cx = p[4];
    let cy = p[5];
    let penalty = penalty_weight * ((kxy * kxy + kyx * kyx) * inv_shear_sq);
    let max_sum_zones = if cutoff.is_finite() {
        (cutoff - penalty) * (roi_count as f64)
    } else {
        f64::INFINITY
    };
    if max_sum_zones <= 0.0 {
        return f64::INFINITY;
    }
    let m02 = cx - sx * 1000.0 - kxy * 400.0;
    let m12 = cy - kyx * 1000.0 - sy * 400.0;
    let det = sx * sy - kxy * kyx;
    let inv_d = if abs_f64(det) > 1e-15 { 1.0 / det } else { 0.0 };
    let a = sy * inv_d;
    let b = -kxy * inv_d;
    let d2 = -kyx * inv_d;
    let e = sx * inv_d;
    let c = -(a * m02 + b * m12);
    let f = -(d2 * m02 + e * m12);
    let inv = [a as f32, b as f32, c as f32, d2 as f32, e as f32, f as f32];
    for &v in &inv {
        if !v.is_finite() || abs_f32(v) > 8192.0 {
            return f64::INFINITY;
        }
    }
    let mut counts = [0u32; 16];
    let completed = affine_blocks::score_affine_block_masks_bounded::<PACKED>(
        source,
        sw,
        sh,
        target,
        tw,
        tiles,
        target_masks,
        inv.as_ptr(),
        rois,
        roi_order,
        roi_block_bases,
        areas,
        roi_count,
        max_sum_zones,
        &mut counts,
    );
    if !completed {
        return f64::INFINITY;
    }
    // Sum in canonical ROI index order 0..roi_count for bit-for-bit FP parity.
    let mut sum_zones = 0.0f64;
    let mut zone_losses = [0.0f64; 16];
    for i in 0..roi_count {
        let zl = (*counts.get_unchecked(i) as f64) / *areas.get_unchecked(i);
        *zone_losses.get_unchecked_mut(i) = zl;
        sum_zones += zl;
    }
    let val = sum_zones / (roi_count as f64) + penalty;
    if val < cutoff {
        // Keep highest-loss ROI first to maximize future early-exit pruning.
        for i in 0..roi_count {
            for j in (i + 1)..roi_count {
                let oi = *roi_order.get_unchecked(i);
                let oj = *roi_order.get_unchecked(j);
                if *zone_losses.get_unchecked(oj) > *zone_losses.get_unchecked(oi) {
                    *roi_order.get_unchecked_mut(i) = oj;
                    *roi_order.get_unchecked_mut(j) = oi;
                }
            }
        }
    }
    val
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn optimize_affine_pattern_impl<const PACKED: bool>(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    rois: *const i32,
    roi_count: usize,
    start: *const f64,
    lower: *const f64,
    upper: *const f64,
    steps: *const f64,
    penalty_weight: f64,
    shear_limit: f64,
    min_factor: f64,
    max_evals: u32,
    tol: f64,
    iter_tol: f64,
    initial_score: f64,
    out_params: *mut f64,
    out_score: *mut f64,
    out_evals: *mut u32,
    out_iters: *mut u32,
) -> bool {
    if roi_count == 0 || roi_count > 16 {
        return false;
    }
    let mut areas = [1.0f64; 16];
    let mut roi_order = [0usize; 16];
    let mut roi_block_bases = [0usize; 16];
    let vector_end = tw / 16 * 16;
    let mut block_base = 0usize;
    for i in 0..roi_count {
        let [x0, y0, x1, y1] = rois.add(i * 4).cast::<[i32; 4]>().read();
        let area = ((x1 - x0) as f64) * ((y1 - y0) as f64);
        if area <= 0.0 {
            return false;
        }
        *areas.get_unchecked_mut(i) = area;
        *roi_order.get_unchecked_mut(i) = i;
        *roi_block_bases.get_unchecked_mut(i) = block_base;
        let vr = x1.min(vector_end);
        let bpr = if x0 < vr { ((vr - x0 + 63) / 64) as usize } else { 0usize };
        block_base += ((y1 - y0) as usize) * bpr;
    }
    let lo = lower.cast::<[f64; 6]>().read();
    let hi = upper.cast::<[f64; 6]>().read();
    let st = steps.cast::<[f64; 6]>().read();
    let mut x = start.cast::<[f64; 6]>().read();
    for i in 0..6 {
        if x[i] < lo[i] {
            x[i] = lo[i];
        } else if x[i] > hi[i] {
            x[i] = hi[i];
        }
    }
    let sl = if shear_limit > 1e-6 { shear_limit } else { 1e-6 };
    let inv_shear_sq = 1.0 / (sl * sl);

    let mut evals: u32 = 0;
    let mut best = if initial_score.is_finite() {
        initial_score
    } else if max_evals > 0 {
        evals += 1;
        eval_pattern_candidate::<PACKED>(
            source, sw, sh, target, tw, tiles, target_masks, rois,
            &mut roi_order, &roi_block_bases, &areas, roi_count,
            &x, penalty_weight, inv_shear_sq, f64::INFINITY,
        )
    } else {
        f64::INFINITY
    };

    // Translation (cx, cy) first, then scale (sx, sy), then shear (kxy, kyx).
    const ORDER: [usize; 6] = [4, 5, 0, 1, 2, 3];
    let mut scale = 1.0f64;
    let mut iters: u32 = 0;

    while scale >= min_factor && evals < max_evals {
        iters += 1;
        let mut improved_any = false;
        let mut base_x = x;
        let base_best = best;

        for &idx in &ORDER {
            let step = *st.get_unchecked(idx) * scale;
            if step <= 0.0 {
                continue;
            }
            let orig = *x.get_unchecked(idx);
            let hi_i = *hi.get_unchecked(idx);
            let lo_i = *lo.get_unchecked(idx);
            let xp = if orig + step > hi_i { hi_i } else { orig + step };
            if xp != orig && evals < max_evals {
                *x.get_unchecked_mut(idx) = xp;
                evals += 1;
                let vp = eval_pattern_candidate::<PACKED>(
                    source, sw, sh, target, tw, tiles, target_masks, rois,
                    &mut roi_order, &roi_block_bases, &areas, roi_count,
                    &x, penalty_weight, inv_shear_sq, best - tol,
                );
                if vp < best - tol {
                    best = vp;
                    improved_any = true;
                    continue;
                }
                *x.get_unchecked_mut(idx) = orig;
            }
            let xm = if orig - step < lo_i { lo_i } else { orig - step };
            if xm != orig && evals < max_evals {
                *x.get_unchecked_mut(idx) = xm;
                evals += 1;
                let vm = eval_pattern_candidate::<PACKED>(
                    source, sw, sh, target, tw, tiles, target_masks, rois,
                    &mut roi_order, &roi_block_bases, &areas, roi_count,
                    &x, penalty_weight, inv_shear_sq, best - tol,
                );
                if vm < best - tol {
                    best = vm;
                    improved_any = true;
                    continue;
                }
                *x.get_unchecked_mut(idx) = orig;
            }
        }

        if improved_any && evals < max_evals {
            while evals < max_evals {
                let mut x_pat = [0.0f64; 6];
                let mut same = true;
                for i in 0..6 {
                    let mut v = 2.0 * x[i] - base_x[i];
                    if v < lo[i] {
                        v = lo[i];
                    } else if v > hi[i] {
                        v = hi[i];
                    }
                    if v != x[i] {
                        same = false;
                    }
                    x_pat[i] = v;
                }
                if same {
                    break;
                }
                evals += 1;
                let v_pat = eval_pattern_candidate::<PACKED>(
                    source, sw, sh, target, tw, tiles, target_masks, rois,
                    &mut roi_order, &roi_block_bases, &areas, roi_count,
                    &x_pat, penalty_weight, inv_shear_sq, best - tol,
                );
                if v_pat < best - tol {
                    base_x = x;
                    x = x_pat;
                    best = v_pat;
                } else {
                    break;
                }
            }
        }

        if !improved_any || (base_best - best) < iter_tol {
            scale *= 0.5;
        }
    }

    out_params.cast::<[f64; 6]>().write(x);
    out_score.write(best);
    out_evals.write(evals);
    out_iters.write(iters);
    true
}

/// Run translation-first Hooke-Jeeves pattern search directly on the native AVX2 block-mask scorer.
///
/// # Safety
/// All mask/tile/ROI buffers must match `build_affine_block_masks`. `start`, `lower`, `upper`,
/// `steps`, and `out_params` must point to 6 `f64` elements. `out_score`, `out_evals`, and
/// `out_iters` must be valid writable pointers. `roi_count` must be in `1..=16`.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn optimize_affine_pattern(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    rois: *const i32,
    roi_count: usize,
    start: *const f64,
    lower: *const f64,
    upper: *const f64,
    steps: *const f64,
    penalty_weight: f64,
    shear_limit: f64,
    min_factor: f64,
    max_evals: u32,
    tol: f64,
    iter_tol: f64,
    initial_score: f64,
    out_params: *mut f64,
    out_score: *mut f64,
    out_evals: *mut u32,
    out_iters: *mut u32,
) -> bool {
    optimize_affine_pattern_impl::<false>(
        source, sw, sh, target, tw, tiles, target_masks, rois, roi_count,
        start, lower, upper, steps, penalty_weight, shear_limit, min_factor,
        max_evals, tol, iter_tol, initial_score, out_params, out_score, out_evals, out_iters,
    )
}

/// Same as `optimize_affine_pattern`, but reads 1-bit-per-pixel `source_bits`
/// built by `build_affine_block_masks_packed` (8x smaller working set for L2/L3 cache).
///
/// # Safety
/// Same as `optimize_affine_pattern`, with `source_bits` from `build_affine_block_masks_packed`.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn optimize_affine_pattern_packed(
    source_bits: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    rois: *const i32,
    roi_count: usize,
    start: *const f64,
    lower: *const f64,
    upper: *const f64,
    steps: *const f64,
    penalty_weight: f64,
    shear_limit: f64,
    min_factor: f64,
    max_evals: u32,
    tol: f64,
    iter_tol: f64,
    initial_score: f64,
    out_params: *mut f64,
    out_score: *mut f64,
    out_evals: *mut u32,
    out_iters: *mut u32,
) -> bool {
    optimize_affine_pattern_impl::<true>(
        source_bits, sw, sh, target, tw, tiles, target_masks, rois, roi_count,
        start, lower, upper, steps, penalty_weight, shear_limit, min_factor,
        max_evals, tol, iter_tol, initial_score, out_params, out_score, out_evals, out_iters,
    )
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sqrt_f64(v: f64) -> f64 {
    let x = _mm_set_sd(v);
    _mm_cvtsd_f64(_mm_sqrt_sd(x, x))
}

#[inline]
unsafe fn pack_binary_row(
    row: *const u8,
    width: usize,
    dst_words: *mut u64,
    words_per_row: usize,
) -> Option<u64> {
    let mut ones_total: u64 = 0;
    let mut w_idx = 0usize;
    while w_idx < words_per_row {
        let base_x = w_idx * 64;
        let rem = width - base_x;
        let mut word: u64 = 0;
        if rem >= 64 {
            let p = row.add(base_x);
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(32).cast());
            let z = _mm256_setzero_si256();
            let ff = _mm256_set1_epi8(-1);
            let ok0 = _mm256_or_si256(_mm256_cmpeq_epi8(v0, z), _mm256_cmpeq_epi8(v0, ff));
            let ok1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, z), _mm256_cmpeq_epi8(v1, ff));
            if _mm256_movemask_epi8(ok0) != -1 || _mm256_movemask_epi8(ok1) != -1 {
                return None;
            }
            let m0 = (_mm256_movemask_epi8(v0) as u32) as u64;
            let m1 = (_mm256_movemask_epi8(v1) as u32) as u64;
            word = m0 | (m1 << 32);
        } else {
            for b in 0..rem {
                let px = *row.add(base_x + b);
                if px == 255 {
                    word |= 1u64 << b;
                } else if px != 0 {
                    return None;
                }
            }
        }
        ones_total += word.count_ones() as u64;
        *dst_words.add(w_idx) = word;
        w_idx += 1;
    }
    Some(ones_total)
}

/// Exact bitpacked POPCNT equivalent of `cv2.matchTemplate(..., TM_CCOEFF_NORMED)`
/// for binary `{0, 255}` `search` and `template` arrays. Returns `false` if any pixel
/// is outside `{0, 255}` or if `template` has zero variance, letting the caller fall back.
///
/// # Safety
/// `search` has `sh` rows with byte stride `s_stride >= sw`. `tmpl` has `th` rows with
/// byte stride `t_stride >= tw`. `scratch` must hold at least
/// `sh * ((sw + 63) / 64 + 1) + th * ((tw + 63) / 64)` writable `u64`s.
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn match_binary_template_ccoeff(
    search: *const u8,
    sw: usize,
    sh: usize,
    s_stride: usize,
    tmpl: *const u8,
    tw: usize,
    th: usize,
    t_stride: usize,
    scratch: *mut u64,
    out_score: *mut f64,
    out_x: *mut i32,
    out_y: *mut i32,
) -> bool {
    if tw == 0 || th == 0 || sw < tw || sh < th {
        return false;
    }
    let s_wpr = (sw + 63) / 64;
    let s_stride_words = s_wpr + 1;
    let t_wpr = (tw + 63) / 64;
    let s_bits = scratch;
    let t_bits = scratch.add(sh * s_stride_words);

    for y in 0..sh {
        let dst = s_bits.add(y * s_stride_words);
        if pack_binary_row(search.add(y * s_stride), sw, dst, s_wpr).is_none() {
            return false;
        }
        *dst.add(s_wpr) = 0;
    }

    let mut n_t_u64: u64 = 0;
    for y in 0..th {
        let dst = t_bits.add(y * t_wpr);
        match pack_binary_row(tmpl.add(y * t_stride), tw, dst, t_wpr) {
            Some(c) => n_t_u64 += c,
            None => return false,
        }
    }

    let n_total = (tw * th) as u64;
    if n_t_u64 == 0 || n_t_u64 == n_total {
        return false;
    }

    let n = n_total as f64;
    let n_t = n_t_u64 as f64;
    let var_t = n_t * (1.0 - n_t / n);
    let tail_bits = tw & 63;
    let last_mask: u64 = if tail_bits == 0 { !0u64 } else { (1u64 << tail_bits) - 1 };

    let out_w = sw - tw + 1;
    let out_h = sh - th + 1;
    let mut best_score32 = f32::NEG_INFINITY;
    let mut best_score64 = -1.0f64;
    let mut best_x: i32 = 0;
    let mut best_y: i32 = 0;

    for dy in 0..out_h {
        for dx in 0..out_w {
            let word_off = dx >> 6;
            let bit_shift = (dx & 63) as u32;
            let mut n_s_u64: u64 = 0;
            let mut n_st_u64: u64 = 0;

            if bit_shift == 0 {
                for r in 0..th {
                    let sp = s_bits.add((dy + r) * s_stride_words + word_off);
                    let tp = t_bits.add(r * t_wpr);
                    let mut w = 0usize;
                    while w + 1 < t_wpr {
                        let sw_val = *sp.add(w);
                        let tw_val = *tp.add(w);
                        n_s_u64 += sw_val.count_ones() as u64;
                        n_st_u64 += (sw_val & tw_val).count_ones() as u64;
                        w += 1;
                    }
                    let sw_last = *sp.add(t_wpr - 1) & last_mask;
                    let tw_last = *tp.add(t_wpr - 1);
                    n_s_u64 += sw_last.count_ones() as u64;
                    n_st_u64 += (sw_last & tw_last).count_ones() as u64;
                }
            } else {
                let inv_shift = 64 - bit_shift;
                for r in 0..th {
                    let sp = s_bits.add((dy + r) * s_stride_words + word_off);
                    let tp = t_bits.add(r * t_wpr);
                    let mut w = 0usize;
                    while w + 1 < t_wpr {
                        let lo = *sp.add(w) >> bit_shift;
                        let hi = *sp.add(w + 1) << inv_shift;
                        let sw_val = lo | hi;
                        let tw_val = *tp.add(w);
                        n_s_u64 += sw_val.count_ones() as u64;
                        n_st_u64 += (sw_val & tw_val).count_ones() as u64;
                        w += 1;
                    }
                    let lo = *sp.add(t_wpr - 1) >> bit_shift;
                    let hi = *sp.add(t_wpr) << inv_shift;
                    let sw_last = (lo | hi) & last_mask;
                    let tw_last = *tp.add(t_wpr - 1);
                    n_s_u64 += sw_last.count_ones() as u64;
                    n_st_u64 += (sw_last & tw_last).count_ones() as u64;
                }
            }

            let score64 = if n_s_u64 == 0 || n_s_u64 == n_total {
                0.0
            } else {
                let n_s = n_s_u64 as f64;
                let var_s = n_s * (1.0 - n_s / n);
                let denom = sqrt_f64(var_s * var_t);
                if denom > 1e-15 {
                    ((n_st_u64 as f64) - (n_s * n_t) / n) / denom
                } else {
                    0.0
                }
            };
            let score32 = score64 as f32;
            if score32 > best_score32 {
                best_score32 = score32;
                best_score64 = score64;
                best_x = dx as i32;
                best_y = dy as i32;
            }
        }
    }

    out_score.write(best_score64);
    out_x.write(best_x);
    out_y.write(best_y);
    true
}
