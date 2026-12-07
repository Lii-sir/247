#![no_std]

use core::arch::x86_64::*;

// MSVC marks objects that use floating point. This DLL has no CRT dependency.
#[no_mangle]
static _fltused: i32 = 0;

#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn round_ties_even(v: f64) -> f64 {
    let x = _mm_set_sd(v);
    let r = _mm_round_sd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x, x);
    _mm_cvtsd_f64(r)
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn zero_u16(mut ptr: *mut u16, mut count: usize) {
    let z = _mm_setzero_si128();
    while count >= 8 {
        _mm_storeu_si128(ptr.cast(), z);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        ptr = ptr.add(8);
        count -= 8;
    }
    while count > 0 {
        ptr.write_volatile(0);
        ptr = ptr.add(1);
        count -= 1;
    }
}

#[no_mangle]
pub extern "C" fn pitch_has_sse41() -> bool {
    (__cpuid(1).ecx & (1 << 19)) != 0
}

/// Project one column strip `[col_begin, col_end)` along `scan_axis = rows`.
///
/// # Safety
/// `src` and `dst` must point to distinct packed `height * width` `u16` buffers.
/// `lut` must have 65536 `u32` entries (`(delta_i16 as u16) << 16 | val_u16`,
/// with `i16::MIN` as fallback sentinel). `shifts` must have 65536 `f64` entries.
/// `out_stats` must point to 3 writable `u64`s: `[input_valid, projected, output_valid]`.
#[no_mangle]
#[target_feature(enable = "sse4.1")]
pub unsafe extern "C" fn project_pitch_rows_strip(
    src: *const u16,
    dst: *mut u16,
    width: usize,
    height: usize,
    col_begin: usize,
    col_end: usize,
    lut: *const u32,
    shifts: *const f64,
    out_stats: *mut u64,
) {
    let span = col_end - col_begin;
    for row in 0..height {
        zero_u16(dst.add(row * width + col_begin), span);
    }

    let mut input_valid: u64 = 0;
    let mut projected: u64 = 0;
    let mut output_valid: u64 = 0;

    for row in 0..height {
        let src_row = src.add(row * width + col_begin);
        for offset in 0..span {
            let code = *src_row.add(offset);
            if code == 0 || code == 65535 {
                continue;
            }
            input_valid += 1;
            let entry = *lut.add(code as usize);
            if entry == 0 {
                continue;
            }
            let delta = (entry >> 16) as i16;
            let dst_row: usize;
            if delta != i16::MIN {
                let candidate = (row as isize) + (delta as isize);
                if (candidate as usize) >= height {
                    continue;
                }
                dst_row = candidate as usize;
            } else {
                let mapped = round_ties_even((row as f64) + *shifts.add(code as usize));
                if !(mapped >= 0.0 && mapped < (height as f64)) {
                    continue;
                }
                dst_row = mapped as usize;
            }
            projected += 1;
            let val = (entry & 0xFFFF) as u16;
            let cell = dst.add(dst_row * width + col_begin + offset);
            let prev = *cell;
            if prev == 0 {
                output_valid += 1;
            }
            if val > prev {
                *cell = val;
            }
        }
    }

    *out_stats.add(0) = input_valid;
    *out_stats.add(1) = projected;
    *out_stats.add(2) = output_valid;
}

/// Project one row strip `[row_begin, row_end)` along `scan_axis = columns`.
///
/// # Safety
/// Same buffer requirements as `project_pitch_rows_strip`.
#[no_mangle]
#[target_feature(enable = "sse4.1")]
pub unsafe extern "C" fn project_pitch_cols_strip(
    src: *const u16,
    dst: *mut u16,
    width: usize,
    row_begin: usize,
    row_end: usize,
    lut: *const u32,
    shifts: *const f64,
    out_stats: *mut u64,
) {
    let total_elems = (row_end - row_begin) * width;
    zero_u16(dst.add(row_begin * width), total_elems);

    let mut input_valid: u64 = 0;
    let mut projected: u64 = 0;
    let mut output_valid: u64 = 0;

    for row in row_begin..row_end {
        let base = row * width;
        let src_row = src.add(base);
        let dst_row = dst.add(base);
        for col in 0..width {
            let code = *src_row.add(col);
            if code == 0 || code == 65535 {
                continue;
            }
            input_valid += 1;
            let entry = *lut.add(code as usize);
            if entry == 0 {
                continue;
            }
            let delta = (entry >> 16) as i16;
            let dst_col: usize;
            if delta != i16::MIN {
                let candidate = (col as isize) + (delta as isize);
                if (candidate as usize) >= width {
                    continue;
                }
                dst_col = candidate as usize;
            } else {
                let mapped = round_ties_even((col as f64) + *shifts.add(code as usize));
                if !(mapped >= 0.0 && mapped < (width as f64)) {
                    continue;
                }
                dst_col = mapped as usize;
            }
            projected += 1;
            let val = (entry & 0xFFFF) as u16;
            let cell = dst_row.add(dst_col);
            let prev = *cell;
            if prev == 0 {
                output_valid += 1;
            }
            if val > prev {
                *cell = val;
            }
        }
    }

    *out_stats.add(0) = input_valid;
    *out_stats.add(1) = projected;
    *out_stats.add(2) = output_valid;
}
