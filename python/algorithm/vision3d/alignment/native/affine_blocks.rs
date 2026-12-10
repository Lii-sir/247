//! Exact binary-mask scoring with a summed-area table of uniform source tiles.
use super::{mismatch8, pixel_loss, round_coordinate, round_coordinates};
use core::arch::x86_64::*;

const BLOCK_WIDTH: i32 = 64;
const SUB_BLOCK_WIDTH: i32 = 16;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn coordinate(x: i32, slope: __m128, bias: __m128) -> i32 {
    round_coordinate(_mm_fmadd_ss(_mm_set_ss(x as f32), slope, bias))
}

const TILE_X: usize = 8;
const TILE_Y: usize = 4;

#[inline]
unsafe fn fill_source_tiles(
    source: *const u8,
    sw: usize,
    sh: usize,
    tiles: *mut u64,
) -> bool {
    let cols = sw.div_ceil(TILE_X);
    let rows = sh.div_ceil(TILE_Y);
    let stride = cols + 1;
    for x in 0..stride {
        tiles.add(x).write_volatile(0);
    }
    for y in 0..rows {
        let row = tiles.add((y + 1) * stride);
        let previous = tiles.add(y * stride);
        row.write(0);
        let top = y * TILE_Y;
        let bottom = (top + TILE_Y).min(sh);
        let mut accum = 0u64;
        for x in 0..cols {
            let left = x * TILE_X;
            let right = (left + TILE_X).min(sw);
            let mut ones = 0usize;
            if right - left == 8 {
                for sy in top..bottom {
                    let chunk = source.add(sy * sw + left).cast::<u64>().read_unaligned();
                    if (chunk & 0xFEFE_FEFE_FEFE_FEFE) != 0 {
                        return false;
                    }
                    ones += chunk.count_ones() as usize;
                }
            } else {
                for sy in top..bottom {
                    for sx in left..right {
                        let value = *source.add(sy * sw + sx);
                        if value > 1 {
                            return false;
                        }
                        ones += value as usize;
                    }
                }
            }
            let count = (right - left) * (bottom - top);
            accum += (ones > 0) as u64 + (((ones == count) as u64) << 32);
            row.add(x + 1).write(accum + *previous.add(x + 1));
        }
    }
    true
}

/// # Safety
/// Mask sizes and ROI bounds must be valid. The caller provides room for
/// (ceil(sw/8)+1) by (ceil(sh/4)+1) packed prefixes. `target_ones` has room
/// for `block_count` counts, in ROI, row and block order.
#[no_mangle]
pub unsafe extern "C" fn build_affine_block_counts(
    source: *const u8,
    sw: usize,
    sh: usize,
    target: *const u8,
    tw: usize,
    rois: *const i32,
    count: usize,
    tiles: *mut u64,
    target_ones: *mut u8,
    block_count: usize,
) -> bool {
    if !fill_source_tiles(source, sw, sh, tiles) {
        return false;
    }
    let mut block_index = 0;
    let vector_end = tw as i32 / 16 * 16;
    for index in 0..count {
        let [left, top, right, bottom] = rois.add(index * 4).cast::<[i32; 4]>().read();
        let vector_right = right.min(vector_end);
        for y in top..bottom {
            let row = target.add(y as usize * tw);
            let mut x = left;
            while x < vector_right {
                if block_index == block_count {
                    return false;
                }
                let end = (x + BLOCK_WIDTH).min(vector_right);
                let mut ones = 0u8;
                for column in x..end {
                    let pixel = *row.add(column as usize);
                    if pixel > 1 {
                        return false;
                    }
                    ones += pixel;
                }
                target_ones.add(block_index).write(ones);
                block_index += 1;
                x = end;
            }
        }
    }
    block_index == block_count
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fill_source_tiles_packed(
    source: *const u8,
    sw: usize,
    sh: usize,
    tiles: *mut u64,
    source_bits: *mut u8,
) -> bool {
    let cols = sw.div_ceil(TILE_X);
    let rows = sh.div_ceil(TILE_Y);
    let stride = cols + 1;
    let bit_row_stride = sw.div_ceil(8);
    for x in 0..stride {
        tiles.add(x).write_volatile(0);
    }
    for y in 0..rows {
        let row = tiles.add((y + 1) * stride);
        let previous = tiles.add(y * stride);
        row.write(0);
        let top = y * TILE_Y;
        let bottom = (top + TILE_Y).min(sh);
        let mut accum = 0u64;
        for x in 0..cols {
            let left = x * TILE_X;
            let right = (left + TILE_X).min(sw);
            let mut ones = 0usize;
            if right - left == 8 {
                for sy in top..bottom {
                    let ptr = source.add(sy * sw + left);
                    let chunk = ptr.cast::<u64>().read_unaligned();
                    if (chunk & 0xFEFE_FEFE_FEFE_FEFE) != 0 {
                        return false;
                    }
                    let v = _mm_loadl_epi64(ptr.cast());
                    let byte = _mm_movemask_epi8(_mm_slli_epi16(v, 7)) as u8;
                    source_bits.add(sy * bit_row_stride + x).write(byte);
                    ones += byte.count_ones() as usize;
                }
            } else {
                for sy in top..bottom {
                    let mut byte = 0u8;
                    for bit in 0..(right - left) {
                        let value = *source.add(sy * sw + left + bit);
                        if value > 1 {
                            return false;
                        }
                        byte |= value << (bit as u32);
                    }
                    source_bits.add(sy * bit_row_stride + x).write(byte);
                    ones += byte.count_ones() as usize;
                }
            }
            let count = (right - left) * (bottom - top);
            accum += (ones > 0) as u64 + (((ones == count) as u64) << 32);
            row.add(x + 1).write(accum + *previous.add(x + 1));
        }
    }
    source_bits.add(sh * bit_row_stride).cast::<u32>().write_unaligned(0);
    true
}

/// Pack a contiguous `{0, 1}` `u8` mask `(sh, sw)` into LSB-first 1-bit rows
/// of stride `ceil(sw / 8)` plus 4 trailing zero bytes.
///
/// # Safety
/// `source` must hold `sw * sh` readable bytes and `source_bits` must hold
/// `sh * ceil(sw / 8) + 4` writable bytes.
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn pack_source_mask_bits(
    source: *const u8,
    sw: usize,
    sh: usize,
    source_bits: *mut u8,
) -> bool {
    let bit_row_stride = sw.div_ceil(8);
    let full_bytes = sw / 8;
    let rem = sw & 7;
    for sy in 0..sh {
        let src_row = source.add(sy * sw);
        let dst_row = source_bits.add(sy * bit_row_stride);
        let mut bx = 0usize;
        while bx + 4 <= full_bytes {
            let ptr = src_row.add(bx * 8);
            let v = _mm256_loadu_si256(ptr.cast());
            let bad = _mm256_and_si256(v, _mm256_set1_epi8(-2));
            if _mm256_testz_si256(bad, bad) == 0 {
                return false;
            }
            let bits = _mm256_movemask_epi8(_mm256_slli_epi16(v, 7)) as u32;
            dst_row.add(bx).cast::<u32>().write_unaligned(bits);
            bx += 4;
        }
        while bx < full_bytes {
            let ptr = src_row.add(bx * 8);
            let chunk = ptr.cast::<u64>().read_unaligned();
            if (chunk & 0xFEFE_FEFE_FEFE_FEFE) != 0 {
                return false;
            }
            let v = _mm_loadl_epi64(ptr.cast());
            let byte = _mm_movemask_epi8(_mm_slli_epi16(v, 7)) as u8;
            dst_row.add(bx).write(byte);
            bx += 1;
        }
        if rem > 0 {
            let mut byte = 0u8;
            let base = full_bytes * 8;
            for bit in 0..rem {
                let value = *src_row.add(base + bit);
                if value > 1 {
                    return false;
                }
                byte |= value << (bit as u32);
            }
            dst_row.add(full_bytes).write(byte);
        }
    }
    source_bits.add(sh * bit_row_stride).cast::<u32>().write_unaligned(0);
    true
}

#[inline]
unsafe fn fill_source_tiles_from_bits(
    source_bits: *const u8,
    sw: usize,
    sh: usize,
    tiles: *mut u64,
) {
    let cols = sw.div_ceil(TILE_X);
    let rows = sh.div_ceil(TILE_Y);
    let stride = cols + 1;
    let bit_row_stride = sw.div_ceil(8);
    let rem = sw & 7;
    let last_full_mask: u8 = if rem == 0 { 0xFF } else { (1u8 << rem) - 1 };
    for x in 0..stride {
        tiles.add(x).write_volatile(0);
    }
    for y in 0..rows {
        let row = tiles.add((y + 1) * stride);
        let previous = tiles.add(y * stride);
        row.write(0);
        let top = y * TILE_Y;
        let bottom = (top + TILE_Y).min(sh);
        let mut accum = 0u64;
        if bottom - top == 4 {
            let r0 = source_bits.add(top * bit_row_stride);
            let r1 = r0.add(bit_row_stride);
            let r2 = r1.add(bit_row_stride);
            let r3 = r2.add(bit_row_stride);
            for x in 0..cols {
                let b0 = *r0.add(x);
                let b1 = *r1.add(x);
                let b2 = *r2.add(x);
                let b3 = *r3.add(x);
                let full_mask = if x + 1 < cols { 0xFF } else { last_full_mask };
                let any_one = ((b0 | b1 | b2 | b3) & full_mask) != 0;
                let all_one = ((b0 & b1 & b2 & b3) & full_mask) == full_mask;
                accum += (any_one as u64) + ((all_one as u64) << 32);
                row.add(x + 1).write(accum + *previous.add(x + 1));
            }
        } else {
            for x in 0..cols {
                let full_mask = if x + 1 < cols { 0xFF } else { last_full_mask };
                let mut or_acc = 0u8;
                let mut and_acc = full_mask;
                for sy in top..bottom {
                    let b = *source_bits.add(sy * bit_row_stride + x) & full_mask;
                    or_acc |= b;
                    and_acc &= b;
                }
                let any_one = or_acc != 0;
                let all_one = and_acc == full_mask;
                accum += (any_one as u64) + ((all_one as u64) << 32);
                row.add(x + 1).write(accum + *previous.add(x + 1));
            }
        }
    }
}

/// Build `tiles` and `target_masks` directly from an already 1-bit-packed
/// `source_bits` buffer (`sh * ceil(sw / 8) + 4` bytes).
///
/// # Safety
/// Same buffer requirements as `build_affine_block_masks_packed`, with
/// `source_bits` already packed in LSB-first row order.
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn build_affine_block_masks_from_bits(
    source_bits: *const u8,
    sw: usize,
    sh: usize,
    target: *const u8,
    tw: usize,
    rois: *const i32,
    count: usize,
    tiles: *mut u64,
    target_masks: *mut u64,
    block_count: usize,
) -> bool {
    fill_source_tiles_from_bits(source_bits, sw, sh, tiles);
    build_target_block_masks(target, tw, rois, count, target_masks, block_count)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn build_target_block_masks(
    target: *const u8,
    tw: usize,
    rois: *const i32,
    count: usize,
    target_masks: *mut u64,
    block_count: usize,
) -> bool {
    let mut block_index = 0;
    let vector_end = tw as i32 / 16 * 16;
    for index in 0..count {
        let [left, top, right, bottom] = rois.add(index * 4).cast::<[i32; 4]>().read();
        let vector_right = right.min(vector_end);
        for y in top..bottom {
            let row = target.add(y as usize * tw);
            let mut x = left;
            while x < vector_right {
                if block_index == block_count {
                    return false;
                }
                let end = (x + BLOCK_WIDTH).min(vector_right);
                let mut mask64 = 0u64;
                if end - x == 64 {
                    let base = row.add(x as usize);
                    for k in 0..8usize {
                        let ptr = base.add(k * 8);
                        let chunk = ptr.cast::<u64>().read_unaligned();
                        if (chunk & 0xFEFE_FEFE_FEFE_FEFE) != 0 {
                            return false;
                        }
                        let v = _mm_loadl_epi64(ptr.cast());
                        let bits = (_mm_movemask_epi8(_mm_slli_epi16(v, 7)) as u64) & 0xFF;
                        mask64 |= bits << (k * 8);
                    }
                } else {
                    for bit in 0..(end - x) {
                        let pixel = *row.add((x + bit) as usize);
                        if pixel > 1 {
                            return false;
                        }
                        mask64 |= (pixel as u64) << (bit as u32);
                    }
                }
                target_masks.add(block_index).write(mask64);
                block_index += 1;
                x = end;
            }
        }
    }
    block_index == block_count
}

/// # Safety
/// Same as `build_affine_block_masks`, plus `source_bits` must hold at least
/// `sh * ceil(sw / 8) + 4` writable bytes.
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn build_affine_block_masks_packed(
    source: *const u8,
    sw: usize,
    sh: usize,
    target: *const u8,
    tw: usize,
    rois: *const i32,
    count: usize,
    tiles: *mut u64,
    target_masks: *mut u64,
    block_count: usize,
    source_bits: *mut u8,
) -> bool {
    if !fill_source_tiles_packed(source, sw, sh, tiles, source_bits) {
        return false;
    }
    build_target_block_masks(target, tw, rois, count, target_masks, block_count)
}

/// # Safety
/// Same requirements as `build_affine_block_counts`, except `target_masks`
/// stores a 64-bit bitmask per block (bit k = target pixel at `x + k`).
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn build_affine_block_masks(
    source: *const u8,
    sw: usize,
    sh: usize,
    target: *const u8,
    tw: usize,
    rois: *const i32,
    count: usize,
    tiles: *mut u64,
    target_masks: *mut u64,
    block_count: usize,
) -> bool {
    if !fill_source_tiles(source, sw, sh, tiles) {
        return false;
    }
    build_target_block_masks(target, tw, rois, count, target_masks, block_count)
}

#[inline]
unsafe fn classify_block(
    tiles: *const u64,
    sw: i32,
    sh: i32,
    stride: usize,
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
) -> Option<u8> {
    let left = x0.min(x1);
    let right = x0.max(x1);
    let top = y0.min(y1);
    let bottom = y0.max(y1);
    if right < 0 || bottom < 0 || left >= sw || top >= sh {
        return Some(0);
    }
    let l = left.max(0) as usize / TILE_X;
    let r = right.min(sw - 1) as usize / TILE_X + 1;
    let t = top.max(0) as usize / TILE_Y;
    let b = bottom.min(sh - 1) as usize / TILE_Y + 1;
    let cells = (*tiles.add(b * stride + r))
        .wrapping_add(*tiles.add(t * stride + l))
        .wrapping_sub(*tiles.add(t * stride + r))
        .wrapping_sub(*tiles.add(b * stride + l));
    if cells as u32 == 0 {
        Some(0)
    } else if (cells >> 32) as usize == (r - l) * (b - t)
        && left >= 0
        && top >= 0
        && right < sw
        && bottom < sh
    {
        Some(1)
    } else {
        None
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mismatch8_bits(
    source: *const u8,
    target_bits: u32,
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
    let eq_one = _mm256_cmpeq_epi32(
        _mm256_and_si256(samples, _mm256_set1_epi32(255)),
        _mm256_set1_epi32(1),
    );
    let src_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(eq_one)) as u32) & 0xFF;
    (src_bits ^ target_bits).count_ones()
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mismatch8_packed(
    source_bits: *const u8,
    target_bits: u32,
    sx: __m256i,
    sy: __m256i,
    width: __m256i,
    height: __m256i,
    bit_stride_vec: __m256i,
) -> u32 {
    let low = _mm256_set1_epi32(-1);
    let valid_x = _mm256_and_si256(_mm256_cmpgt_epi32(sx, low), _mm256_cmpgt_epi32(width, sx));
    let valid_y = _mm256_and_si256(_mm256_cmpgt_epi32(sy, low), _mm256_cmpgt_epi32(height, sy));
    let valid = _mm256_and_si256(valid_x, valid_y);
    let bit_idx = _mm256_add_epi32(_mm256_mullo_epi32(sy, bit_stride_vec), sx);
    let byte_idx = _mm256_srli_epi32(bit_idx, 3);
    let bit_pos = _mm256_and_si256(bit_idx, _mm256_set1_epi32(7));
    let samples =
        _mm256_mask_i32gather_epi32::<1>(_mm256_setzero_si256(), source_bits.cast(), byte_idx, valid);
    let shifted = _mm256_srlv_epi32(samples, bit_pos);
    let eq_one = _mm256_slli_epi32(shifted, 31);
    let src_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(eq_one)) as u32) & 0xFF;
    (src_bits ^ target_bits).count_ones()
}

#[inline]
unsafe fn pixel_loss_packed(
    source_bits: *const u8,
    sw: i32,
    sh: i32,
    bit_row_stride: usize,
    sx: i32,
    sy: i32,
    target: u8,
) -> u32 {
    let value = if (sx as u32) < (sw as u32) && (sy as u32) < (sh as u32) {
        ((*source_bits.add((sy as usize) * bit_row_stride + ((sx as usize) >> 3)))
            >> ((sx as u32) & 7))
            & 1
    } else {
        0
    };
    (value != target) as u32
}

/// # Safety
/// CPU supports AVX2/FMA and dimensions are below 32767; projected coordinates fit i32.
/// All ROI and output arrays have the declared lengths and rectangles lie inside target.
/// Source includes three gather padding bytes. Tables are from build_affine_block_counts
/// with the same ROI bounds and order.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn score_affine_block_counts(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_ones: *const u8,
    inverse: *const f32,
    rois: *const i32,
    count: usize,
    output: *mut u32,
) {
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let stride = (sw as usize).div_ceil(TILE_X) + 1;
    let ax = _mm_set_ss(a);
    let ay = _mm_set_ss(d);
    let vx = _mm256_set1_ps(a);
    let vy = _mm256_set1_ps(d);
    let width = _mm256_set1_epi32(sw);
    let height = _mm256_set1_epi32(sh);
    let lanes = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
    let step = _mm256_set1_ps(8.);
    let vector_end = tw / 16 * 16;
    let mut block_index = 0;
    for index in 0..count {
        let [left, top, right, bottom] = rois.add(index * 4).cast::<[i32; 4]>().read();
        let vector_right = right.min(vector_end);
        let mut total = 0u32;
        for y in top..bottom {
            let row = target.add((y * tw) as usize);
            let row_x = y as f32 * b;
            let row_y = y as f32 * e;
            let bx = _mm_set_ss(row_x + c);
            let by = _mm_set_ss(row_y + f);
            let vbx = _mm256_set1_ps(row_x + c);
            let vby = _mm256_set1_ps(row_y + f);
            let mut x = left;
            while x < vector_right {
                let end = (x + BLOCK_WIDTH).min(vector_right);
                let ones = *target_ones.add(block_index) as u32;
                block_index += 1;
                let sx0 = coordinate(x, ax, bx);
                let sx1 = coordinate(end - 1, ax, bx);
                let sy0 = coordinate(x, ay, by);
                let sy1 = coordinate(end - 1, ay, by);
                if let Some(value) = classify_block(tiles, sw, sh, stride, sx0, sx1, sy0, sy1) {
                    total += if value == 0 {
                        ones
                    } else {
                        (end - x) as u32 - ones
                    };
                    x = end;
                    continue;
                }
                let mut cols = _mm256_add_ps(_mm256_set1_ps(x as f32), lanes);
                while x + 8 <= end {
                    let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
                    let sy = round_coordinates(_mm256_fmadd_ps(cols, vy, vby));
                    total += mismatch8(source, row.add(x as usize), sx, sy, width, height);
                    cols = _mm256_add_ps(cols, step);
                    x += 8;
                }
                while x < end {
                    total += pixel_loss(
                        source,
                        sw,
                        sh,
                        coordinate(x, ax, bx),
                        coordinate(x, ay, by),
                        *row.add(x as usize),
                    );
                    x += 1;
                }
            }
            while x < right {
                let sx = round_coordinate(_mm_set_ss(((x as f32) * a + row_x) + c));
                let sy = round_coordinate(_mm_set_ss(((x as f32) * d + row_y) + f));
                total += pixel_loss(source, sw, sh, sx, sy, *row.add(x as usize));
                x += 1;
            }
        }
        output.add(index).write(total);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_single_row_block<const PACKED: bool>(
    source: *const u8,
    sw: i32,
    sh: i32,
    bit_row_stride: usize,
    bit_stride_vec: __m256i,
    tiles: *const u64,
    stride: usize,
    mask64: u64,
    x: i32,
    end: i32,
    ax: __m128,
    ay: __m128,
    bx: __m128,
    by: __m128,
    vx: __m256,
    vy: __m256,
    vbx: __m256,
    vby: __m256,
    width: __m256i,
    height: __m256i,
    mask255: __m256i,
    one32: __m256i,
    lanes: __m256,
    step: __m256,
) -> u32 {
    let block_len = (end - x) as u32;
    let sx0 = coordinate(x, ax, bx);
    let sx1 = coordinate(end - 1, ax, bx);
    let sy0 = coordinate(x, ay, by);
    let sy1 = coordinate(end - 1, ay, by);
    if let Some(value) = classify_block(tiles, sw, sh, stride, sx0, sx1, sy0, sy1) {
        let ones = mask64.count_ones();
        return if value == 0 { ones } else { block_len - ones };
    }
    let mut total = 0u32;
    let mut sub_x = x;
    let mut cur_sx0 = sx0;
    let mut cur_sy0 = sy0;
    while sub_x < end {
        let sub_end = (sub_x + SUB_BLOCK_WIDTH).min(end);
        let sub_len = (sub_end - sub_x) as u32;
        let shift = (sub_x - x) as u32;
        let sub_mask = if sub_len == 16 {
            ((mask64 >> shift) & 0xFFFF) as u32
        } else {
            ((mask64 >> shift) & ((1u64 << sub_len) - 1)) as u32
        };
        let (sub_sx1, sub_sy1) = if sub_end == end {
            (sx1, sy1)
        } else {
            (coordinate(sub_end - 1, ax, bx), coordinate(sub_end - 1, ay, by))
        };
        if sub_len >= 8 {
            if let Some(value) =
                classify_block(tiles, sw, sh, stride, cur_sx0, sub_sx1, cur_sy0, sub_sy1)
            {
                let ones = sub_mask.count_ones();
                total += if value == 0 { ones } else { sub_len - ones };
                sub_x = sub_end;
                if sub_x < end {
                    cur_sx0 = coordinate(sub_x, ax, bx);
                    cur_sy0 = coordinate(sub_x, ay, by);
                }
                continue;
            }
        }
        let mut cx = sub_x;
        let mut cols = _mm256_add_ps(_mm256_set1_ps(cx as f32), lanes);
        if cur_sy0 == sub_sy1
            && (cur_sy0 as u32) < (sh as u32)
            && (cur_sx0 as u32) < (sw as u32)
            && (sub_sx1 as u32) < (sw as u32)
        {
            if PACKED {
                let bit_row = source.add((cur_sy0 as usize) * bit_row_stride);
                let min_sx = cur_sx0.min(sub_sx1);
                let max_sx = cur_sx0.max(sub_sx1);
                let base_byte = (min_sx as usize) >> 3;
                if (max_sx as usize) - (base_byte << 3) < 32 {
                    let word = bit_row.add(base_byte).cast::<u32>().read_unaligned();
                    let word_vec = _mm256_set1_epi32(word as i32);
                    let base_bit = _mm256_set1_epi32((base_byte << 3) as i32);
                    while cx + 8 <= sub_end {
                        let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
                        let rel = _mm256_sub_epi32(sx, base_bit);
                        let bits = _mm256_slli_epi32(_mm256_srlv_epi32(word_vec, rel), 31);
                        let src_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(bits)) as u32) & 0xFF;
                        let t8 = (sub_mask >> ((cx - sub_x) as u32)) & 0xFF;
                        total += (src_bits ^ t8).count_ones();
                        cols = _mm256_add_ps(cols, step);
                        cx += 8;
                    }
                    while cx < sub_end {
                        let sx = coordinate(cx, ax, bx);
                        let sv = (word >> ((sx as usize) - (base_byte << 3))) & 1;
                        let tv = (sub_mask >> ((cx - sub_x) as u32)) & 1;
                        total += sv ^ tv;
                        cx += 1;
                    }
                } else {
                    let seven = _mm256_set1_epi32(7);
                    while cx + 8 <= sub_end {
                        let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
                        let byte_idx = _mm256_srli_epi32(sx, 3);
                        let bit_pos = _mm256_and_si256(sx, seven);
                        let samples = _mm256_i32gather_epi32::<1>(bit_row.cast(), byte_idx);
                        let bits = _mm256_slli_epi32(_mm256_srlv_epi32(samples, bit_pos), 31);
                        let src_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(bits)) as u32) & 0xFF;
                        let t8 = (sub_mask >> ((cx - sub_x) as u32)) & 0xFF;
                        total += (src_bits ^ t8).count_ones();
                        cols = _mm256_add_ps(cols, step);
                        cx += 8;
                    }
                    while cx < sub_end {
                        let sx = coordinate(cx, ax, bx) as usize;
                        let sv = ((*bit_row.add(sx >> 3) >> (sx & 7)) & 1) as u32;
                        let tv = (sub_mask >> ((cx - sub_x) as u32)) & 1;
                        total += sv ^ tv;
                        cx += 1;
                    }
                }
            } else {
                let src_row = source.add((cur_sy0 * sw) as usize);
                while cx + 8 <= sub_end {
                    let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
                    let samples = _mm256_i32gather_epi32::<1>(src_row.cast(), sx);
                    let eq_one = _mm256_cmpeq_epi32(_mm256_and_si256(samples, mask255), one32);
                    let src_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(eq_one)) as u32) & 0xFF;
                    let t8 = (sub_mask >> ((cx - sub_x) as u32)) & 0xFF;
                    total += (src_bits ^ t8).count_ones();
                    cols = _mm256_add_ps(cols, step);
                    cx += 8;
                }
                while cx < sub_end {
                    let sx = coordinate(cx, ax, bx);
                    let sv = *src_row.add(sx as usize) as u32;
                    let tv = (sub_mask >> ((cx - sub_x) as u32)) & 1;
                    total += sv ^ tv;
                    cx += 1;
                }
            }
        } else {
            while cx + 8 <= sub_end {
                let sx = round_coordinates(_mm256_fmadd_ps(cols, vx, vbx));
                let sy = round_coordinates(_mm256_fmadd_ps(cols, vy, vby));
                let t8 = (sub_mask >> ((cx - sub_x) as u32)) & 0xFF;
                total += if PACKED {
                    mismatch8_packed(source, t8, sx, sy, width, height, bit_stride_vec)
                } else {
                    mismatch8_bits(source, t8, sx, sy, width, height)
                };
                cols = _mm256_add_ps(cols, step);
                cx += 8;
            }
            while cx < sub_end {
                let tv = ((sub_mask >> ((cx - sub_x) as u32)) & 1) as u8;
                let sx = coordinate(cx, ax, bx);
                let sy = coordinate(cx, ay, by);
                total += if PACKED {
                    pixel_loss_packed(source, sw, sh, bit_row_stride, sx, sy, tv)
                } else {
                    pixel_loss(source, sw, sh, sx, sy, tv)
                };
                cx += 1;
            }
        }
        sub_x = sub_end;
        if sub_x < end {
            cur_sx0 = coordinate(sub_x, ax, bx);
            cur_sy0 = coordinate(sub_x, ay, by);
        }
    }
    total
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_affine_block_masks_impl<const PACKED: bool>(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    inverse: *const f32,
    rois: *const i32,
    count: usize,
    output: *mut u32,
) {
    const BAND_ROWS: i32 = 8;
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let stride = (sw as usize).div_ceil(TILE_X) + 1;
    let bit_row_stride = (sw as usize).div_ceil(8);
    let bit_stride_vec = _mm256_set1_epi32((bit_row_stride * 8) as i32);
    let ax = _mm_set_ss(a);
    let ay = _mm_set_ss(d);
    let vx = _mm256_set1_ps(a);
    let vy = _mm256_set1_ps(d);
    let width = _mm256_set1_epi32(sw);
    let height = _mm256_set1_epi32(sh);
    let mask255 = _mm256_set1_epi32(255);
    let one32 = _mm256_set1_epi32(1);
    let lanes = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
    let step = _mm256_set1_ps(8.);
    let vector_end = tw / 16 * 16;
    let mut roi_block_base = 0usize;
    for index in 0..count {
        let [left, top, right, bottom] = rois.add(index * 4).cast::<[i32; 4]>().read();
        let vector_right = right.min(vector_end);
        let blocks_per_row = if left < vector_right {
            ((vector_right - left + BLOCK_WIDTH - 1) / BLOCK_WIDTH) as usize
        } else {
            0usize
        };
        let mut total = 0u32;
        if blocks_per_row > 0 {
            let mut y = top;
            while y < bottom {
                let band_end = (y + BAND_ROWS).min(bottom);
                let band_h = (band_end - y) as usize;
                let band_base = roi_block_base + ((y - top) as usize) * blocks_per_row;
                if band_h >= 2 {
                    let y0_bx = _mm_set_ss((y as f32) * b + c);
                    let y0_by = _mm_set_ss((y as f32) * e + f);
                    let y1 = band_end - 1;
                    let y1_bx = _mm_set_ss((y1 as f32) * b + c);
                    let y1_by = _mm_set_ss((y1 as f32) * e + f);
                    for b_idx in 0..blocks_per_row {
                        let bx0 = left + (b_idx as i32) * BLOCK_WIDTH;
                        let bx1 = (bx0 + BLOCK_WIDTH).min(vector_right);
                        let blen = (bx1 - bx0) as u32;
                        let sx_tl = coordinate(bx0, ax, y0_bx);
                        let sx_tr = coordinate(bx1 - 1, ax, y0_bx);
                        let sx_bl = coordinate(bx0, ax, y1_bx);
                        let sx_br = coordinate(bx1 - 1, ax, y1_bx);
                        let sy_tl = coordinate(bx0, ay, y0_by);
                        let sy_tr = coordinate(bx1 - 1, ay, y0_by);
                        let sy_bl = coordinate(bx0, ay, y1_by);
                        let sy_br = coordinate(bx1 - 1, ay, y1_by);
                        let min_sx = sx_tl.min(sx_tr).min(sx_bl.min(sx_br));
                        let max_sx = sx_tl.max(sx_tr).max(sx_bl.max(sx_br));
                        let min_sy = sy_tl.min(sy_tr).min(sy_bl.min(sy_br));
                        let max_sy = sy_tl.max(sy_tr).max(sy_bl.max(sy_br));
                        if let Some(val) =
                            classify_block(tiles, sw, sh, stride, min_sx, max_sx, min_sy, max_sy)
                        {
                            let mut ones = 0u32;
                            let mut ptr = target_masks.add(band_base + b_idx);
                            for _ in 0..band_h {
                                ones += (*ptr).count_ones();
                                ptr = ptr.add(blocks_per_row);
                            }
                            total += if val == 0 {
                                ones
                            } else {
                                blen * (band_h as u32) - ones
                            };
                        } else {
                            for r in 0..band_h {
                                let ry = y + (r as i32);
                                let r_bx = _mm_set_ss((ry as f32) * b + c);
                                let r_by = _mm_set_ss((ry as f32) * e + f);
                                let r_vbx = _mm256_set1_ps((ry as f32) * b + c);
                                let r_vby = _mm256_set1_ps((ry as f32) * e + f);
                                let mask64 = *target_masks.add(band_base + r * blocks_per_row + b_idx);
                                total += score_single_row_block::<PACKED>(
                                    source, sw, sh, bit_row_stride, bit_stride_vec, tiles, stride,
                                    mask64, bx0, bx1, ax, ay, r_bx, r_by, vx, vy, r_vbx, r_vby,
                                    width, height, mask255, one32, lanes, step,
                                );
                            }
                        }
                    }
                } else {
                    let r_bx = _mm_set_ss((y as f32) * b + c);
                    let r_by = _mm_set_ss((y as f32) * e + f);
                    let r_vbx = _mm256_set1_ps((y as f32) * b + c);
                    let r_vby = _mm256_set1_ps((y as f32) * e + f);
                    for b_idx in 0..blocks_per_row {
                        let bx0 = left + (b_idx as i32) * BLOCK_WIDTH;
                        let bx1 = (bx0 + BLOCK_WIDTH).min(vector_right);
                        let mask64 = *target_masks.add(band_base + b_idx);
                        total += score_single_row_block::<PACKED>(
                            source, sw, sh, bit_row_stride, bit_stride_vec, tiles, stride,
                            mask64, bx0, bx1, ax, ay, r_bx, r_by, vx, vy, r_vbx, r_vby,
                            width, height, mask255, one32, lanes, step,
                        );
                    }
                }
                y = band_end;
            }
            roi_block_base += ((bottom - top) as usize) * blocks_per_row;
        }
        let tail_start = left.max(vector_right);
        if tail_start < right {
            for y in top..bottom {
                let row = target.add((y * tw) as usize);
                let row_x = y as f32 * b;
                let row_y = y as f32 * e;
                let mut x = tail_start;
                while x < right {
                    let sx = round_coordinate(_mm_set_ss(((x as f32) * a + row_x) + c));
                    let sy = round_coordinate(_mm_set_ss(((x as f32) * d + row_y) + f));
                    let tv = *row.add(x as usize);
                    total += if PACKED {
                        pixel_loss_packed(source, sw, sh, bit_row_stride, sx, sy, tv)
                    } else {
                        pixel_loss(source, sw, sh, sx, sy, tv)
                    };
                    x += 1;
                }
            }
        }
        output.add(index).write(total);
    }
}

/// # Safety
/// Hierarchical (64x8 2D band) -> 64 -> 16 -> 8 exact scorer using prepacked 64-bit target masks.
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn score_affine_block_masks(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    inverse: *const f32,
    rois: *const i32,
    count: usize,
    output: *mut u32,
) {
    score_affine_block_masks_impl::<false>(
        source, sw, sh, target, tw, tiles, target_masks, inverse, rois, count, output,
    );
}

/// # Safety
/// Same as `score_affine_block_masks`, but `source_bits` is 1-bit-per-pixel packed
/// from `build_affine_block_masks_packed` (`sh * ceil(sw / 8) + 4` bytes).
#[no_mangle]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn score_affine_block_masks_packed(
    source_bits: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    inverse: *const f32,
    rois: *const i32,
    count: usize,
    output: *mut u32,
) {
    score_affine_block_masks_impl::<true>(
        source_bits, sw, sh, target, tw, tiles, target_masks, inverse, rois, count, output,
    );
}


/// Branch-and-bound bounded variant of `score_affine_block_masks` for pattern search.
///
/// Visits ROIs in `roi_order[0..count]` and aborts as soon as the accumulated
/// normalized mismatch strictly exceeds `max_sum_zones`. When it returns `true`,
/// `counts[index]` holds the exact mismatch count for every ROI (identical to
/// `score_affine_block_masks`).
///
/// # Safety
/// Same buffer requirements as `score_affine_block_masks`; `roi_order` must be
/// a permutation of `0..count` and `roi_block_bases[i]` must match the layout
/// built by `build_affine_block_masks`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn score_affine_block_masks_bounded<const PACKED: bool>(
    source: *const u8,
    sw: i32,
    sh: i32,
    target: *const u8,
    tw: i32,
    tiles: *const u64,
    target_masks: *const u64,
    inverse: *const f32,
    rois: *const i32,
    roi_order: &[usize; 16],
    roi_block_bases: &[usize; 16],
    areas: &[f64; 16],
    count: usize,
    max_sum_zones: f64,
    counts: &mut [u32; 16],
) -> bool {
    const BAND_ROWS: i32 = 8;
    if max_sum_zones <= 0.0 {
        return false;
    }
    let [a, b, c, d, e, f] = inverse.cast::<[f32; 6]>().read();
    let stride = (sw as usize).div_ceil(TILE_X) + 1;
    let bit_row_stride = (sw as usize).div_ceil(8);
    let bit_stride_vec = _mm256_set1_epi32((bit_row_stride * 8) as i32);
    let ax = _mm_set_ss(a);
    let ay = _mm_set_ss(d);
    let vx = _mm256_set1_ps(a);
    let vy = _mm256_set1_ps(d);
    let width = _mm256_set1_epi32(sw);
    let height = _mm256_set1_epi32(sh);
    let mask255 = _mm256_set1_epi32(255);
    let one32 = _mm256_set1_epi32(1);
    let lanes = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
    let step = _mm256_set1_ps(8.);
    let vector_end = tw / 16 * 16;

    let mut sum_zones = 0.0f64;
    for k in 0..count {
        let rem = max_sum_zones - sum_zones;
        if rem <= 0.0 {
            return false;
        }
        let index = *roi_order.get_unchecked(k);
        let area = *areas.get_unchecked(index);
        let limit_f = rem * area;
        let max_allowed = if !limit_f.is_finite() || limit_f >= ((u32::MAX - 2) as f64) {
            u32::MAX
        } else {
            (limit_f as u32).saturating_add(1)
        };
        let [left, top, right, bottom] = rois.add(index * 4).cast::<[i32; 4]>().read();
        let vector_right = right.min(vector_end);
        let blocks_per_row = if left < vector_right {
            ((vector_right - left + BLOCK_WIDTH - 1) / BLOCK_WIDTH) as usize
        } else {
            0usize
        };
        let roi_block_base = *roi_block_bases.get_unchecked(index);
        let mut total = 0u32;
        if blocks_per_row > 0 {
            let mut y = top;
            while y < bottom {
                let band_end = (y + BAND_ROWS).min(bottom);
                let band_h = (band_end - y) as usize;
                let band_base = roi_block_base + ((y - top) as usize) * blocks_per_row;
                if band_h >= 2 {
                    let y0_bx = _mm_set_ss((y as f32) * b + c);
                    let y0_by = _mm_set_ss((y as f32) * e + f);
                    let y1 = band_end - 1;
                    let y1_bx = _mm_set_ss((y1 as f32) * b + c);
                    let y1_by = _mm_set_ss((y1 as f32) * e + f);
                    for b_idx in 0..blocks_per_row {
                        let bx0 = left + (b_idx as i32) * BLOCK_WIDTH;
                        let bx1 = (bx0 + BLOCK_WIDTH).min(vector_right);
                        let blen = (bx1 - bx0) as u32;
                        let sx_tl = coordinate(bx0, ax, y0_bx);
                        let sy_tl = coordinate(bx0, ay, y0_by);
                        let sx_tr = coordinate(bx1 - 1, ax, y0_bx);
                        let sy_tr = coordinate(bx1 - 1, ay, y0_by);
                        let sx_bl = coordinate(bx0, ax, y1_bx);
                        let sy_bl = coordinate(bx0, ay, y1_by);
                        let sx_br = coordinate(bx1 - 1, ax, y1_bx);
                        let sy_br = coordinate(bx1 - 1, ay, y1_by);
                        let min_sx = sx_tl.min(sx_tr).min(sx_bl).min(sx_br);
                        let max_sx = sx_tl.max(sx_tr).max(sx_bl).max(sx_br);
                        let min_sy = sy_tl.min(sy_tr).min(sy_bl).min(sy_br);
                        let max_sy = sy_tl.max(sy_tr).max(sy_bl).max(sy_br);
                        if let Some(val) =
                            classify_block(tiles, sw, sh, stride, min_sx, max_sx, min_sy, max_sy)
                        {
                            let mut ones = 0u32;
                            let mut ptr = target_masks.add(band_base + b_idx);
                            for _ in 0..band_h {
                                ones += (*ptr).count_ones();
                                ptr = ptr.add(blocks_per_row);
                            }
                            total += if val == 0 {
                                ones
                            } else {
                                blen * (band_h as u32) - ones
                            };
                        } else {
                            for r in 0..band_h {
                                let ry = y + (r as i32);
                                let r_bx = _mm_set_ss((ry as f32) * b + c);
                                let r_by = _mm_set_ss((ry as f32) * e + f);
                                let r_vbx = _mm256_set1_ps((ry as f32) * b + c);
                                let r_vby = _mm256_set1_ps((ry as f32) * e + f);
                                let mask64 = *target_masks.add(band_base + r * blocks_per_row + b_idx);
                                total += score_single_row_block::<PACKED>(
                                    source, sw, sh, bit_row_stride, bit_stride_vec, tiles, stride,
                                    mask64, bx0, bx1, ax, ay, r_bx, r_by, vx, vy, r_vbx, r_vby,
                                    width, height, mask255, one32, lanes, step,
                                );
                            }
                        }
                    }
                } else {
                    let r_bx = _mm_set_ss((y as f32) * b + c);
                    let r_by = _mm_set_ss((y as f32) * e + f);
                    let r_vbx = _mm256_set1_ps((y as f32) * b + c);
                    let r_vby = _mm256_set1_ps((y as f32) * e + f);
                    for b_idx in 0..blocks_per_row {
                        let bx0 = left + (b_idx as i32) * BLOCK_WIDTH;
                        let bx1 = (bx0 + BLOCK_WIDTH).min(vector_right);
                        let mask64 = *target_masks.add(band_base + b_idx);
                        total += score_single_row_block::<PACKED>(
                            source, sw, sh, bit_row_stride, bit_stride_vec, tiles, stride,
                            mask64, bx0, bx1, ax, ay, r_bx, r_by, vx, vy, r_vbx, r_vby,
                            width, height, mask255, one32, lanes, step,
                        );
                    }
                }
                if total > max_allowed {
                    return false;
                }
                y = band_end;
            }
        }
        let tail_start = left.max(vector_right);
        if tail_start < right {
            for y in top..bottom {
                let row = target.add((y * tw) as usize);
                let row_x = y as f32 * b;
                let row_y = y as f32 * e;
                let mut x = tail_start;
                while x < right {
                    let sx = round_coordinate(_mm_set_ss(((x as f32) * a + row_x) + c));
                    let sy = round_coordinate(_mm_set_ss(((x as f32) * d + row_y) + f));
                    let tv = *row.add(x as usize);
                    total += if PACKED {
                        pixel_loss_packed(source, sw, sh, bit_row_stride, sx, sy, tv)
                    } else {
                        pixel_loss(source, sw, sh, sx, sy, tv)
                    };
                    x += 1;
                }
                if total > max_allowed {
                    return false;
                }
            }
        }
        *counts.get_unchecked_mut(index) = total;
        sum_zones += (total as f64) / area;
    }
    true
}
