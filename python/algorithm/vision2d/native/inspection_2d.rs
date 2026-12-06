//! CPU inspection kernels. Buffers are owned by the caller; no global scratch,
//! allocation, threads, or dependency on a particular Python/OpenCV version.
#![no_std]

use core::arch::x86_64::*;

#[no_mangle]
pub static _fltused: i32 = 0;

#[no_mangle]
pub extern "C" fn inspection_2d_abi_version() -> u32 {
    1
}

fn has_avx2() -> bool {
    // SAFETY: CPUID is available on x64. XGETBV is used only when OSXSAVE is
    // advertised; AVX2 code also requires the OS to preserve YMM registers.
    unsafe {
        let features = __cpuid(1);
        features.ecx & (1 << 23) != 0
            && features.ecx & (1 << 27) != 0
            && features.ecx & (1 << 28) != 0
            && _xgetbv(0) & 6 == 6
            && __cpuid_count(7, 0).ebx & (1 << 5) != 0
    }
}

/// # Safety
/// CPU/OS support AVX2 and data has length readable bytes.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn byte_stats(data: *const u8, length: usize) -> (usize, usize, usize) {
    let (mut count, mut left, mut right, mut x) = (0, length, 0, 0);
    // SAFETY: full vector loads stay within the supplied readable row.
    unsafe {
        while x + 32 <= length {
            let value = _mm256_loadu_si256(data.add(x).cast());
            let bits =
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(value, _mm256_setzero_si256())) as u32);
            if bits != 0 {
                count += bits.count_ones() as usize;
                left = left.min(x + bits.trailing_zeros() as usize);
                right = x + 32 - bits.leading_zeros() as usize;
            }
            x += 32;
        }
        while x < length {
            if *data.add(x) != 0 {
                count += 1;
                left = left.min(x);
                right = x + 1;
            }
            x += 1;
        }
    }
    (count, left, right)
}

/// # Safety
/// CPU/OS support AVX2; input and output each contain length accessible bytes.
#[target_feature(enable = "avx2")]
unsafe fn union_row(input: *const u8, output: *mut u8, length: usize) {
    let mut x = 0;
    // SAFETY: vector and scalar accesses stay inside each validated row.
    unsafe {
        while x + 32 <= length {
            let input = _mm256_loadu_si256(input.add(x).cast());
            let old = _mm256_loadu_si256(output.add(x).cast());
            let binary = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(input, _mm256_setzero_si256()),
                _mm256_set1_epi8(1),
            );
            _mm256_storeu_si256(output.add(x).cast(), _mm256_or_si256(old, binary));
            x += 32;
        }
        while x < length {
            *output.add(x) |= u8::from(*input.add(x) != 0);
            x += 1;
        }
    }
}

/// # Safety
/// AVX2 is available and the input/output buffers each hold length bytes.
#[target_feature(enable = "avx2")]
unsafe fn rank_row(input: *const u8, output: *mut u8, length: usize, rank: u8) {
    let mut x = 0;
    // SAFETY: loads and stores stay within the supplied row buffers.
    unsafe {
        while x + 32 <= length {
            let value = _mm256_loadu_si256(input.add(x).cast());
            let zero = _mm256_cmpeq_epi8(value, _mm256_setzero_si256());
            let previous = _mm256_loadu_si256(output.add(x).cast());
            let next = _mm256_or_si256(
                _mm256_and_si256(previous, zero),
                _mm256_andnot_si256(zero, _mm256_set1_epi8(rank as i8)),
            );
            _mm256_storeu_si256(output.add(x).cast(), next);
            x += 32;
        }
        while x < length {
            if *input.add(x) != 0 {
                *output.add(x) = rank;
            }
            x += 1;
        }
    }
}

#[repr(C)]
pub struct Mask {
    data: *const u8,
    width: usize,
    height: usize,
    row: isize,
    column: isize,
}

impl Mask {
    fn at(&self, x: usize, y: usize) -> bool {
        // SAFETY: the Python bridge validates dimensions/strides and retains
        // the ndarray owner for the entire synchronous call, including views.
        unsafe {
            *self
                .data
                .offset(y as isize * self.row + x as isize * self.column)
                != 0
        }
    }

    fn global(&self, x: i64, y: i64, mx: i64, my: i64) -> bool {
        x >= mx
            && y >= my
            && x - mx < self.width as i64
            && y - my < self.height as i64
            && self.at((x - mx) as usize, (y - my) as usize)
    }

    fn stats(&self) -> [usize; 5] {
        let (mut area, mut left, mut top, mut right, mut bottom) =
            (0, self.width, self.height, 0, 0);
        let vector = self.column == 1 && has_avx2();
        for y in 0..self.height {
            if vector {
                // SAFETY: runtime feature check and descriptor validate this row.
                let (count, first, last) =
                    unsafe { byte_stats(self.data.offset(y as isize * self.row), self.width) };
                if count != 0 {
                    area += count;
                    left = left.min(first);
                    right = right.max(last);
                    top = top.min(y);
                    bottom = y + 1;
                }
                continue;
            }
            for x in 0..self.width {
                if self.at(x, y) {
                    area += 1;
                    left = left.min(x);
                    top = top.min(y);
                    right = right.max(x + 1);
                    bottom = bottom.max(y + 1);
                }
            }
        }
        if area == 0 {
            [0; 5]
        } else {
            [area, left, top, right - left, bottom - top]
        }
    }
}

/// # Safety
/// `mask` is a valid descriptor and `output` has space for 5 usize values.
#[no_mangle]
pub unsafe extern "C" fn mask_statistics(mask: &Mask, output: *mut usize) {
    // SAFETY: guaranteed by the caller's output buffer contract.
    unsafe { core::ptr::copy_nonoverlapping(mask.stats().as_ptr(), output, 5) };
}

#[repr(C)]
pub struct Patch {
    mask: Mask,
    x: usize,
    y: usize,
}

/// # Safety
/// Patches fit inside the zeroed output, contain valid masks and live for the
/// call. Output has width*height bytes and never aliases the inputs.
#[no_mangle]
pub unsafe extern "C" fn union_patches(
    patches: *const Patch,
    count: usize,
    width: usize,
    output: *mut u8,
) {
    // SAFETY: the bridge supplies a live descriptor array of length count.
    let patches = unsafe { core::slice::from_raw_parts(patches, count) };
    let vector = has_avx2();
    for patch in patches {
        for y in 0..patch.mask.height {
            if vector && patch.mask.column == 1 {
                // SAFETY: validated input/output rows and runtime AVX2 check.
                unsafe {
                    union_row(
                        patch.mask.data.offset(y as isize * patch.mask.row),
                        output.add((patch.y + y) * width + patch.x),
                        patch.mask.width,
                    );
                }
                continue;
            }
            for x in 0..patch.mask.width {
                if patch.mask.at(x, y) {
                    // SAFETY: patch bounds and output capacity are validated.
                    unsafe { output.add((patch.y + y) * width + patch.x + x).write(1) };
                }
            }
        }
    }
}

/// # Safety
/// Patches fit inside the zeroed output of width*height entries; output entries
/// are u8 if rank_bytes is 1 or aligned i32 if it is 4. count fits that dtype.
#[no_mangle]
pub unsafe extern "C" fn rank_patches(
    patches: *const Patch,
    count: usize,
    width: usize,
    rank_bytes: usize,
    output: *mut u8,
) {
    // SAFETY: the bridge retains a valid descriptor array of length count.
    let patches = unsafe { core::slice::from_raw_parts(patches, count) };
    let vector = has_avx2();
    for (index, patch) in patches.iter().enumerate() {
        let rank = index + 1;
        for y in 0..patch.mask.height {
            if vector && rank_bytes == 1 && patch.mask.column == 1 {
                // SAFETY: patch bounds, output byte width and CPU were checked.
                unsafe {
                    rank_row(
                        patch.mask.data.offset(y as isize * patch.mask.row),
                        output.add((patch.y + y) * width + patch.x),
                        patch.mask.width,
                        rank as u8,
                    );
                }
                continue;
            }
            for x in 0..patch.mask.width {
                if patch.mask.at(x, y) {
                    let offset = (patch.y + y) * width + patch.x + x;
                    // SAFETY: output capacity and dtype/alignment are validated.
                    unsafe {
                        if rank_bytes == 1 {
                            output.add(offset).write(rank as u8);
                        } else {
                            output.add(offset * 4).cast::<i32>().write(rank as i32);
                        }
                    }
                }
            }
        }
    }
}

/// # Safety
/// boxes has count*4 i64 coordinates; groups has count writable usize entries.
#[no_mangle]
pub unsafe extern "C" fn neighbor_groups(boxes: *const i64, count: usize, groups: *mut usize) {
    // SAFETY: both arrays have the lengths specified in the ABI contract.
    let boxes = unsafe { core::slice::from_raw_parts(boxes.cast::<[i64; 4]>(), count) };
    let groups = unsafe { core::slice::from_raw_parts_mut(groups, count) };
    for (i, a) in boxes.iter().enumerate() {
        let Some(current) = groups.get_mut(i) else {
            return;
        };
        *current = i;
        for (j, b) in boxes.iter().take(i).enumerate() {
            if a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3] {
                let Some(&old) = groups.get(j) else {
                    return;
                };
                let Some(&new) = groups.get(i) else {
                    return;
                };
                for group in groups.iter_mut().take(i) {
                    if *group == old {
                        *group = new;
                    }
                }
            }
        }
    }
}

#[repr(C)]
pub struct Component {
    label: i32,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    output: *mut u8,
    best_rank: usize,
}

/// # Safety
/// All rows and output buffers satisfy materialize_components' contract; AVX2
/// is available. rank_bytes is 1 or 4 (or ranks is null).
#[target_feature(enable = "avx2")]
unsafe fn component_row(
    labels: *const i32,
    ranks: *const u8,
    rank_bytes: usize,
    output: *mut u8,
    length: usize,
    label: i32,
) -> usize {
    let (mut x, mut best) = (0, 0);
    let mut maximum = _mm256_setzero_si256();
    // SAFETY: vector loads, stores and tails all stay within this row.
    unsafe {
        while x + 8 <= length {
            let same = _mm256_cmpeq_epi32(
                _mm256_loadu_si256(labels.add(x).cast()),
                _mm256_set1_epi32(label),
            );
            let packed16 = _mm_packs_epi32(
                _mm256_castsi256_si128(same),
                _mm256_extracti128_si256(same, 1),
            );
            let packed8 = _mm_packs_epi16(packed16, _mm_setzero_si128());
            _mm_storel_epi64(output.add(x).cast(), packed8);
            if !ranks.is_null() {
                let values = if rank_bytes == 1 {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(ranks.add(x).cast()))
                } else {
                    _mm256_loadu_si256(ranks.add(x * 4).cast())
                };
                maximum = _mm256_max_epi32(maximum, _mm256_and_si256(values, same));
            }
            x += 8;
        }
        let mut lanes = [0_i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), maximum);
        for value in lanes {
            best = best.max(value as usize);
        }
        while x < length {
            let on = *labels.add(x) == label;
            *output.add(x) = if on { 255 } else { 0 };
            if on && !ranks.is_null() {
                let value = if rank_bytes == 1 {
                    *ranks.add(x) as usize
                } else {
                    *ranks.add(x * 4).cast::<i32>() as usize
                };
                best = best.max(value);
            }
            x += 1;
        }
    }
    best
}

/// # Safety
/// Labels/ranks are contiguous arrays with the given width, descriptors refer
/// to valid label regions and each output owns width*height writable bytes.
/// ranks is null or an i32 array of the same shape as labels.
#[no_mangle]
pub unsafe extern "C" fn materialize_components(
    labels: *const i32,
    ranks: *const u8,
    rank_bytes: usize,
    width: usize,
    components: *mut Component,
    count: usize,
) {
    // SAFETY: the descriptor array lives for this call and is not shared mutably.
    let components = unsafe { core::slice::from_raw_parts_mut(components, count) };
    let vector = has_avx2();
    for item in components {
        let mut best = 0;
        for y in 0..item.height {
            if vector {
                let index = (item.y + y) * width + item.x;
                // SAFETY: component regions validated by the bridge, runtime AVX2 check.
                best = best.max(unsafe {
                    component_row(
                        labels.add(index),
                        if ranks.is_null() {
                            ranks
                        } else {
                            ranks.add(index * rank_bytes)
                        },
                        rank_bytes,
                        item.output.add(y * item.width),
                        item.width,
                        item.label,
                    )
                });
                continue;
            }
            for x in 0..item.width {
                let index = (item.y + y) * width + item.x + x;
                // SAFETY: input region and compact output capacities are checked by the bridge.
                unsafe {
                    let on = *labels.add(index) == item.label;
                    item.output
                        .add(y * item.width + x)
                        .write(if on { 255 } else { 0 });
                    if on && !ranks.is_null() {
                        let rank = if rank_bytes == 1 {
                            *ranks.add(index) as usize
                        } else {
                            *ranks.add(index * 4).cast::<i32>() as usize
                        };
                        best = best.max(rank);
                    }
                }
            }
        }
        item.best_rank = best;
    }
}

fn overlap(mask: &Mask, mx: i64, my: i64, b: &[i64; 4]) -> usize {
    let mut count = 0;
    let left = b[0].max(mx);
    let right = b[2].min(mx + mask.width as i64);
    if right <= left {
        return 0;
    }
    let vector = mask.column == 1 && has_avx2();
    for y in b[1].max(my)..b[3].min(my + mask.height as i64) {
        if vector {
            // SAFETY: the clipped range is inside the mask and AVX2 is available.
            count += unsafe {
                byte_stats(
                    mask.data
                        .offset((y - my) as isize * mask.row + (left - mx) as isize),
                    (right - left) as usize,
                )
                .0
            };
            continue;
        }
        for x in left..right {
            count += usize::from(mask.global(x, y, mx, my));
        }
    }
    count
}

/// # Safety
/// boxes/output have count*4/count elements and mask is a valid live descriptor.
#[no_mangle]
pub unsafe extern "C" fn roi_counts(
    mask: &Mask,
    mx: i64,
    my: i64,
    boxes: *const i64,
    count: usize,
    output: *mut usize,
) {
    // SAFETY: the bridge verifies array lengths and dtypes.
    let boxes = unsafe { core::slice::from_raw_parts(boxes.cast::<[i64; 4]>(), count) };
    let output = unsafe { core::slice::from_raw_parts_mut(output, count) };
    for (value, b) in output.iter_mut().zip(boxes) {
        *value = overlap(mask, mx, my, b);
    }
}

fn perimeter(index: i64, width: i64, height: i64) -> (i64, i64) {
    if index < width {
        return (index, 0);
    }
    let index = index - width;
    if index < height - 1 {
        return (width - 1, index + 1);
    }
    let index = index - height + 1;
    if index < width - 1 {
        return (width - 2 - index, height - 1);
    }
    (0, height - 2 - (index - width + 1))
}

/// # Safety
/// boxes contains count*4 i64 values and output contains 11 writable i64s.
/// Status: 0 empty, 1 outside, 2 degenerate, 3 ambiguous, 4 insufficient, 5 ports.
#[no_mangle]
pub unsafe extern "C" fn wire_ports(
    mask: &Mask,
    mx: i64,
    my: i64,
    boxes: *const i64,
    count: usize,
    output: *mut i64,
) {
    // SAFETY: array sizes are validated by the bridge.
    let boxes = unsafe { core::slice::from_raw_parts(boxes.cast::<[i64; 4]>(), count) };
    let output = unsafe { core::slice::from_raw_parts_mut(output, 11) };
    output.fill(0);
    if !((0..mask.height).any(|y| (0..mask.width).any(|x| mask.at(x, y)))) {
        return;
    }
    output[0] = 1;
    let (mut selected, mut best) = (0, 0);
    for (i, b) in boxes.iter().enumerate() {
        let pixels = overlap(mask, mx, my, b);
        if pixels > best {
            best = pixels;
            selected = i;
        }
    }
    if best == 0 {
        return;
    }
    output[1] = selected as i64;
    output[2] = best as i64;
    let Some(b) = boxes.get(selected) else {
        return;
    };
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    output[0] = 2;
    if w < 2 || h < 2 {
        return;
    }
    let length = 2 * (w + h) - 4;
    let contact = |i| {
        let (x, y) = perimeter(i, w, h);
        mask.global(b[0] + x, b[1] + y, mx, my)
    };
    let mut runs = 0;
    let mut any = false;
    let mut previous = contact(length - 1);
    for i in 0..length {
        let current = contact(i);
        any |= current;
        if current && !previous {
            if runs < 2 {
                let mut end = i;
                while contact((end + 1) % length) {
                    end = (end + 1) % length;
                }
                let (x0, y0) = perimeter(i, w, h);
                let (x1, y1) = perimeter(end, w, h);
                for (destination, value) in
                    output.iter_mut().skip(3 + runs * 4).zip([x0, y0, x1, y1])
                {
                    *destination = value;
                }
            }
            runs += 1;
        }
        previous = current;
    }
    output[0] = if runs == 2 {
        5
    } else if runs > 2 || (runs == 0 && any) {
        3
    } else {
        4
    };
}

/// # Safety
/// Both mask descriptors have identical shapes and valid readable buffers.
#[no_mangle]
pub extern "C" fn intersection_count(first: &Mask, second: &Mask) -> usize {
    let mut count = 0;
    for y in 0..first.height {
        for x in 0..first.width {
            count += usize::from(first.at(x, y) && second.at(x, y));
        }
    }
    count
}

/// # Safety
/// input/output have count*2 readable i32/writable i64 entries, without aliasing.
#[no_mangle]
pub unsafe extern "C" fn offset_points(
    input: *const i32,
    count: usize,
    ox: i64,
    oy: i64,
    output: *mut i64,
) {
    // SAFETY: caller-provided buffers have the documented lengths and dtypes.
    let input = unsafe { core::slice::from_raw_parts(input, count * 2) };
    let output = unsafe { core::slice::from_raw_parts_mut(output, count * 2) };
    for (point, result) in input
        .as_chunks::<2>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<2>().0.iter_mut())
    {
        result[0] = point[0] as i64 + ox;
        result[1] = point[1] as i64 + oy;
    }
}

/// # Safety
/// corners contains 8 readable f32 entries; output has 2 writable f32 entries.
#[no_mangle]
pub unsafe extern "C" fn chip_long_edge(corners: *const f32, output: *mut f32) {
    // SAFETY: SSE is guaranteed by x64. Reads/writes are within caller-owned
    // buffers. Separate float32 operations match NumPy's multiply/add/sqrt;
    // no fast-math or FMA contraction is enabled.
    unsafe {
        let mut best = -1.0_f32;
        for i in 0..4 {
            let next = (i + 1) % 4;
            let x = *corners.add(next * 2) - *corners.add(i * 2);
            let y = *corners.add(next * 2 + 1) - *corners.add(i * 2 + 1);
            let length = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x * x + y * y)));
            if length > best {
                best = length;
                output.write(x);
                output.add(1).write(y);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_statistics_match_scalar_for_tails_and_all_byte_values() {
        let mut pixels = [0_u8; 161];
        for (i, value) in pixels.iter_mut().enumerate() {
            *value = if i % 7 == 0 { 0 } else { (i % 256) as u8 };
        }
        for size in 0..=pixels.len() {
            let mask = Mask {
                data: pixels.as_ptr(),
                width: size,
                height: 1,
                row: 161,
                column: 1,
            };
            let expected = pixels.iter().take(size).filter(|&&v| v != 0).count();
            assert_eq!(mask.stats()[0], expected);
            if has_avx2() {
                // SAFETY: runtime checked; size is within the stack array.
                assert_eq!(unsafe { byte_stats(pixels.as_ptr(), size).0 }, expected);
            }
        }
    }

    #[test]
    fn grouping_connects_through_a_later_bridge_box() {
        let boxes = [[0_i64, 0, 2, 2], [4, 0, 6, 2], [2, 0, 4, 2], [8, 8, 9, 9]];
        let mut groups = [0_usize; 4];
        // SAFETY: buffers have exactly the ABI's declared lengths.
        unsafe { neighbor_groups(boxes.as_ptr().cast(), 4, groups.as_mut_ptr()) };
        assert_eq!(groups[0], groups[1]);
        assert_eq!(groups[1], groups[2]);
        assert_ne!(groups[2], groups[3]);
    }

    #[test]
    fn materializing_reduces_rank_only_on_the_matching_label() {
        let labels = [1_i32, 2, 1, 0, 2, 1, 0, 1, 1, 2, 0];
        let ranks = [3_u8, 250, 2, 255, 200, 4, 255, 5, 8, 255, 0];
        let mut output = [0_u8; 11];
        let mut item = Component {
            label: 1,
            x: 0,
            y: 0,
            width: 11,
            height: 1,
            output: output.as_mut_ptr(),
            best_rank: 0,
        };
        // SAFETY: label/rank rows and the compact output have length 11.
        unsafe { materialize_components(labels.as_ptr(), ranks.as_ptr(), 1, 11, &mut item, 1) };
        assert_eq!(item.best_rank, 8);
        assert_eq!(output, [255, 0, 255, 0, 0, 255, 0, 255, 255, 0, 0]);
    }

    #[test]
    fn cyclic_perimeter_has_each_corner_once() {
        let expected = [
            (0, 0),
            (1, 0),
            (2, 0),
            (2, 1),
            (2, 2),
            (1, 2),
            (0, 2),
            (0, 1),
        ];
        for (i, point) in expected.iter().enumerate() {
            assert_eq!(perimeter(i as i64, 3, 3), *point);
        }
    }
}
