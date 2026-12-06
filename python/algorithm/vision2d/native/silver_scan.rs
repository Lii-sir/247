#![no_std]

#[no_mangle]
pub static _fltused: i32 = 0;

/// Count foreground pixels and write the flat indices outside the rectangle.
///
/// # Safety
/// `mask` contains width * height bytes. The half-open rectangle is within
/// the image. `outside` can hold one index for every pixel outside it, and
/// `silver_count` points to a writable usize.
#[no_mangle]
pub unsafe extern "C" fn scan_silver_rectangle(
    mask: *const u8,
    width: usize,
    height: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    outside: *mut usize,
    silver_count: *mut usize,
) -> usize {
    let mut total_inside = 0;
    let mut total_outside = 0;
    for y in 0..height {
        let base = y * width;
        let (left, right) = if y >= y0 && y < y1 { (x0, x1) } else { (width, width) };
        for x in 0..left {
            if *mask.add(base + x) != 0 {
                outside.add(total_outside).write(base + x);
                total_outside += 1;
            }
        }
        for x in left..right {
            total_inside += usize::from(*mask.add(base + x) != 0);
        }
        for x in right..width {
            if *mask.add(base + x) != 0 {
                outside.add(total_outside).write(base + x);
                total_outside += 1;
            }
        }
    }
    silver_count.write(total_inside + total_outside);
    total_outside
}

/// Scan the 4 rectangular border strips around a chip bbox and bin ring pixels into
/// `sector_count` (even, >= 4) angular sectors using exact 2D cross-product binary search.
///
/// # Safety
/// `chip`, `silver`, `occlusion` each contain `width * height` bytes (0 or non-zero).
/// `cos_table`, `sin_table` have length `sector_count`.
/// `ring_counts`, `silver_counts`, `occ_counts`, `cov_counts` have length `sector_count`
/// and are zero-initialized by the caller.
#[no_mangle]
pub unsafe extern "C" fn scan_silver_continuity_strips(
    chip: *const u8,
    silver: *const u8,
    occlusion: *const u8,
    width: usize,
    outer_x1: usize,
    outer_y1: usize,
    outer_x2: usize,
    outer_y2: usize,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    cx: f64,
    cy: f64,
    sector_count: usize,
    cos_table: *const f64,
    sin_table: *const f64,
    ring_counts: *mut u32,
    silver_counts: *mut u32,
    occ_counts: *mut u32,
    cov_counts: *mut u32,
) -> usize {
    let half = sector_count / 2;
    let strips: [(usize, usize, usize, usize); 4] = [
        (outer_y1, y1, outer_x1, outer_x2),
        (y2, outer_y2, outer_x1, outer_x2),
        (y1, y2, outer_x1, x1),
        (y1, y2, x2, outer_x2),
    ];
    let mut total_ring: usize = 0;
    for &(sy0, sy1, sx0, sx1) in &strips {
        if sy0 >= sy1 || sx0 >= sx1 {
            continue;
        }
        for y in sy0..sy1 {
            let dy = (y as f64) - cy;
            let row = y * width;
            for x in sx0..sx1 {
                let idx = row + x;
                if *chip.add(idx) != 0 {
                    continue;
                }
                let dx = (x as f64) - cx;
                let sec = if dy == 0.0 {
                    if dx < 0.0 { half } else { 0 }
                } else {
                    let (mut lo, mut hi) = if dy > 0.0 { (0usize, half) } else { (half, sector_count) };
                    while lo + 1 < hi {
                        let mid = (lo + hi) >> 1;
                        let cross = (*cos_table.add(mid)) * dy - (*sin_table.add(mid)) * dx;
                        if cross >= 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                *ring_counts.add(sec) += 1;
                let s = (*silver.add(idx) != 0) as u32;
                let o = (*occlusion.add(idx) != 0) as u32;
                *silver_counts.add(sec) += s;
                *occ_counts.add(sec) += o;
                *cov_counts.add(sec) += s | o;
                total_ring += 1;
            }
        }
    }
    total_ring
}
