//! Probability quantization, including NumPy-compatible pairwise summation and
//! the exact introselect tie behavior needed to reproduce `np.argpartition`.

/// NumPy's pairwise summation ordering for a contiguous one-dimensional f64
/// slice.  The ordering is part of the Python reference bitstream definition:
/// for blocks of at most 128 elements it uses eight independent accumulators,
/// combines them as a fixed binary tree, and recursively splits larger inputs
/// at a multiple of eight.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let end = n - (n % 8);
        let mut i = 8usize;
        while i < end {
            r[0] += a[i];
            r[1] += a[i + 1];
            r[2] += a[i + 2];
            r[3] += a[i + 3];
            r[4] += a[i + 4];
            r[5] += a[i + 5];
            r[6] += a[i + 6];
            r[7] += a[i + 7];
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }

    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

#[inline]
fn swap_idx(idx: &mut [usize; 256], a: usize, b: usize) {
    idx.swap(a, b);
}

#[inline]
fn val(v: &[f64; 256], idx: &[usize; 256], pos: usize) -> f64 {
    v[idx[pos]]
}

fn median3_swap(v: &[f64; 256], idx: &mut [usize; 256], low: usize, mid: usize, high: usize) {
    if val(v, idx, high) < val(v, idx, mid) {
        swap_idx(idx, high, mid);
    }
    if val(v, idx, high) < val(v, idx, low) {
        swap_idx(idx, high, low);
    }
    // Move pivot to low.
    if val(v, idx, low) < val(v, idx, mid) {
        swap_idx(idx, low, mid);
    }
    // Move 3-lowest element to low + 1.
    swap_idx(idx, mid, low + 1);
}

/// Select the median of five values using NumPy's fixed comparison network.
/// Returns the median's index relative to `start` after performing the same
/// swaps as NumPy.  Strict less-than comparisons intentionally leave ties in
/// their original positions.
fn median5(v: &[f64; 256], idx: &mut [usize; 256], start: usize) -> usize {
    if val(v, idx, start + 1) < val(v, idx, start) {
        swap_idx(idx, start + 1, start);
    }
    if val(v, idx, start + 4) < val(v, idx, start + 3) {
        swap_idx(idx, start + 4, start + 3);
    }
    if val(v, idx, start + 3) < val(v, idx, start) {
        swap_idx(idx, start + 3, start);
    }
    if val(v, idx, start + 4) < val(v, idx, start + 1) {
        swap_idx(idx, start + 4, start + 1);
    }
    if val(v, idx, start + 2) < val(v, idx, start + 1) {
        swap_idx(idx, start + 2, start + 1);
    }
    if val(v, idx, start + 3) < val(v, idx, start + 2) {
        if val(v, idx, start + 3) < val(v, idx, start + 1) {
            1
        } else {
            3
        }
    } else {
        2
    }
}

fn dumb_select(v: &[f64; 256], idx: &mut [usize; 256], off: usize, num: usize, kth: usize) {
    for i in 0..=kth {
        let mut minpos = off + i;
        let mut minval = val(v, idx, minpos);
        for k in (i + 1)..num {
            let pos = off + k;
            let x = val(v, idx, pos);
            if x < minval {
                minpos = pos;
                minval = x;
            }
        }
        swap_idx(idx, off + i, minpos);
    }
}

/// Hoare-style unguarded partition.  `ll` and `hh` are absolute positions and
/// have the same values as NumPy's variables on entry; both are pre-incremented
/// or pre-decremented inside the scan loops.
fn unguarded_partition(
    v: &[f64; 256],
    idx: &mut [usize; 256],
    pivot: f64,
    mut ll: usize,
    mut hh: usize,
) -> (usize, usize) {
    loop {
        loop {
            ll += 1;
            if !(val(v, idx, ll) < pivot) {
                break;
            }
        }
        loop {
            hh -= 1;
            if !(pivot < val(v, idx, hh)) {
                break;
            }
        }
        if hh < ll {
            break;
        }
        swap_idx(idx, ll, hh);
    }
    (ll, hh)
}

fn median_of_median5(v: &[f64; 256], idx: &mut [usize; 256], off: usize, num: usize) -> usize {
    let nmed = num / 5;
    for i in 0..nmed {
        let subleft = off + i * 5;
        let m = median5(v, idx, subleft);
        swap_idx(idx, subleft + m, off + i);
    }
    if nmed > 2 {
        introselect_range(v, idx, off, nmed, nmed / 2);
    }
    nmed / 2
}

fn introselect_range(v: &[f64; 256], idx: &mut [usize; 256], off: usize, num: usize, kth: usize) {
    let mut low = 0usize;
    let mut high = num - 1;

    // NumPy uses this O(n*kth) algorithm for very small kth.  For a single
    // argpartition call there are no stored previous pivots, so low is zero here.
    if kth < low + 3 {
        dumb_select(v, idx, off + low, high - low + 1, kth - low);
        return;
    }

    let msb = usize::BITS as usize - 1 - num.leading_zeros() as usize;
    let mut depth_limit = msb as isize * 2;

    // Guarantee three elements.
    while low + 1 < high {
        let mut ll = low + 1;
        let mut hh = high;

        if depth_limit > 0 || hh - ll < 5 {
            let mid = low + (high - low) / 2;
            median3_swap(v, idx, off + low, off + mid, off + high);
        } else {
            let mid = ll + median_of_median5(v, idx, off + ll, hh - ll);
            swap_idx(idx, off + mid, off + low);
            // Adapt for the larger partition than med3 pivot.
            ll -= 1;
            hh += 1;
        }
        depth_limit -= 1;

        let pivot = val(v, idx, off + low);
        let (ll_out, hh_out) = unguarded_partition(v, idx, pivot, off + ll, off + hh);
        ll = ll_out - off;
        hh = hh_out - off;

        // Move pivot into position.
        swap_idx(idx, off + low, off + hh);

        if hh >= kth {
            high = hh - 1;
        }
        if hh <= kth {
            low = ll;
        }
    }

    // Two elements.
    if high == low + 1 && val(v, idx, off + high) < val(v, idx, off + low) {
        swap_idx(idx, off + high, off + low);
    }
}

/// Return the index ordering produced by `np.argpartition(values, kth)` for a
/// 256-element f64 array.  Only the ordering through `kth` is normally used.
/// This is a direct port of NumPy's generic integer-index introselect; the
/// strict comparisons and swap network matter when fractional parts tie.
pub fn argpartition256(values: &[f64; 256], kth: usize) -> [usize; 256] {
    debug_assert!(kth < 256);
    let mut idx = [0usize; 256];
    for (i, x) in idx.iter_mut().enumerate() {
        *x = i;
    }
    introselect_range(values, &mut idx, 0, 256, kth);
    idx
}

/// Select and apply largest-remainder increments with a two-level radix
/// selection over monotone keys derived from the fractional parts.  Returns
/// false when the numeric cutoff is tied across the boundary; that case requires
/// NumPy's exact introselect permutation because which tied indices receive mass
/// affects the bitstream.
///
/// The first radix pass was already built while computing the fractions: sixteen
/// coarse buckets cover the high four bits of `floor(frac * 256)`, and a second
/// sixteen-way pass refines the low four bits.  Bucket order is strict for
/// distinct buckets because multiplication by 256 is exact for these finite
/// nonnegative doubles.  Consequently only values in one small fine bucket ever
/// need an exact order-statistic selection.
#[inline]
fn try_apply_unambiguous_remainder(
    frac: &[f64; 256],
    keys: &[u8; 256],
    coarse_heads: &[u16; 16],
    coarse_counts: &[u16; 16],
    coarse_next: &[u16; 256],
    err: u32,
    counts: &mut [u32; 256],
    vals: &mut [f64; 256],
    positions: &mut [u16; 256],
    fine_keys: &mut [u8; 256],
    bucket_values: &mut [f64; 256],
) -> bool {
    const SENTINEL: u16 = u16::MAX;

    // Locate the coarse bucket containing the err-th largest fractional part.
    let mut remaining = err;
    let mut coarse_target = 0usize;
    let mut needed_in_coarse = 0u32;
    for b in (0..16).rev() {
        let c = coarse_counts[b] as u32;
        if remaining > c {
            remaining -= c;
        } else {
            coarse_target = b;
            needed_in_coarse = remaining;
            break;
        }
    }

    // Collect that bucket (almost always about sixteen entries) and build the
    // low-nibble histogram in the same traversal.
    let mut fine_counts = [0u16; 16];
    let mut m = 0usize;
    let mut cur = coarse_heads[coarse_target];
    while cur != SENTINEL {
        let i = cur as usize;
        let fk = keys[i] & 15;
        vals[m] = frac[i];
        positions[m] = i as u16;
        fine_keys[m] = fk;
        fine_counts[fk as usize] += 1;
        m += 1;
        cur = coarse_next[i];
    }

    // Refine to the low-nibble bucket containing the desired order statistic.
    let mut rem = needed_in_coarse;
    let mut fine_target = 0usize;
    let mut needed_in_fine = 0u32;
    for b in (0..16).rev() {
        let c = fine_counts[b] as u32;
        if rem > c {
            rem -= c;
        } else {
            fine_target = b;
            needed_in_fine = rem;
            break;
        }
    }

    // Establish the exact numeric threshold in that fine bucket.  The bucket is
    // normally tiny; use a robust library selection if an unusual input makes it
    // large.  Only values matter here: positions are considered later by direct
    // comparison with the threshold.
    let mut bn = 0usize;
    for j in 0..m {
        if fine_keys[j] as usize == fine_target {
            bucket_values[bn] = vals[j];
            bn += 1;
        }
    }
    debug_assert!(bn >= needed_in_fine as usize);
    let threshold = if bn <= 24 {
        // Insertion sort descending.  Equal values already form contiguous runs
        // and make this effectively linear in the common tied case.
        for i in 1..bn {
            let v = bucket_values[i];
            let mut j = i;
            while j > 0 && bucket_values[j - 1] < v {
                bucket_values[j] = bucket_values[j - 1];
                j -= 1;
            }
            bucket_values[j] = v;
        }
        bucket_values[(needed_in_fine - 1) as usize]
    } else {
        let ascending_index = bn - needed_in_fine as usize;
        let (_, &mut pivot, _) = bucket_values[..bn]
            .select_nth_unstable_by(ascending_index, |a, b| a.partial_cmp(b).unwrap());
        pivot
    };

    // Equal fractional parts have identical keys, so every equal value resides
    // in this same fine bucket.  Count how much of the boundary rank consists
    // of strictly-greater values and how many tied values exist.
    let mut greater_in_fine = 0u32;
    let mut equal_at_threshold = 0u32;
    for &v in &bucket_values[..bn] {
        if v > threshold {
            greater_in_fine += 1;
        } else if v == threshold {
            equal_at_threshold += 1;
        }
    }
    let needed_equal = needed_in_fine - greater_in_fine;
    debug_assert!(needed_equal <= equal_at_threshold);
    if needed_equal < equal_at_threshold {
        return false;
    }

    // The cutoff is untied (or every tied value is selected), so the selection
    // set is independent of NumPy's tie permutation.  Increment all entries in
    // greater coarse buckets, greater fine buckets, and the precise threshold
    // class within the target fine bucket.
    for b in (coarse_target + 1)..16 {
        let mut cur = coarse_heads[b];
        while cur != SENTINEL {
            counts[cur as usize] += 1;
            cur = coarse_next[cur as usize];
        }
    }
    for j in 0..m {
        let fk = fine_keys[j] as usize;
        let v = vals[j];
        if fk > fine_target || (fk == fine_target && v >= threshold) {
            // In the unambiguous case needed_equal == equal_at_threshold, so
            // every value equal to the threshold is indeed selected.  Values in
            // the fine target that are below threshold fail this comparison.
            counts[positions[j] as usize] += 1;
        }
    }
    true
}

#[doc(hidden)]
pub static QUANT_FAST_OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Quantize one 256-way probability vector exactly as matcher.py's
/// `prob_to_counts(..., total=8192)` does.  Every symbol receives one count;
/// the remaining mass is assigned by NumPy-introselect largest remainder.
pub fn prob_to_counts(prob: &[f64; 256], total: u32) -> [u32; 256] {
    assert!(total >= 256, "total must be at least 256");
    let mut p = *prob;
    let s = crate::simd::pairwise_sum256(&p);
    assert!(
        s.is_finite() && s > 0.0,
        "prob must be finite with positive mass"
    );
    if s != 1.0 {
        for x in &mut p {
            *x /= s;
        }
    }

    let extra_total = (total - 256) as f64;
    let mut frac = [0.0f64; 256];
    let mut neg_frac = [0.0f64; 256];
    let mut keys = [0u8; 256];
    let mut counts = [0u32; 256];
    let mut count_sum = 0u32;
    let mut coarse_heads = [u16::MAX; 16];
    let mut coarse_counts = [0u16; 16];
    let mut coarse_next = [0u16; 256];
    let mut radix_vals = [0.0f64; 256];
    let mut radix_positions = [0u16; 256];
    let mut radix_fine_keys = [0u8; 256];
    let mut radix_bucket_values = [0.0f64; 256];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let extra_v = vdupq_n_f64(extra_total);
        let key_scale = vdupq_n_f64(256.0);
        for i in (0..256).step_by(2) {
            let pv = vld1q_f64(p.as_ptr().add(i));
            let raw = vmulq_f64(pv, extra_v);
            let floor = vrndmq_f64(raw);
            let fr = vsubq_f64(raw, floor);
            vst1q_f64(frac.as_mut_ptr().add(i), fr);
            vst1q_f64(neg_frac.as_mut_ptr().add(i), vnegq_f64(fr));

            let floor_int = vcvtmq_s64_f64(floor);
            let key_float = vmulq_f64(fr, key_scale);
            let key_int = vcvtmq_s64_f64(key_float);
            for lane in 0..2 {
                let j = i + lane;
                let key = if lane == 0 {
                    vgetq_lane_s64::<0>(key_int) as usize
                } else {
                    vgetq_lane_s64::<1>(key_int) as usize
                };
                debug_assert!(key < 256);
                keys[j] = key as u8;
                let coarse = key >> 4;
                coarse_next[j] = coarse_heads[coarse];
                coarse_heads[coarse] = j as u16;
                coarse_counts[coarse] += 1;

                let fl = if lane == 0 {
                    vgetq_lane_s64::<0>(floor_int)
                } else {
                    vgetq_lane_s64::<1>(floor_int)
                };
                let c = 1 + fl as u32;
                counts[j] = c;
                count_sum += c;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..256 {
        let raw = p[i] * extra_total;
        let floor = raw.floor();
        frac[i] = raw - floor;
        neg_frac[i] = -frac[i];

        // Multiplication by 256 is exact for these finite fractional parts, so
        // this key is monotone in frac.  It is only a selection accelerator;
        // all equality decisions below use the exact f64 values.
        let key = (frac[i] * 256.0) as usize;
        debug_assert!(key < 256);
        keys[i] = key as u8;
        let coarse = key >> 4;
        coarse_next[i] = coarse_heads[coarse];
        coarse_heads[coarse] = i as u16;
        coarse_counts[coarse] += 1;

        // All raw values are far below u32::MAX for valid normalized input.
        let c = 1 + floor as u32;
        counts[i] = c;
        count_sum += c;
    }

    let err = total - count_sum;
    debug_assert!(err < 256);
    if err != 0 {
        let fast_ok = try_apply_unambiguous_remainder(
            &frac,
            &keys,
            &coarse_heads,
            &coarse_counts,
            &coarse_next,
            err,
            &mut counts,
            &mut radix_vals,
            &mut radix_positions,
            &mut radix_fine_keys,
            &mut radix_bucket_values,
        );
        if fast_ok {
        } else {
            // Ties across the selection boundary are common enough to matter (many
            // byte probabilities are exactly equal), and NumPy's deterministic but
            // permutation-dependent introselect decides which tied bytes receive a
            // remainder count.  Use the exact ported introselect in that case.
            let part = argpartition256(&neg_frac, (err - 1) as usize);
            for &idx in part.iter().take(err as usize) {
                counts[idx] += 1;
            }
        }
    }

    debug_assert_eq!(counts.iter().sum::<u32>(), total);
    debug_assert!(counts.iter().all(|&c| c >= 1));
    counts
}

/// Quantize and convert to codec.py's inclusive cumulative-frequency layout.
pub fn prob_to_cumulative(prob: &[f64; 256], total: u32) -> [u32; 256] {
    let counts = prob_to_counts(prob, total);
    let mut cum = [0u32; 256];
    let mut running = 0u32;
    for i in 0..256 {
        running += counts[i];
        cum[i] = running;
    }
    cum
}

/// Persistent quantization scratch used by the streaming encoder.  Reusing
/// these arrays avoids several kilobytes of per-byte zero initialization and
/// ABI copies; all values that influence output are still rewritten on every
/// call in exactly the same order as the pure reference implementation.
pub struct Quantizer {
    normalized: [f64; 256],
    frac: [f64; 256],
    neg_frac: [f64; 256],
    keys: [u8; 256],
    counts: [u32; 256],
    cumulative: [u32; 256],
    coarse_next: [u16; 256],
    radix_vals: [f64; 256],
    radix_positions: [u16; 256],
    radix_fine_keys: [u8; 256],
    radix_bucket_values: [f64; 256],
}

impl Quantizer {
    pub fn new() -> Self {
        Self {
            normalized: [0.0; 256],
            frac: [0.0; 256],
            neg_frac: [0.0; 256],
            keys: [0; 256],
            counts: [0; 256],
            cumulative: [0; 256],
            coarse_next: [0; 256],
            radix_vals: [0.0; 256],
            radix_positions: [0; 256],
            radix_fine_keys: [0; 256],
            radix_bucket_values: [0.0; 256],
        }
    }

    /// Quantize into the persistent cumulative table and return it.  The result
    /// is bit-identical to `prob_to_cumulative` but valid only until the next call.
    pub fn cumulative<'a>(&'a mut self, prob: &[f64; 256], total: u32) -> &'a [u32; 256] {
        assert!(total >= 256, "total must be at least 256");
        let s = crate::simd::pairwise_sum256(prob);
        assert!(
            s.is_finite() && s > 0.0,
            "prob must be finite with positive mass"
        );
        let p: &[f64; 256] = if s != 1.0 {
            self.normalized.copy_from_slice(prob);
            for x in &mut self.normalized {
                *x /= s;
            }
            &self.normalized
        } else {
            prob
        };

        let extra_total = (total - 256) as f64;
        let mut count_sum = 0u32;
        let mut coarse_heads = [u16::MAX; 16];
        let mut coarse_counts = [0u16; 16];

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let extra_v = vdupq_n_f64(extra_total);
            let key_scale = vdupq_n_f64(256.0);
            for i in (0..256).step_by(2) {
                let pv = vld1q_f64(p.as_ptr().add(i));
                let raw = vmulq_f64(pv, extra_v);
                let floor = vrndmq_f64(raw);
                let fr = vsubq_f64(raw, floor);
                vst1q_f64(self.frac.as_mut_ptr().add(i), fr);
                vst1q_f64(self.neg_frac.as_mut_ptr().add(i), vnegq_f64(fr));

                let floor_int = vcvtmq_s64_f64(floor);
                let key_float = vmulq_f64(fr, key_scale);
                let key_int = vcvtmq_s64_f64(key_float);
                for lane in 0..2 {
                    let j = i + lane;
                    let key = if lane == 0 {
                        vgetq_lane_s64::<0>(key_int) as usize
                    } else {
                        vgetq_lane_s64::<1>(key_int) as usize
                    };
                    keys_write(&mut self.keys, j, key as u8);
                    let coarse = key >> 4;
                    self.coarse_next[j] = coarse_heads[coarse];
                    coarse_heads[coarse] = j as u16;
                    coarse_counts[coarse] += 1;

                    let fl = if lane == 0 {
                        vgetq_lane_s64::<0>(floor_int)
                    } else {
                        vgetq_lane_s64::<1>(floor_int)
                    };
                    let c = 1 + fl as u32;
                    self.counts[j] = c;
                    count_sum += c;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for i in 0..256 {
            let raw = p[i] * extra_total;
            let floor = raw.floor();
            self.frac[i] = raw - floor;
            self.neg_frac[i] = -self.frac[i];
            let key = (self.frac[i] * 256.0) as usize;
            self.keys[i] = key as u8;
            let coarse = key >> 4;
            self.coarse_next[i] = coarse_heads[coarse];
            coarse_heads[coarse] = i as u16;
            coarse_counts[coarse] += 1;
            let c = 1 + floor as u32;
            self.counts[i] = c;
            count_sum += c;
        }

        let err = total - count_sum;
        debug_assert!(err < 256);
        if err != 0 {
            let fast_ok = try_apply_unambiguous_remainder(
                &self.frac,
                &self.keys,
                &coarse_heads,
                &coarse_counts,
                &self.coarse_next,
                err,
                &mut self.counts,
                &mut self.radix_vals,
                &mut self.radix_positions,
                &mut self.radix_fine_keys,
                &mut self.radix_bucket_values,
            );
            if fast_ok {
            } else {
                let part = argpartition256(&self.neg_frac, (err - 1) as usize);
                for &idx in part.iter().take(err as usize) {
                    self.counts[idx] += 1;
                }
            }
        }

        let mut running = 0u32;
        for i in 0..256 {
            running += self.counts[i];
            self.cumulative[i] = running;
        }
        debug_assert_eq!(running, total);
        &self.cumulative
    }
}

// Writing through a tiny inline helper keeps the vector loop from confusing
// field-level borrow splitting on older Rust frontends; it has no semantic role.
#[inline(always)]
fn keys_write(keys: &mut [u8; 256], i: usize, value: u8) {
    keys[i] = value;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_uniform_quantization() {
        let p = [1.0 / 256.0; 256];
        let counts = prob_to_counts(&p, 8192);
        assert!(counts.iter().all(|&c| c == 32));
    }

    #[test]
    fn argpartition_all_equal_matches_numpy_prefix_property() {
        let v = [0.0f64; 256];
        let idx = argpartition256(&v, 100);
        // This is the exact prefix produced by NumPy 2.x's generic introselect
        // for all-equal input at kth=100 (verified against np.argpartition).
        assert_eq!(&idx[..4], &[192, 193, 131, 132]);
    }
}
