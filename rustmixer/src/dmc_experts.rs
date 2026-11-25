//! Reduced deterministic Dynamic Markov Compression (DMC) forest probe.
//!
//! This is a mechanism reimplementation of paq8px v217's `DmcModel` /
//! `DmcForest`, reduced to the part that is conceptually distinct from pipr's
//! fixed-order hashed bit contexts: an adaptive bit-level suffix graph.  A
//! node contains fixed-point zero/one counts and two child links.  There is no
//! probabilistic bit-history state machine and no StateMap side estimator in
//! this reduced probe, so every transition, split, reset, and prediction is
//! deterministic integer arithmetic replayed identically by encoder and
//! decoder.
//!
//! paq8px lineage notes (see `model/DmcModel.cpp` in paq8px v217):
//!
//! * counts are fixed point with 10 fractional bits and decay by 63/64 before
//!   the selected count is incremented by 1.0 (1024 units);
//! * the initial graph is a bytewise order-1 forest: 256 complete 255-node
//!   seven-bit trees whose leaves link to the root of the tree selected by the
//!   completed byte;
//! * after observing a transition with pre-update count `n > threshold`, the
//!   target is cloned when its total count `nn` dominates the transition by
//!   the same threshold (`nn > n + threshold`); clone counts are split in
//!   proportion `n/nn` using deterministic integer division;
//! * the clone inherits both child links, the parent edge is redirected to the
//!   clone, and the cloning threshold is increased very slowly as nodes are
//!   consumed;
//! * paq's raw threshold parameters are small fixed-point units, not whole
//!   observations.  The canonical reduced probe retains that semantics for
//!   thresholds 32/128/512.  In particular the first use of a fresh order-1
//!   edge normally clones immediately; the threshold principally controls
//!   subsequent sharing/splitting pressure.
//!
//! The forest geometry is deliberately reduced: three models rather than
//! paq's ten, 2^19 total nodes per model (including the 65,280-node initial
//! forest), and resets only for the two faster models when paq's graph-full
//! maturity rule fires.  The 512-threshold model is never reset.  At 12 bytes
//! per node this is 6.0 MiB per model / 18.0 MiB for the forest before Rust
//! container overhead.

/// Fixed-point count scale.  Counts are conceptually in units of 1/1024 of an
/// observation and are stored in u16 exactly as in paq8px.
const COUNT_SCALE: u32 = 1024;
const INITIAL_TREES: usize = 256;
const TREE_NODES: usize = 255;
const INITIAL_NODES: usize = INITIAL_TREES * TREE_NODES;

/// Canonical reduced-probe graph capacity per model.  Changing this changes
/// cloning and therefore the bitstream, so it is part of the byte10 DMC feature
/// definition rather than a runtime tuning knob.
pub const DMC_NODE_BITS: usize = 19;
pub const DMC_NODES_PER_MODEL: usize = 1 << DMC_NODE_BITS;

/// Canonical reduced probe thresholds, in paq's raw fixed-point comparison
/// units (not multiplied by COUNT_SCALE).
pub const DMC_THRESHOLDS: [u32; 3] = [32, 128, 512];

#[inline]
fn increment_counter(x: u32, increment: u32) -> u32 {
    // paq8px: x * (1 - 1/64) + increment, with the increment represented in
    // 10 fractional bits.  The recurrence's integer fixed point is 65,473,
    // below u16::MAX, so the u16 representation cannot wrap in normal use.
    (((x << 6) - x) >> 6) + (increment << 10)
}

#[derive(Clone, Copy, Default)]
struct DmcNode {
    nx0: u32,
    nx1: u32,
    c0: u16,
    c1: u16,
}

const _: [(); 12] = [(); core::mem::size_of::<DmcNode>()];

/// One deterministic DMC state graph.  `top` is the first unallocated node;
/// nodes `[0, top)` are live.  The vector length is the hard capacity and is
/// allocated up-front so cloning never performs a memory-layout-changing
/// reallocation in the bit loop.
pub struct DmcModelLite {
    nodes: Vec<DmcNode>,
    top: u32,
    curr: u32,
    threshold: u32,
    threshold_fine: u32,
    extra: u32,
    initial_threshold: u32,
    initial_count: u16,
    resettable: bool,
    pub stat_clones: u64,
    pub stat_full_events: u64,
    pub stat_resets: u64,
}

impl DmcModelLite {
    pub fn new(threshold: u32, resettable: bool) -> Self {
        Self::with_node_bits(threshold, resettable, DMC_NODE_BITS)
    }

    /// Geometry-variable research constructor.  The canonical container feature
    /// uses `node_bits = DMC_NODE_BITS`; other capacities are raw-stream
    /// ablations because cloning behavior and therefore the bitstream change.
    pub fn with_node_bits(threshold: u32, resettable: bool, node_bits: usize) -> Self {
        assert!((17..=19).contains(&node_bits));
        let capacity = 1usize << node_bits;
        assert!(capacity > INITIAL_NODES);
        let mut out = Self {
            nodes: vec![DmcNode::default(); capacity],
            top: 0,
            curr: 0,
            threshold,
            threshold_fine: threshold << 11,
            extra: 0,
            initial_threshold: threshold,
            initial_count: if threshold < 1024 { 2048 } else { 512 },
            resettable,
            stat_clones: 0,
            stat_full_events: 0,
            stat_resets: 0,
        };
        out.reset_state_graph(false);
        out
    }

    /// Initialize the state graph to paq's bytewise order-1 forest.  Each of
    /// the 256 trees has 127 internal nodes (seven bit levels) and 128 leaves.
    /// Leaf ordinal k encodes the first seven bits of a byte; its zero/one
    /// children are the roots of trees 2k and 2k+1 respectively, completing
    /// the byte-context transition exactly as in paq.
    fn reset_state_graph(&mut self, count_as_reset: bool) {
        debug_assert!(DMC_NODES_PER_MODEL > INITIAL_NODES);
        self.top = 0;
        self.curr = 0;
        self.threshold = self.initial_threshold;
        self.threshold_fine = self.initial_threshold << 11;
        self.extra = 0;
        let initial = self.initial_count;
        for _tree in 0..INITIAL_TREES {
            for i in 0..TREE_NODES {
                let idx = self.top as usize;
                if i < 127 {
                    // `top` is the global node index.  Adding i+1/i+2 exactly
                    // reproduces binary-heap children inside this 255-node tree.
                    self.nodes[idx].nx0 = self.top + i as u32 + 1;
                    self.nodes[idx].nx1 = self.top + i as u32 + 2;
                } else {
                    let leaf = i - 127;
                    let linked_root = leaf * 2 * TREE_NODES;
                    self.nodes[idx].nx0 = linked_root as u32;
                    self.nodes[idx].nx1 = (linked_root + TREE_NODES) as u32;
                }
                self.nodes[idx].c0 = initial;
                self.nodes[idx].c1 = initial;
                self.top += 1;
            }
        }
        debug_assert_eq!(self.top as usize, INITIAL_NODES);
        if count_as_reset {
            self.stat_resets += 1;
        }
    }

    /// paq's maturity rule: while the graph is full, accumulate an scaled
    /// approximation of unsplittable target evidence.  Once this is large
    /// relative to the node capacity the graph is considered unable to adapt.
    #[inline]
    fn is_full(&self) -> bool {
        (self.extra >> 7) > self.nodes.len() as u32
    }

    /// Byte-boundary hook.  The two fast reduced-forest models are reset when
    /// full, while the slow highest-threshold model is permanent.  This is the
    /// reduced analogue of paq's ten-model reset schedule and is deterministic.
    #[inline]
    pub fn prepare_byte(&mut self) {
        if self.resettable && self.is_full() {
            self.reset_state_graph(true);
        }
    }

    /// Quantized P(next bit = 1) in 0..4095 from the current node's counts,
    /// using paq's count-only `st1` formula.  The `+1` is one fixed-point unit
    /// (1/1024 observation), not a whole-observation pseudocount.
    #[inline]
    pub fn input_q12(&self) -> u16 {
        let n = &self.nodes[self.curr as usize];
        if n.c0 == n.c1 {
            // Equal counts are exactly the balanced st1 output: with
            // x=c0+1=c1+1, (x<<12)/(x+x)=2048 without rounding ambiguity.
            // Fresh order-1 forest nodes hit this case often, and the caller
            // forces that value to a zero mixer input anyway.
            return 2048;
        }
        let n0 = n.c0 as u32 + 1;
        let n1 = n.c1 as u32 + 1;
        ((n1 << 12) / (n0 + n1)) as u16
    }

    /// Reveal one bit.  Counts at the current node are updated first, then a
    /// clone may be performed using the pre-update transition count, and only
    /// finally is the state advanced through the (possibly redirected) edge.
    /// This ordering is part of the causal model definition.
    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        debug_assert!(bit <= 1);
        let curr = self.curr as usize;
        let old0 = self.nodes[curr].c0 as u32;
        let old1 = self.nodes[curr].c1 as u32;
        let n = if bit == 0 { old0 } else { old1 };

        self.nodes[curr].c0 = increment_counter(old0, 1 - bit as u32) as u16;
        self.nodes[curr].c1 = increment_counter(old1, bit as u32) as u16;

        if n > self.threshold {
            let next = if bit == 0 {
                self.nodes[curr].nx0
            } else {
                self.nodes[curr].nx1
            } as usize;
            let target0 = self.nodes[next].c0 as u32;
            let target1 = self.nodes[next].c1 as u32;
            let nn = target0 + target1;
            if nn > n + self.threshold {
                if (self.top as usize) != self.nodes.len() {
                    // Split the target counts in exact proportion to the
                    // transition's share.  Integer truncation is deterministic
                    // and conservative: the clone never receives more than the
                    // target loses.
                    let clone0 = (target0 as u64 * n as u64 / nn as u64) as u32;
                    let clone1 = (target1 as u64 * n as u64 / nn as u64) as u32;
                    debug_assert!(target0 >= clone0);
                    debug_assert!(target1 >= clone1);
                    let remain0 = target0 - clone0;
                    let remain1 = target1 - clone1;
                    let top = self.top as usize;
                    self.nodes[top].c0 = clone0 as u16;
                    self.nodes[top].c1 = clone1 as u16;
                    self.nodes[top].nx0 = self.nodes[next].nx0;
                    self.nodes[top].nx1 = self.nodes[next].nx1;
                    self.nodes[next].c0 = remain0 as u16;
                    self.nodes[next].c1 = remain1 as u16;
                    if bit == 0 {
                        self.nodes[curr].nx0 = self.top;
                    } else {
                        self.nodes[curr].nx1 = self.top;
                    }
                    self.top += 1;
                    self.stat_clones += 1;
                    if self.threshold < 8 * COUNT_SCALE {
                        self.threshold_fine += 1;
                        self.threshold = self.threshold_fine >> 11;
                    }
                } else {
                    self.extra = self.extra.saturating_add(nn >> 10);
                    self.stat_full_events += 1;
                }
            }
        }

        self.curr = if bit == 0 {
            self.nodes[curr].nx0
        } else {
            self.nodes[curr].nx1
        };
    }

    #[inline]
    pub fn allocated_nodes(&self) -> u32 {
        self.top
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * core::mem::size_of::<DmcNode>()
    }

    pub fn report(&self, threshold: u32) -> String {
        format!(
            "dmc{}mem={}B nodes={}/{} clones={} fullev={} resets={} thnow={}",
            threshold,
            self.memory_bytes(),
            self.top,
            self.nodes.len(),
            self.stat_clones,
            self.stat_full_events,
            self.stat_resets,
            self.threshold
        )
    }
}

/// The canonical reduced three-model forest.  Models 32 and 128 are resettable
/// fast members; model 512 is the permanent slow member.
pub struct DmcForestLite {
    pub fast32: DmcModelLite,
    pub fast128: DmcModelLite,
    pub slow512: DmcModelLite,
}

impl DmcForestLite {
    pub fn new() -> Self {
        Self::with_node_bits(DMC_NODE_BITS)
    }

    pub fn with_node_bits(node_bits: usize) -> Self {
        Self {
            fast32: DmcModelLite::with_node_bits(DMC_THRESHOLDS[0], true, node_bits),
            fast128: DmcModelLite::with_node_bits(DMC_THRESHOLDS[1], true, node_bits),
            slow512: DmcModelLite::with_node_bits(DMC_THRESHOLDS[2], false, node_bits),
        }
    }

    #[inline]
    pub fn prepare_byte(&mut self) {
        self.fast32.prepare_byte();
        self.fast128.prepare_byte();
        self.slow512.prepare_byte();
    }

    #[inline]
    pub fn inputs_q12(&self) -> [u16; 3] {
        [
            self.fast32.input_q12(),
            self.fast128.input_q12(),
            self.slow512.input_q12(),
        ]
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u8) {
        self.fast32.update_bit(bit);
        self.fast128.update_bit(bit);
        self.slow512.update_bit(bit);
    }

    pub fn memory_bytes(&self) -> usize {
        self.fast32.memory_bytes() + self.fast128.memory_bytes() + self.slow512.memory_bytes()
    }

    pub fn report(&self) -> String {
        format!(
            "{} {} {}",
            self.fast32.report(DMC_THRESHOLDS[0]),
            self.fast128.report(DMC_THRESHOLDS[1]),
            self.slow512.report(DMC_THRESHOLDS[2])
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_graph_has_order1_shape_and_neutral_root() {
        let m = DmcModelLite::new(32, true);
        assert_eq!(m.allocated_nodes() as usize, INITIAL_NODES);
        assert_eq!(m.input_q12(), 2048);
        assert_eq!(m.memory_bytes(), DMC_NODES_PER_MODEL * 12);
    }

    #[test]
    fn deterministic_replay_and_clone_stats() {
        let mut a = DmcForestLite::new();
        let mut b = DmcForestLite::new();
        for i in 0..10_000u32 {
            a.prepare_byte();
            b.prepare_byte();
            for bitpos in 0..8 {
                let bit = ((i as u8).wrapping_mul(73) >> (7 - bitpos)) & 1;
                assert_eq!(a.inputs_q12(), b.inputs_q12());
                a.update_bit(bit);
                b.update_bit(bit);
            }
        }
        assert_eq!(a.fast32.stat_clones, b.fast32.stat_clones);
        assert!(a.fast32.stat_clones > 0);
    }
}
