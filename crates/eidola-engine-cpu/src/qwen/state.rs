//! Qwen3.8's recurrent state in the crate's state memory ([`crate::state`]).
//!
//! **A buffer** holds the state at one block boundary for every DeltaNet layer: per layer,
//! in layer order, its convolution history (the last `conv_kernel - 1` raw `mixed` rows,
//! oldest first) and then its recurrent state (`S[h][i][j]`, the model crate's layout),
//! all `f32`; its tag and image are the shared pool's.
//!
//! **A slot's tail** entry holds, per DeltaNet layer, the raw `mixed` row and the `a` and
//! `b` rows the layer's recurrence reads at that position.

use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::secret::KvKey;
use eidola_engine_model::qwen::DeltaNetState;
use eidola_engine_model::qwen::config::DeltaNetSpec;

use crate::state;

/// Floats one DeltaNet layer takes in a buffer.
pub(crate) fn layer_floats(spec: &DeltaNetSpec) -> usize {
    (spec.conv_kernel - 1) * spec.conv_dim() + spec.state_len()
}

/// Floats one position takes in a tail: per layer, `mixed`, `a` and `b`.
pub(crate) fn tail_floats_per_layer(spec: &DeltaNetSpec) -> usize {
    spec.conv_dim() + 2 * spec.num_v_heads
}

/// State buffers: a device pool, its host tier, or the slots' live states (one buffer a
/// slot, holding the state at the end of the slot's last row's host tokens).
#[derive(Debug)]
pub(crate) struct StatePool {
    spec: DeltaNetSpec,
    layers: usize,
    raw: state::StatePool,
}

impl StatePool {
    pub fn new(spec: &DeltaNetSpec, layers: usize, buffers: usize) -> Self {
        Self {
            spec: spec.clone(),
            layers,
            raw: state::StatePool::new(layers * layer_floats(spec), buffers),
        }
    }

    pub fn lock(&mut self) -> std::io::Result<()> {
        self.raw.lock()
    }

    /// Bytes one buffer takes: its data, its tag and its encrypted flag.
    pub fn buffer_bytes(&self) -> usize {
        self.raw.buffer_bytes()
    }

    /// The states at `len` held by buffer `b`. Panics unless the buffer is plaintext
    /// holding exactly that boundary's state.
    pub fn read(&self, b: u32, len: u32) -> Vec<DeltaNetState> {
        let data = self.raw.read(b, len);
        let (conv, lf) = (
            (self.spec.conv_kernel - 1) * self.spec.conv_dim(),
            layer_floats(&self.spec),
        );
        (0..self.layers)
            .map(|l| {
                let d = &data[l * lf..(l + 1) * lf];
                DeltaNetState {
                    conv: d[..conv].to_vec(),
                    recurrent: d[conv..].to_vec(),
                }
            })
            .collect()
    }

    /// Stores `states`, the states at `len`, into buffer `b`.
    pub fn write(&mut self, b: u32, len: u32, states: &[DeltaNetState]) {
        assert_eq!(states.len(), self.layers);
        let lf = layer_floats(&self.spec);
        self.raw.write(b, len, |data| {
            for (l, s) in states.iter().enumerate() {
                let d = &mut data[l * lf..(l + 1) * lf];
                d[..s.conv.len()].copy_from_slice(&s.conv);
                d[s.conv.len()..].copy_from_slice(&s.recurrent);
            }
        });
    }

    /// The position whose state buffer `b` holds in plaintext, if it holds one.
    pub fn holds(&self, b: u32) -> Option<u32> {
        self.raw.holds(b)
    }

    /// Whether buffer `b` holds nothing: zero bytes, and not encrypted.
    pub fn is_zero(&self, b: u32) -> bool {
        self.raw.is_zero(b)
    }

    pub fn is_encrypted(&self, b: u32) -> bool {
        self.raw.is_encrypted(b)
    }

    pub fn zero(&mut self, b: u32) {
        self.raw.zero(b)
    }

    /// Encrypts (`encrypt`) or decrypts buffer `b` in place: one keystream XOR over its
    /// image.
    pub fn crypt(&mut self, b: u32, key: &KvKey, nonce: &KvNonce, encrypt: bool) {
        self.raw.crypt(b, key, nonce, encrypt)
    }

    /// Copies buffer `src` of `from` over buffer `dst` of `to`: data, tag and the
    /// encrypted flag.
    pub fn transfer(from: &StatePool, src: u32, to: &mut StatePool, dst: u32) {
        state::StatePool::transfer(&from.raw, src, &mut to.raw, dst)
    }

    /// The buffer's image as words, in its cipher's order (tests).
    pub fn image(&self, b: u32) -> Vec<u32> {
        self.raw.image(b)
    }
}

/// One position's recurrence inputs, per DeltaNet layer: `(mixed, a, b)`.
pub(crate) type TailEntry = Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>;

/// One slot's state between steps: its base and its tail.
#[derive(Debug)]
pub(crate) struct SlotTail {
    spec: DeltaNetSpec,
    layers: usize,
    raw: state::SlotTail,
    /// `(buffer, base_len)`, once a row named it.
    pub base: Option<(u32, u32)>,
}

impl SlotTail {
    pub fn new(spec: &DeltaNetSpec, layers: usize, capacity: usize) -> Self {
        Self {
            spec: spec.clone(),
            layers,
            raw: state::SlotTail::new(layers * tail_floats_per_layer(spec), capacity),
            base: None,
        }
    }

    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// The entry for `pos`, which must be held.
    pub fn entry(&self, pos: u32) -> TailEntry {
        let d = self.raw.entry(pos);
        let (cd, vh) = (self.spec.conv_dim(), self.spec.num_v_heads);
        let w = tail_floats_per_layer(&self.spec);
        (0..self.layers)
            .map(|l| {
                let x = &d[l * w..(l + 1) * w];
                (
                    x[..cd].to_vec(),
                    x[cd..cd + vh].to_vec(),
                    x[cd + vh..].to_vec(),
                )
            })
            .collect()
    }

    /// Replaces the slot's base and tail: `entries` are the positions from `base_len` on.
    /// Panics past the capacity: the host keeps a slot's tail within it.
    pub fn set(&mut self, base: (u32, u32), entries: &[TailEntry]) {
        let w = tail_floats_per_layer(&self.spec);
        self.raw.set(base, entries.len(), |i, d| {
            for (l, (mixed, a, b)) in entries[i].iter().enumerate() {
                let x = &mut d[l * w..(l + 1) * w];
                x[..mixed.len()].copy_from_slice(mixed);
                x[mixed.len()..mixed.len() + a.len()].copy_from_slice(a);
                x[mixed.len() + a.len()..].copy_from_slice(b);
            }
        });
        self.base = self.raw.base;
    }

    pub fn reset(&mut self) {
        self.raw.reset();
        self.base = None;
    }

    pub fn is_zero(&self) -> bool {
        self.base.is_none() && self.raw.is_zero()
    }
}
