//! What a recurrent state holds, laid out in the crate's state memory ([`crate::state`]):
//! two parts in one image, so every part takes every maintenance a buffer takes. A model
//! without n-gram injections has the first part alone.
//!
//! **A buffer** holds the state at one block boundary: per DeltaNet layer, in layer
//! order, its convolution history (the last `conv_kernel - 1` raw `mixed` rows, oldest
//! first) and its recurrent state (`S[h][i][j]`, the model crate's layout); then per
//! n-gram injection, in layer order, its convolution's input at the last `conv_history`
//! positions (`[conv_history, hidden width]`, oldest first). All `f32`; the tag and the
//! image are the shared pool's.
//!
//! **A slot's tail** entry holds what each part's recurrence reads at one position: per
//! DeltaNet layer its raw `mixed`, `a` and `b` rows, then per injection its convolution's
//! input row.
//!
//! The n-gram hash's context (the token ids before a position) is no part of either: the
//! host passes it with every row.

use eidola_engine_model::deltanet::{DeltaNetSpec, DeltaNetState};

use super::Shape;

/// The state at one position: every DeltaNet layer's, then every n-gram injection's
/// convolution history.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub deltanet: Vec<DeltaNetState>,
    /// Per injection, `[conv_history, hidden width]`, oldest first.
    pub ngram: Vec<Vec<f32>>,
}

/// One position's inputs to the state's recurrences.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Inputs {
    /// Per DeltaNet layer, `(mixed, a, b)`.
    pub deltanet: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    /// Per injection, its convolution's input.
    pub ngram: Vec<Vec<f32>>,
}

/// Where each part lies in a buffer and in a tail entry.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    spec: DeltaNetSpec,
    deltanet: usize,
    injections: usize,
    /// `hidden width`.
    width: usize,
    conv_history: usize,
}

impl Layout {
    pub fn new(shape: &Shape) -> Self {
        let ngram = shape.ngram.unwrap_or_default();
        Self {
            spec: shape.deltanet.clone(),
            deltanet: shape.deltanet_layers.len(),
            injections: ngram.injections,
            width: shape.hidden_width,
            conv_history: ngram.conv_history,
        }
    }

    fn conv(&self) -> usize {
        (self.spec.conv_kernel - 1) * self.spec.conv_dim()
    }

    fn layer_floats(&self) -> usize {
        self.conv() + self.spec.state_len()
    }

    fn injection_floats(&self) -> usize {
        self.conv_history * self.width
    }

    /// Floats of the DeltaNet part of a buffer.
    pub fn deltanet_floats(&self) -> usize {
        self.deltanet * self.layer_floats()
    }

    /// Floats of the n-gram part of a buffer.
    pub fn ngram_floats(&self) -> usize {
        self.injections * self.injection_floats()
    }

    pub fn buffer_floats(&self) -> usize {
        self.deltanet_floats() + self.ngram_floats()
    }

    fn entry_layer(&self) -> usize {
        self.spec.conv_dim() + 2 * self.spec.num_v_heads
    }

    pub fn tail_floats(&self) -> usize {
        self.deltanet * self.entry_layer() + self.injections * self.width
    }

    /// The state at position 0.
    pub fn zero_state(&self) -> State {
        State {
            deltanet: (0..self.deltanet)
                .map(|_| DeltaNetState::new(&self.spec))
                .collect(),
            ngram: vec![vec![0.0; self.injection_floats()]; self.injections],
        }
    }

    pub fn pack(&self, s: &State, out: &mut [f32]) {
        assert_eq!(s.deltanet.len(), self.deltanet);
        assert_eq!(s.ngram.len(), self.injections);
        let (lf, nf) = (self.layer_floats(), self.injection_floats());
        for (l, d) in s.deltanet.iter().enumerate() {
            let o = &mut out[l * lf..(l + 1) * lf];
            o[..d.conv.len()].copy_from_slice(&d.conv);
            o[d.conv.len()..].copy_from_slice(&d.recurrent);
        }
        let at = self.deltanet_floats();
        for (i, n) in s.ngram.iter().enumerate() {
            out[at + i * nf..at + (i + 1) * nf].copy_from_slice(n);
        }
    }

    pub fn unpack(&self, data: &[f32]) -> State {
        let (lf, nf, conv) = (self.layer_floats(), self.injection_floats(), self.conv());
        let at = self.deltanet_floats();
        State {
            deltanet: (0..self.deltanet)
                .map(|l| {
                    let d = &data[l * lf..(l + 1) * lf];
                    DeltaNetState {
                        conv: d[..conv].to_vec(),
                        recurrent: d[conv..].to_vec(),
                    }
                })
                .collect(),
            ngram: (0..self.injections)
                .map(|i| data[at + i * nf..at + (i + 1) * nf].to_vec())
                .collect(),
        }
    }

    pub fn pack_entry(&self, e: &Inputs, out: &mut [f32]) {
        let w = self.entry_layer();
        for (l, (mixed, a, b)) in e.deltanet.iter().enumerate() {
            let x = &mut out[l * w..(l + 1) * w];
            x[..mixed.len()].copy_from_slice(mixed);
            x[mixed.len()..mixed.len() + a.len()].copy_from_slice(a);
            x[mixed.len() + a.len()..].copy_from_slice(b);
        }
        let at = self.deltanet * w;
        for (i, n) in e.ngram.iter().enumerate() {
            out[at + i * self.width..at + (i + 1) * self.width].copy_from_slice(n);
        }
    }

    pub fn unpack_entry(&self, d: &[f32]) -> Inputs {
        let (cd, vh) = (self.spec.conv_dim(), self.spec.num_v_heads);
        let w = self.entry_layer();
        let at = self.deltanet * w;
        Inputs {
            deltanet: (0..self.deltanet)
                .map(|l| {
                    let x = &d[l * w..(l + 1) * w];
                    (
                        x[..cd].to_vec(),
                        x[cd..cd + vh].to_vec(),
                        x[cd + vh..].to_vec(),
                    )
                })
                .collect(),
            ngram: (0..self.injections)
                .map(|i| d[at + i * self.width..at + (i + 1) * self.width].to_vec())
                .collect(),
        }
    }

    /// Shifts an injection's convolution history by one position whose input is `n`.
    pub fn push_ngram(&self, history: &mut [f32], n: &[f32]) {
        let w = self.width;
        history.copy_within(w.., 0);
        history[(self.conv_history - 1) * w..].copy_from_slice(n);
    }
}
