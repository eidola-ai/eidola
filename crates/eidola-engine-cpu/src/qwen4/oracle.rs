//! Qwen4's dense oracle ([`crate::recurrent::oracle`]): the model crate's own forwards.

use eidola_engine_model::qwen4::attention::AttentionState;
use eidola_engine_model::qwen4::{LayerState, LogitRows, Qwen4ForwardOptions, Qwen4Model};
use eidola_engine_model::{Matrix, Result};

use crate::recurrent::oracle::{DenseModel, DenseOracle, DenseOutput, DenseRun};
use crate::recurrent::{DrafterOutput, State};

pub type Qwen4DenseRun = DenseRun;
pub type Qwen4DenseOracle<'a> = DenseOracle<'a, Qwen4Model>;

impl DenseModel for Qwen4Model {
    fn dense(&self, tokens: &[u32]) -> Result<DenseOutput> {
        let options = Qwen4ForwardOptions {
            logits: LogitRows::All,
            ..Default::default()
        };
        let out = self.forward(&mut self.new_state(), tokens, &options)?;
        Ok(DenseOutput {
            logits: out.logits,
            hidden: out.streams,
        })
    }

    fn dense_state(&self, tokens: &[u32]) -> Result<State> {
        let mut state = self.new_state();
        self.forward(&mut state, tokens, &Qwen4ForwardOptions::default())?;
        Ok(State {
            deltanet: (state.layers.into_iter())
                .filter_map(|l| match l {
                    LayerState::DeltaNet(s) => Some(s),
                    LayerState::Attention(_) => None,
                })
                .collect(),
            ngram: state.ngram.into_iter().flatten().map(|n| n.conv).collect(),
        })
    }

    fn dense_draft(
        &self,
        kv: &mut AttentionState,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput> {
        let logits = LogitRows::At(logits.to_vec());
        let out = self.mtp_forward(0, kv, start, toks, hidden, &logits)?;
        Ok(DrafterOutput {
            logits: out.logits,
            hidden: out.streams,
        })
    }
}
