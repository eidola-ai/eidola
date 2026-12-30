//! Qwen3.8's dense oracle ([`crate::recurrent::oracle`]): the model crate's own forwards.

use eidola_engine_model::qwen::{KvCache, LayerState, LogitRows, QwenForwardOptions, QwenModel};
use eidola_engine_model::{Matrix, Result};

use crate::recurrent::oracle::{DenseModel, DenseOracle, DenseOutput, DenseRun};
use crate::recurrent::{DrafterOutput, State};

pub type QwenDenseRun = DenseRun;
pub type QwenDenseOracle<'a> = DenseOracle<'a, QwenModel>;

impl DenseModel for QwenModel {
    fn dense(&self, tokens: &[u32]) -> Result<DenseOutput> {
        let options = QwenForwardOptions {
            logits: LogitRows::All,
            ..Default::default()
        };
        let out = self.forward(&mut self.new_state(), tokens, &options)?;
        Ok(DenseOutput {
            logits: out.logits,
            hidden: out.normed,
        })
    }

    fn dense_state(&self, tokens: &[u32]) -> Result<State> {
        let mut state = self.new_state();
        self.forward(&mut state, tokens, &QwenForwardOptions::default())?;
        Ok(State {
            deltanet: (state.layers.into_iter())
                .filter_map(|l| match l {
                    LayerState::DeltaNet(s) => Some(s),
                    LayerState::Attention(_) => None,
                })
                .collect(),
            ngram: Vec::new(),
        })
    }

    fn dense_draft(
        &self,
        kv: &mut KvCache,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput> {
        let logits = LogitRows::At(logits.to_vec());
        let out = self.mtp_forward(0, kv, start, toks, hidden, &logits)?;
        Ok(DrafterOutput {
            logits: out.logits,
            hidden: out.normed,
        })
    }
}
