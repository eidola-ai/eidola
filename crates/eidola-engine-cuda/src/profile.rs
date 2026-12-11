//! Which kernels compute a Qwen-family executor's forward
//! (`eidola-engine-cuda/AGENTS.md` → Qwen3.8).

/// The two profiles of the Qwen-family executors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QwenProfile {
    /// Every kernel equal to the CPU reference executor bit for bit: the verification
    /// mode.
    #[default]
    Exact,
    /// The FP8 and BF16 linears on tensor cores (CUTLASS) and attention by FA2: the
    /// serving mode, within a measured bound of [`QwenProfile::Exact`] and invariant to
    /// the batch, the chunking and the cache.
    Fast,
}

impl QwenProfile {
    pub fn name(self) -> &'static str {
        match self {
            QwenProfile::Exact => "exact",
            QwenProfile::Fast => "fast",
        }
    }

    /// `exact` or `fast`, exactly.
    pub fn parse(s: &str) -> Option<QwenProfile> {
        match s {
            "exact" => Some(QwenProfile::Exact),
            "fast" => Some(QwenProfile::Fast),
            _ => None,
        }
    }
}
