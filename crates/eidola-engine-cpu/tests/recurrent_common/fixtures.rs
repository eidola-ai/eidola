//! The committed synthetic fixtures the tests run on.
//!
//! Qwen4 has one. Qwen3.8 and Qwen3.5 share a model type, so their tests' fixture is the
//! thread's ([`on_fixture`]): Qwen3.8's FP8 storage (`qwen_tiny`) or Qwen3.5's BF16
//! storage with a tied head (`qwen_tiny_bf16_tied`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_cpu::recurrent::oracle::DenseModel;
use eidola_engine_model::qwen::QwenModel;
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_engine_model::{qwen, qwen4};

/// A model with a committed fixture, and what the harness expects of its drafts.
pub trait Fixture: DenseModel {
    /// The fixture. Its vocabulary is 512; 500 is end-of-sequence, 510 and 511 the vision
    /// placeholders.
    fn fixture() -> Arc<Self>;

    /// The fixture given a second MTP layer, a copy of its own.
    fn with_two_mtp_layers() -> Arc<Self>;

    /// Truncations of the fixture that keep layers of one kind only.
    fn of_one_layer_kind() -> Vec<Arc<Self>>;

    /// The token draft `i` of a row whose last host position is `p` must be, given the
    /// drafter's logits it was drawn from.
    fn drawn(i: usize, drafter: Logits<'_>, params: &SamplingParams, p: u32) -> u32;
}

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-model/tests/fixtures")
        .join(name)
}

/// Six DeltaNet and two sparse-attention layers over four residual streams at hidden size
/// 128, an n-gram injection before layer 2, an indexer of groups of 4 with a budget of 8
/// positions, 6 experts (top 3) and one MTP layer; the end-of-sequence token is the n-gram
/// reset too.
impl Fixture for Qwen4Model {
    fn fixture() -> Arc<Self> {
        static MODEL: OnceLock<Arc<Qwen4Model>> = OnceLock::new();
        MODEL
            .get_or_init(|| Arc::new(qwen4::load_reference(&dir("qwen4_tiny"), Ok).unwrap()))
            .clone()
    }

    fn with_two_mtp_layers() -> Arc<Self> {
        let load = || qwen4::load_reference(&dir("qwen4_tiny"), Ok).unwrap();
        let mut two = load();
        two.weights.mtp.extend(load().weights.mtp);
        assert_eq!(two.weights.mtp.len(), 2);
        Arc::new(two)
    }

    fn of_one_layer_kind() -> Vec<Arc<Self>> {
        let kept = qwen4::load_reference(&dir("qwen4_tiny"), |c| c.without_mtp().truncated(3));
        vec![Arc::new(kept.unwrap())]
    }

    /// The first: the drafter's own sample at the drafted position, with the target's
    /// uniform; the deeper ones: the drafter's argmax.
    fn drawn(i: usize, drafter: Logits<'_>, params: &SamplingParams, p: u32) -> u32 {
        if i == 0 {
            sampling::sample(drafter, params, u64::from(p) + 1)
        } else {
            sampling::argmax(drafter)
        }
    }
}

std::thread_local! {
    static QWEN: std::cell::Cell<&'static str> = const { std::cell::Cell::new("qwen_tiny") };
}

/// Runs `test` with [`QwenModel`]'s fixture the committed one named `name`.
pub fn on_fixture(name: &'static str, test: impl FnOnce()) {
    assert!(
        ["qwen_tiny", "qwen_tiny_bf16_tied"].contains(&name),
        "{name}"
    );
    QWEN.with(|f| f.set(name));
    test();
}

/// Three DeltaNet layers and one gated attention layer at hidden size 128 and one MTP
/// layer; FP8 projections and its own head, or BF16 projections and the head tied to the
/// embedding.
impl Fixture for QwenModel {
    fn fixture() -> Arc<Self> {
        static MODELS: OnceLock<Mutex<HashMap<&'static str, Arc<QwenModel>>>> = OnceLock::new();
        let name = QWEN.with(|f| f.get());
        let mut models =
            (MODELS.get_or_init(Default::default).lock()).unwrap_or_else(|e| e.into_inner());
        models
            .entry(name)
            .or_insert_with(|| Arc::new(qwen::load_reference(&dir(name), Ok).unwrap()))
            .clone()
    }

    fn with_two_mtp_layers() -> Arc<Self> {
        let load = || qwen::load_reference(&dir(QWEN.with(|f| f.get())), Ok).unwrap();
        let mut two = load();
        two.weights.mtp.extend(load().weights.mtp);
        assert_eq!(two.weights.mtp.len(), 2);
        Arc::new(two)
    }

    fn of_one_layer_kind() -> Vec<Arc<Self>> {
        [&[3usize][..], &[0, 1, 2]]
            .map(|keep| {
                let dir = dir(QWEN.with(|f| f.get()));
                Arc::new(qwen::load_reference(&dir, |c| c.truncated(keep)).unwrap())
            })
            .to_vec()
    }

    fn drawn(_i: usize, drafter: Logits<'_>, _params: &SamplingParams, _p: u32) -> u32 {
        sampling::argmax(drafter)
    }
}

/// Each test of `recurrent_common::$suite` named, on `$model`'s fixture.
#[macro_export]
macro_rules! suite {
    ($suite:ident::<$model:ty>: $($test:ident),* $(,)?) => {
        $(
            #[test]
            fn $test() {
                recurrent_common::$suite::$test::<$model>()
            }
        )*
    };
}

/// Each test of `recurrent_common::$suite` named, on Qwen3.8's and on Qwen3.5's fixture:
/// `qwen_tiny::<test>` and `qwen_tiny_bf16_tied::<test>`.
#[macro_export]
macro_rules! on_each_qwen_fixture {
    ($suite:ident: $($test:ident),* $(,)?) => {
        $crate::on_each_qwen_fixture!(@one qwen_tiny $suite [$($test),*]);
        $crate::on_each_qwen_fixture!(@one qwen_tiny_bf16_tied $suite [$($test),*]);
    };
    (@one $fixture:ident $suite:ident [$($test:ident),*]) => {
        mod $fixture {
            use super::recurrent_common::{$suite, fixtures::on_fixture};
            $(
                #[test]
                fn $test() {
                    on_fixture(
                        stringify!($fixture),
                        $suite::$test::<eidola_engine_model::qwen::QwenModel>,
                    )
                }
            )*
        }
    };
}
