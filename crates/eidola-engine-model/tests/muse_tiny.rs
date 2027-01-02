//! The Muse reference forward and drafter against the committed synthetic
//! fixtures (`tests/fixtures/muse_tiny` and `muse_tiny_d128`, NVFP4, and
//! `muse_tiny_bf16`), whose goldens are Transformers' `muse_glimmer` model
//! code, and a rebuild of vLLM's DFlash-2 drafter, run with their unspecified
//! operations pinned (see `golden/muse/README.md`). Every comparison is exact.

use std::path::PathBuf;

use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{
    KvCache, LayerKind, LogitRows, MuseDrafter, MuseModel, MuseOptions, MuseOutput, SequenceState,
    WeightFormat, load_drafter, load_reference,
};
use eidola_engine_model::tensor::Matrix;

const FIXTURES: [(&str, WeightFormat); 3] = [
    ("muse_tiny", WeightFormat::Nvfp4),
    ("muse_tiny_d128", WeightFormat::Nvfp4),
    ("muse_tiny_bf16", WeightFormat::Bf16),
];

struct Fixture {
    name: &'static str,
    model: MuseModel,
    drafter: MuseDrafter,
    golden: WeightSet,
}

fn fixtures() -> impl Iterator<Item = Fixture> {
    FIXTURES.into_iter().map(|(name, format)| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let model = load_reference(&dir).unwrap();
        let drafter = load_drafter(&dir.join("drafter"), &model).unwrap();
        assert_eq!(
            (model.config().format, drafter.config().format),
            (format, format)
        );
        Fixture {
            name,
            model,
            drafter,
            golden: WeightSet::open_files(&[dir.join("golden.safetensors")]).unwrap(),
        }
    })
}

impl Fixture {
    fn f32(&self, name: &str) -> Vec<f32> {
        self.golden.get(name).unwrap().to_f32(name).unwrap()
    }
    fn ids(&self, name: &str) -> Vec<u32> {
        let v = self.golden.get(name).unwrap().to_i64(name).unwrap();
        v.into_iter().map(|t| t as u32).collect()
    }

    /// The drafts of a whole block.
    fn most(&self) -> usize {
        self.drafter.config().block_size - 1
    }

    /// Bit equality, reporting the first differing element.
    #[track_caller]
    fn same(&self, what: &str, got: &[f32]) {
        let want = self.f32(what);
        assert_eq!(got.len(), want.len(), "{} {what}: length", self.name);
        let differs = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
        if let Some(i) = got.iter().zip(&want).position(differs) {
            let n = got.iter().zip(&want).filter(|p| differs(*p)).count();
            panic!(
                "{} {what}: {n} of {} elements differ; first at {i}: got {} want {}",
                self.name,
                got.len(),
                got[i],
                want[i]
            );
        }
    }

    /// `tokens` in calls of the given lengths: every call's rows, joined.
    fn run(&self, tokens: &[u32], calls: &[usize]) -> (MuseOutput, SequenceState) {
        assert_eq!(calls.iter().sum::<usize>(), tokens.len());
        let opts = MuseOptions {
            logits: LogitRows::All,
            streams: (0..self.model.config().layers.len()).collect(),
        };
        let mut state = self.model.new_state();
        let mut joined: Option<MuseOutput> = None;
        let mut at = 0;
        for &n in calls {
            let out = self
                .model
                .forward(&mut state, &tokens[at..at + n], &opts)
                .unwrap();
            at += n;
            let Some(all) = &mut joined else {
                joined = Some(out);
                continue;
            };
            let join = |a: &mut Matrix, b: &Matrix| {
                a.data.extend_from_slice(&b.data);
                a.rows += b.rows;
            };
            join(&mut all.logits, &out.logits);
            join(&mut all.normed, &out.normed);
            for (a, b) in all.streams.iter_mut().zip(&out.streams) {
                join(a, b);
            }
        }
        (joined.unwrap(), state)
    }

    #[track_caller]
    fn matches(&self, out: &MuseOutput) {
        for (i, s) in out.streams.iter().enumerate() {
            self.same(&format!("stream.{i}"), &s.data);
        }
        self.same("normed", &out.normed.data);
        self.same("logits", &out.logits.data);
    }

    /// The drafter's context over the first `n` positions of a run, extended
    /// in calls of the given lengths.
    fn context(&self, out: &MuseOutput, calls: &[usize]) -> Vec<KvCache> {
        let mut context = self.drafter.new_context();
        let mut at = 0;
        for &n in calls {
            let rows: Vec<usize> = (at..at + n).collect();
            let layers = self.drafter.config().target_layers.iter();
            let taps: Vec<Matrix> = layers.map(|&l| out.streams[l].select_rows(&rows)).collect();
            self.drafter.extend_context(&mut context, &taps).unwrap();
            at += n;
        }
        context
    }
}

#[test]
fn one_call_matches_the_reference_exactly() {
    for f in fixtures() {
        let tokens = f.ids("tokens");
        let (out, state) = f.run(&tokens, &[tokens.len()]);
        f.matches(&out);
        let a = &f.model.config().attention;
        for (i, (l, cache)) in f
            .model
            .config()
            .layers
            .iter()
            .zip(&state.layers)
            .enumerate()
        {
            // The reference drops what a sliding layer's next query cannot see.
            let kept = match l.kind {
                LayerKind::Global => tokens.len(),
                LayerKind::Sliding => a.window - 1,
            };
            let from = (tokens.len() - kept) * a.kv_width();
            f.same(&format!("cache.{i}.keys"), &cache.keys[from..]);
            f.same(&format!("cache.{i}.values"), &cache.values[from..]);
        }
    }
}

/// Every split of the sequence into calls gives the same bits: one token a
/// call, and edges inside and at the window.
#[test]
fn calls_of_any_length_match_the_reference_exactly() {
    for f in fixtures() {
        let tokens = f.ids("tokens");
        let whole = f.run(&tokens, &[tokens.len()]).1;
        for calls in [
            vec![1; 64],
            vec![15, 1, 1, 47],
            vec![16, 16, 31, 1],
            vec![3, 40, 21],
        ] {
            let (out, state) = f.run(&tokens, &calls);
            f.matches(&out);
            assert!(state == whole, "{} {calls:?}: state", f.name);
        }
    }
}

/// A continuation from a copied state equals running on, and leaves the
/// original as it was.
#[test]
fn a_saved_state_resumes_exactly() {
    for f in fixtures() {
        let tokens = f.ids("tokens");
        let (_, saved) = f.run(&tokens[..23], &[23]);
        let opts = MuseOptions {
            logits: LogitRows::Last,
            ..Default::default()
        };
        let last = |state: &mut SequenceState| {
            f.model.forward(state, &tokens[23..], &opts).unwrap().logits
        };
        let mut other = saved.clone();
        f.model.forward(&mut other, &[1, 2, 3], &opts).unwrap();
        let (a, b) = (last(&mut saved.clone()), last(&mut saved.clone()));
        assert!(a == b);
        let want = f.f32("logits");
        assert_eq!(a.data, want[want.len() - a.cols..]);
    }
}

#[test]
fn the_drafter_matches_the_reference_exactly() {
    for f in fixtures() {
        let tokens = f.ids("tokens");
        let (out, _) = f.run(&tokens, &[tokens.len()]);
        for (name, calls) in [
            ("draft", vec![64]),
            ("draft", vec![1, 30, 33]),
            ("short", vec![5]),
            // From the image placeholder itself, which has its own row here.
            ("placeholder", vec![21]),
        ] {
            let context = f.context(&out, &calls);
            for (i, c) in context.iter().enumerate() {
                f.same(&format!("{name}.context.{i}.keys"), &c.keys);
                f.same(&format!("{name}.context.{i}.values"), &c.values);
            }
            let anchor = f.ids(&format!("{name}.anchor"))[0];
            let vocab = f.model.config().vocab_size as u32;
            let d = f
                .drafter
                .draft(&f.model, &context, anchor, f.most(), vocab)
                .unwrap();
            f.same(&format!("{name}.normed"), &d.normed.data);
            assert_eq!(d.candidates.concat(), f.ids(&format!("{name}.candidates")));
            f.same(&format!("{name}.logits"), &d.logits.data);
            let scores: Vec<f32> = d.scores.iter().flat_map(|s| s.data.clone()).collect();
            f.same(&format!("{name}.scores"), &scores);
            assert_eq!(d.drafts, f.ids(&format!("{name}.drafts")), "{name}");
        }
    }
}

/// The target runs an image or video placeholder as token 0; the drafter reads
/// each one's own row.
#[test]
fn only_the_target_replaces_placeholders() {
    for f in fixtures() {
        let ids = f.model.config().vision_token_ids;
        assert_eq!(f.ids("placeholder.anchor"), ids[..1]);
        let first = |t| f.model.first_stream(&[t]).unwrap();
        let (own, zero) = (f.model.embed(&ids).unwrap(), f.model.embed(&[0]).unwrap());
        for (r, &t) in ids.iter().enumerate() {
            let mut stored = vec![0.0; own.cols];
            f.model.weights.embed.row_into(t as usize, &mut stored);
            assert_eq!(own.row(r), stored, "{} {t}", f.name);
            assert_ne!(own.row(r), zero.row(0), "{} {t}", f.name);
            assert_eq!(first(t), first(0), "{} {t}", f.name);
        }
    }
}

/// With fewer emittable ids a block is the same block, its candidates the best
/// below the limit in the same order.
#[test]
fn candidates_are_the_best_emittable_ids() {
    for f in fixtures() {
        let tokens = f.ids("tokens");
        let (out, _) = f.run(&tokens, &[tokens.len()]);
        let context = f.context(&out, &[64]);
        let anchor = f.ids("draft.anchor")[0];
        let draft = |emittable| {
            (f.drafter)
                .draft(&f.model, &context, anchor, f.most(), emittable)
                .unwrap()
        };
        let whole = draft(f.model.config().vocab_size as u32);
        let limit = whole.candidates.concat().into_iter().max().unwrap();
        let d = draft(limit);
        assert_eq!(d.normed, whole.normed);
        let logits = f.model.raw_logits(&d.normed);
        for (r, got) in d.candidates.iter().enumerate() {
            let row = &logits.row(r)[..limit as usize];
            let mut ids: Vec<u32> = (0..limit).collect();
            ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            assert_eq!(got[..], ids[..got.len()], "{} row {r}", f.name);
            assert_eq!(got.len(), f.drafter.config().top_k);
        }
        assert_ne!(d.candidates, whole.candidates);
        assert!(d.drafts.iter().all(|&t| t < limit));
    }
}

/// A cache of another length, at any layer and in either half, is refused, and
/// what it was given with is left as it was.
#[test]
fn a_cache_of_the_wrong_length_is_refused_and_nothing_changes() {
    let f = fixtures().next().unwrap();
    let (out, state) = f.run(&f.ids("tokens")[..9], &[9]);
    let context = f.context(&out, &[9]);
    let broken = |caches: &[KvCache]| {
        let mut all = vec![];
        for layer in 0..caches.len() {
            let mut c = caches.to_vec();
            c[layer].keys.pop();
            all.push(c);
            let mut c = caches.to_vec();
            c[layer].values.push(0.0);
            all.push(c);
            let mut c = caches.to_vec();
            c[layer] = KvCache::default();
            all.push(c);
        }
        all
    };
    for layers in broken(&state.layers) {
        let mut given = SequenceState {
            layers,
            position: state.position,
        };
        let before = given.clone();
        let run = f.model.forward(&mut given, &[1], &MuseOptions::default());
        assert!(run.is_err());
        assert!(given == before, "a refused call changed its state");
    }
    // The attention block alone refuses them too, and a position no cache can reach.
    let (c, w) = (f.model.config(), &f.model.weights.layers[0].attention);
    let x = Matrix::zeros(1, c.hidden_size);
    let refused = |cache: &KvCache, start: usize| {
        let mut given = cache.clone();
        let run = (f.model).attention(w, c.layers[0].kind, &mut given, &x, start);
        run.is_err() && given == *cache
    };
    for layers in broken(&state.layers[..1]) {
        assert!(refused(&layers[0], state.position));
    }
    let wraps = usize::MAX / c.attention.kv_width() + 1;
    assert!(refused(&KvCache::default(), wraps));
    let taps = f.drafter.config().target_layers.iter();
    let taps: Vec<Matrix> = taps.map(|&l| out.streams[l].select_rows(&[0])).collect();
    let v = f.model.config().vocab_size as u32;
    let mut contexts = broken(&context);
    contexts.extend([vec![], context[1..].to_vec()]);
    for mut given in contexts {
        let before = given.clone();
        assert!(f.drafter.draft(&f.model, &given, 1, 7, v).is_err());
        assert!(f.drafter.extend_context(&mut given, &taps).is_err());
        assert!(given == before, "a refused call changed its context");
    }
}

#[test]
fn bad_input_is_refused() {
    let f = fixtures().next().unwrap();
    let v = f.model.config().vocab_size as u32;
    let mut state = f.model.new_state();
    let opts = MuseOptions::default();
    assert!(f.model.forward(&mut state, &[v], &opts).is_err());
    for opts in [
        MuseOptions {
            logits: LogitRows::At(vec![1]),
            ..Default::default()
        },
        MuseOptions {
            streams: vec![6],
            ..Default::default()
        },
    ] {
        assert!(f.model.forward(&mut state, &[1], &opts).is_err());
    }
    let context = f.drafter.new_context();
    for drafts in [0, 8] {
        assert!(f.drafter.draft(&f.model, &context, 1, drafts, v).is_err());
    }
    for emittable in [3, v + 1] {
        let d = f.drafter.draft(&f.model, &context, 1, 7, emittable);
        assert!(d.is_err(), "4 candidates among {emittable} ids");
    }
}
