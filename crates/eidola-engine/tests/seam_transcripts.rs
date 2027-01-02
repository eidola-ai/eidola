//! The step streams the engine hands the MiMo-, DeepSeek- and Qwen-shaped mocks, pinned.
//!
//! Each workload (chunked and whole prefill, preemption under small pools, branch,
//! regeneration and continuation hits, required prefixes, the host tier, drafting,
//! expiry and cancellation) runs through a recording executor that hashes a canonical
//! rendering of every `StepInput` it is given and every output it returns, and every
//! event the engine emits. For a model with recurrent state the rendering adds the
//! state's shape, every row's base, every state write and every saved state, so its
//! snapshot points and the state pool's maintenance are pinned with the rest. The
//! rendering names each field explicitly, so a field added to the seam leaves the digest
//! alone unless it carries something; a change to what these models are asked to do, in
//! any step, changes the digest.
//!
//! Qwen4's shape adds a second part to the state and two ids of token history.
//!
//! Qwen3.8 and Qwen3.5 share one seam shape and differ in how they are served: Qwen3.8
//! on a GPU with a bucket ladder and a host tier, Qwen3.5 on the CPU executor with one
//! bucket and no host tier.
//!
//! Every request is keyed under a fixed boot key, so salts, nonces and keys are the same
//! on every run; each workload is run twice and must agree with itself before it is
//! compared with the pinned digest.

mod common;

use std::fmt::Write as _;

use common::*;
use eidola_engine::engine::{CacheScope, Engine, Event, Request, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, Maintenance, StepInput, StepOutput};
use eidola_engine::kv::CachePolicy;
use eidola_engine::mock::{
    DecoderChain, Geometry, MockConfig, MockExecutor, deepseek_like_spec, qwen_like_spec,
    qwen4_like_spec, with_host_tier,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{Bucket, ModelSpec};
use sha2::{Digest, Sha256};

/// Hashes everything a step carries in and out.
struct Recorder {
    inner: MockExecutor,
    hash: Sha256,
}

/// A row's sampling parameters, seed included: `SamplingParams` prints its
/// seed redacted, and the seed decides what the row samples.
fn render_sampling(p: &SamplingParams) -> String {
    format!(
        "SamplingParams {{ temperature: {:?}, top_k: {:?}, top_p: {:?}, min_p: {:?}, seed: {:?} }}",
        p.temperature(),
        p.top_k(),
        p.top_p(),
        p.min_p(),
        p.seed()
    )
}

fn render_step(step: &StepInput) -> String {
    let mut s = String::new();
    let b = step.bucket;
    write!(s, "bucket {} {};", b.max_seqs, b.max_tokens).unwrap();
    for m in &step.maintenance {
        match *m {
            Maintenance::Zero { group, block } => write!(s, "zero {group} {block};"),
            Maintenance::ResetSlot { slot } => write!(s, "reset {slot};"),
            Maintenance::Encrypt {
                group,
                block,
                key,
                nonce,
            } => write!(s, "enc {group} {block} {key} {:?};", nonce.words()),
            Maintenance::Decrypt {
                group,
                block,
                key,
                nonce,
            } => write!(s, "dec {group} {block} {key} {:?};", nonce.words()),
            Maintenance::Demote { group, block, host } => {
                write!(s, "demote {group} {block} {host};")
            }
            Maintenance::Promote { group, host, block } => {
                write!(s, "promote {group} {host} {block};")
            }
            Maintenance::ZeroHost { group, host } => write!(s, "zerohost {group} {host};"),
            Maintenance::SaveState { slot, len, buffer } => {
                write!(s, "save {slot} {len} {buffer};")
            }
        }
        .unwrap();
    }
    for k in &step.kv_keys {
        let mut w = [0u32; 8];
        k.words_into(&mut w);
        write!(s, "key {w:?};").unwrap();
    }
    for u in &step.table_updates {
        write!(s, "table {} {} {} {};", u.slot, u.group, u.index, u.block).unwrap();
    }
    for e in &step.seqs {
        write!(
            s,
            "row {} {} {} {} {} {} {};",
            e.slot,
            e.token_start,
            e.num_tokens,
            e.context_len,
            e.num_drafts,
            e.sample,
            render_sampling(&e.sampling)
        )
        .unwrap();
    }
    let chain_starts: Vec<u32> = step.aux.iter().filter_map(|a| a.chain_start).collect();
    let histories: Vec<u32> = step.aux.iter().flat_map(|a| a.history.clone()).collect();
    write!(
        s,
        "tokens {:?}; positions {:?}; logits {}; chain {:?}; history {:?};",
        step.token_ids, step.positions, step.return_logits, chain_starts, histories
    )
    .unwrap();
    let states = || step.aux.iter().filter_map(|a| a.state.as_ref());
    for st in states() {
        write!(s, "base {} {};", st.base.base, st.base.base_len).unwrap();
    }
    for (row, st) in states().enumerate() {
        for w in &st.writes {
            write!(s, "state {row} {} {};", w.len, w.buffer).unwrap();
        }
    }
    s
}

/// The state's shape, for a model with one (nothing otherwise).
fn render_state_spec(spec: &ModelSpec) -> String {
    let Some(st) = &spec.state else {
        return String::new();
    };
    let mut s = String::new();
    for g in &st.groups {
        write!(
            s,
            "state group {} {} {} {};",
            g.name, g.num_layers, g.device, g.image_bytes
        )
        .unwrap();
    }
    writeln!(
        s,
        "buffers {} {}; tail {}; history {};",
        st.num_buffers, st.host_buffers, st.tail_positions, spec.token_history
    )
    .unwrap();
    s
}

impl Executor for Recorder {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.hash.update(render_step(step).as_bytes());
        let out = self.inner.execute(step)?;
        let line = format!(
            "out {:?} {} {:?} {:?}\n",
            out.tokens, out.stride, out.num_tokens, out.logits
        );
        self.hash.update(line.as_bytes());
        Ok(out)
    }
}

fn render_events(hash: &mut Sha256, events: &[Event]) {
    for e in events {
        let line = format!(
            "event {} {:?} {:?} {}\n",
            e.id, e.tokens, e.finish, e.cached_prompt_tokens
        );
        hash.update(line.as_bytes());
    }
}

fn params(i: u64) -> SamplingParams {
    match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 1000 + i).unwrap(),
        _ => SamplingParams::new(0.7, 8, 0.9, 0.05, 2000 + i).unwrap(),
    }
}

fn keyed(n: u64) -> CacheScope {
    CacheScope::Keyed(salt(n as u8))
}

struct Run {
    eng: Engine<Recorder>,
    events: Sha256,
    now: u64,
    outputs: std::collections::HashMap<u64, Vec<u32>>,
    /// Requests that finished with part of their prompt served from the cache.
    hits: u64,
}

impl Run {
    fn step(&mut self) {
        let events = self.eng.step(self.now).expect("step");
        render_events(&mut self.events, &events);
        for e in &events {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
            if e.finish.is_some() && e.cached_prompt_tokens > 0 {
                self.hits += 1;
            }
        }
        self.now += 1;
    }

    fn drain(&mut self) {
        let mut guard = 0;
        while self.eng.unfinished() > 0 {
            self.step();
            guard += 1;
            assert!(guard < 100_000, "no progress");
        }
        self.eng.flush().expect("flush");
    }

    fn submit(&mut self, req: Request) {
        self.eng.submit(req).expect("submit");
    }
}

/// One workload: two waves of keyed requests (shared prefixes across lineages, sampled and
/// greedy), then continuations, regenerations and divergent turns of the first wave with
/// required prefixes, a cancellation mid-run, and a wave past the idle TTL.
fn workload(spec: ModelSpec, sched: SchedulerConfig, seed: u64) -> (String, Coverage) {
    let mut hash = Sha256::new();
    hash.update(render_state_spec(&spec).as_bytes());
    let mut run = Run {
        eng: Engine::new(
            Recorder {
                inner: MockExecutor::new(spec.clone(), MockConfig::default()),
                hash,
            },
            sched,
        )
        .expect("valid configuration"),
        events: Sha256::new(),
        now: 0,
        outputs: Default::default(),
        hits: 0,
    };

    let vocab = spec.sampleable_vocab_size;
    let mut rng = TestRng(seed);
    let shared = rng.tokens(23, vocab);
    let mut first = Vec::new();
    for id in 0..12u64 {
        let mut prompt = if id % 3 == 0 {
            shared.clone()
        } else {
            Vec::new()
        };
        prompt.extend(rng.var_tokens(1, 40, vocab));
        let max = 1 + rng.below(24) as u32;
        first.push((id, prompt.clone()));
        run.submit(request(id, prompt, params(id), max, keyed(id % 4)));
        if id % 4 == 3 {
            run.step();
        }
    }
    run.drain();

    // Continuations (the prompt, its output and more), regenerations and divergent turns.
    let mut next = 100;
    for (id, prompt) in &first {
        let mut follow = prompt.clone();
        match id % 3 {
            0 => {
                follow.extend(&run.outputs[id]);
                let n = 1 + rng.below(9) as usize;
                follow.extend(rng.tokens(n, vocab));
            }
            1 => {}
            _ => {
                let keep = 1 + rng.below(prompt.len() as u64) as usize;
                follow.truncate(keep);
                follow.extend(rng.tokens(5, vocab));
            }
        }
        let mut req = request(next, follow.clone(), params(next), 12, keyed(id % 4));
        if id % 3 == 1 {
            req.required_cached_tokens = ((prompt.len() as u32 - 1) / 8) * 8;
        }
        run.submit(req);
        next += 1;
    }
    for _ in 0..3 {
        run.step();
    }
    run.eng.cancel(101, run.now);
    run.drain();

    // Past the idle TTL: the sweep scrubs, and a third wave starts cold.
    run.now += 10_000;
    run.eng.sweep(run.now).expect("sweep");
    for (id, prompt) in first.iter().take(4) {
        run.submit(request(
            next,
            prompt.clone(),
            params(next),
            8,
            keyed(id % 4),
        ));
        next += 1;
    }
    run.drain();

    let mut hash = Sha256::new();
    hash.update(run.eng.executor().hash.clone().finalize());
    hash.update(run.events.finalize());
    let mut out = String::new();
    for b in hash.finalize().iter().take(16) {
        write!(out, "{b:02x}").unwrap();
    }
    let stats = run.eng.stats();
    let tier = run.eng.kv().tier_stats();
    let coverage = Coverage {
        saved: run.eng.kv().saved_states(),
        stripped: run.eng.kv().stripped_states(),
        preemptions: stats.preemptions,
        drafted: stats.drafted,
        refusals: stats.prefix_refusals,
        demoted: tier.demoted_blocks,
        promoted: tier.promoted_blocks,
        hit: run.hits,
    };
    (out, coverage)
}

/// What a workload exercised, so a pinned digest is known to cover it.
#[derive(Debug, PartialEq, Eq)]
struct Coverage {
    /// States saved from a released slot, and snapshots taken back under pressure.
    saved: u64,
    stripped: u64,
    preemptions: u64,
    drafted: u64,
    refusals: u64,
    demoted: u64,
    promoted: u64,
    hit: u64,
}

fn config(chunk: u32, budget: u32, speculative: bool) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: budget,
        max_seqs: 32,
        max_prefill_chunk: chunk,
        eos_token_ids: vec![7],
        speculative,
        cache: CachePolicy {
            enabled: true,
            idle_ttl_ms: 5_000,
            max_age_ms: 1_000_000,
        },
        sweep_interval_ms: 50,
    }
}

fn mimo(blocks: u32) -> ModelSpec {
    small_spec(blocks)
}

fn deepseek(blocks: u32) -> ModelSpec {
    deepseek_like_spec(
        Geometry::default().num_blocks(blocks).slots(32).drafts(5),
        DecoderChain {
            ratio: 2,
            window: 3,
            depth: 3,
        },
    )
}

/// Runs a workload twice (it must agree with itself) and returns its digest.
fn digest(spec: ModelSpec, sched: SchedulerConfig, seed: u64) -> (String, Coverage) {
    let a = workload(spec.clone(), sched.clone(), seed);
    let b = workload(spec, sched, seed);
    assert_eq!(a, b, "a workload's transcript differs between two runs");
    a
}

#[test]
fn mimo_step_streams_are_pinned() {
    let cases: [(&str, ModelSpec, SchedulerConfig, &str); 5] = [
        (
            "roomy whole",
            mimo(512),
            config(256, 256, false),
            "f52087fe0c1e5f6071c21ebae81e41fc",
        ),
        (
            "roomy drafted",
            mimo(512),
            config(256, 256, true),
            "91e0499145014b082de03f1e47d43bf6",
        ),
        (
            "chunked drafted",
            mimo(512),
            config(5, 64, true),
            "80ef1b4809669eeb331e5fb33a4b23a6",
        ),
        (
            "tight drafted",
            mimo(48),
            config(7, 64, true),
            "9b82a2380321322fff6dffa855103138",
        ),
        (
            "tiered drafted",
            with_host_tier(mimo(40), 96),
            config(11, 64, true),
            "300a8d232a9b8854a4f3bd082e78c64c",
        ),
    ];
    check(&cases, 11);
}

#[test]
fn deepseek_step_streams_are_pinned() {
    let cases: [(&str, ModelSpec, SchedulerConfig, &str); 4] = [
        (
            "roomy whole",
            deepseek(512),
            config(256, 256, false),
            "b8e45ef453c1a408a35818e006ff4a12",
        ),
        (
            "chunked drafted",
            deepseek(512),
            config(5, 64, true),
            "bf9f507bea565f7a37a53eca53fb62a2",
        ),
        (
            "tight drafted",
            deepseek(64),
            config(7, 64, true),
            "75c2597c00e2750ff805a10433dfed05",
        ),
        (
            "tiered drafted",
            with_host_tier(deepseek(56), 128),
            config(11, 64, true),
            "275ec08b91c7be8ca81bf1d19a79d818",
        ),
    ];
    check(&cases, 23);
}

/// vocab 32, block 4, `blocks` per KV group, `buffers` state buffers, 32 slots, k = 3.
fn qwen38(blocks: u32, buffers: u32) -> ModelSpec {
    qwen_like_spec(
        Geometry::default().num_blocks(blocks).slots(32).drafts(3),
        buffers,
    )
}

/// Qwen3.8's shape served as the CPU executor serves Qwen3.5: one bucket of every seat.
fn qwen35(blocks: u32, buffers: u32) -> ModelSpec {
    ModelSpec {
        buckets: vec![Bucket {
            max_seqs: 32,
            max_tokens: 256,
        }],
        ..qwen38(blocks, buffers)
    }
}

#[test]
fn qwen38_step_streams_are_pinned() {
    let cases: [(&str, ModelSpec, SchedulerConfig, &str); 5] = [
        (
            "roomy whole",
            qwen38(512, 128),
            config(256, 256, false),
            "e8829bf68073ce992d949256e4085857",
        ),
        (
            "roomy drafted",
            qwen38(512, 128),
            config(256, 256, true),
            "d4c5d5a4c881184c1a0a7cfe79978ea2",
        ),
        (
            "chunked drafted",
            qwen38(512, 128),
            config(5, 64, true),
            "a0fe3fee0035176337a1f2110e13df42",
        ),
        (
            "tight drafted",
            qwen38(48, 12),
            config(6, 64, true),
            "aed064f07e6bfcc3897bf8076fbf7bcb",
        ),
        (
            "tiered drafted",
            with_host_tier(qwen38(48, 24), 96),
            config(13, 64, true),
            "25bc2738ebce1010a5b39f5f79166726",
        ),
    ];
    check(&cases[..4], 31);
    // The tiered workload under its own seed, one whose drafts cross a continuation point
    // so its state is saved from a slot.
    check(&cases[4..], 32);
}

#[test]
fn qwen35_step_streams_are_pinned() {
    let cases: [(&str, ModelSpec, SchedulerConfig, &str); 3] = [
        (
            "roomy whole",
            qwen35(512, 128),
            config(256, 256, false),
            "4e0a716c95c46c6e0b7af94e4b8f8063",
        ),
        (
            "chunked drafted",
            qwen35(512, 128),
            config(5, 64, true),
            "1c04405bd1a68b0be09db622ac32ab2c",
        ),
        (
            "tight drafted",
            qwen35(48, 12),
            config(7, 64, true),
            "fec35179785b8998be26ea2b7558d52d",
        ),
    ];
    check(&cases, 37);
}

#[test]
fn qwen4_step_streams_are_pinned() {
    let spec = |blocks, buffers| {
        qwen4_like_spec(
            Geometry::default().num_blocks(blocks).slots(32).drafts(3),
            buffers,
        )
    };
    let cases: [(&str, ModelSpec, SchedulerConfig, &str); 3] = [
        (
            "chunked drafted",
            spec(512, 128),
            config(5, 64, true),
            "1da2678a9cc6631c34920ca60b365489",
        ),
        (
            "tight drafted",
            spec(48, 12),
            config(7, 64, true),
            "0f04d57faa8da84899f3d4c7ebbc3d9b",
        ),
        (
            "tiered drafted",
            with_host_tier(spec(48, 24), 96),
            config(11, 64, true),
            "24983acdccee09431a1c7b886fbbf88f",
        ),
    ];
    check(&cases, 41);
}

fn check(cases: &[(&str, ModelSpec, SchedulerConfig, &str)], seed: u64) {
    let mut wrong = Vec::new();
    for (name, spec, sched, want) in cases {
        let (got, coverage) = digest(spec.clone(), sched.clone(), seed);
        eprintln!("{name}: {coverage:?}");
        assert!(coverage.hit > 0, "{name}: no prefix hit");
        if sched.speculative {
            assert!(coverage.drafted > 0, "{name}: nothing drafted");
        }
        if name.starts_with("tight") {
            assert!(coverage.preemptions > 0, "{name}: nothing preempted");
        }
        if spec.state.is_some() {
            if sched.speculative {
                assert!(coverage.saved > 0, "{name}: no state saved from a slot");
            }
            if name.starts_with("tight") {
                assert!(coverage.stripped > 0, "{name}: no snapshot taken back");
            }
        }
        if name.starts_with("tiered") {
            assert!(
                coverage.demoted > 0 && coverage.promoted > 0,
                "{name}: the host tier was not used both ways"
            );
        }
        if got != *want {
            wrong.push(format!("{name}: got {got}, pinned {want}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "step streams changed:\n{}",
        wrong.join("\n")
    );
}
