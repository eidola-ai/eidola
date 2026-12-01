use super::*;
use crate::qwen::host::HostDevice;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};

type CryptRecord = (u64, u32, u32, usize, KvNonce);

thread_local! {
    static BLOCK_COMPARISONS: Cell<usize> = const { Cell::new(0) };
    static CRYPT_BATCHES: RefCell<Option<Vec<Vec<CryptRecord>>>> = const { RefCell::new(None) };
}

impl PartialEq for CryptBlock {
    fn eq(&self, other: &Self) -> bool {
        BLOCK_COMPARISONS.set(BLOCK_COMPARISONS.get() + 1);
        (self.0, self.1) == (other.0, other.1)
    }
}

impl Hash for CryptBlock {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0, self.1).hash(state);
    }
}

pub(super) fn record_crypts(batch: &[CipherRange<'_>]) {
    CRYPT_BATCHES.with_borrow_mut(|batches| {
        if let Some(batches) = batches {
            batches.push(
                batch
                    .iter()
                    .map(|r| {
                        (
                            r.addr,
                            r.words,
                            r.counter,
                            std::ptr::from_ref(r.key) as usize,
                            r.nonce,
                        )
                    })
                    .collect(),
            );
        }
    });
}

fn executor(fast: bool, blocks: u32, positions: u32, tokens: u32) -> QwenCudaExecutor<HostDevice> {
    let fixture = if fast { "qwen_tiny256" } else { "qwen_tiny" };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-model/tests/fixtures")
        .join(fixture);
    let model = eidola_engine_model::qwen::load_reference(&path, Ok).unwrap();
    let launch = Box::new(|_, _, _, _| panic!("metadata tests do not launch model kernels"));
    let dev = if fast {
        HostDevice::planning_fast(launch)
    } else {
        HostDevice::new(launch)
    };
    QwenCudaExecutor::new(
        dev,
        &model,
        QwenCudaExecutorConfig {
            block_size: 1,
            num_blocks: blocks,
            host_blocks: 4,
            state_buffers: 4,
            host_state_buffers: 4,
            num_state_slots: 2,
            max_model_len: positions,
            buckets: vec![Bucket {
                max_seqs: 2,
                max_tokens: tokens,
            }],
            draft_tokens: 3,
            sampleable_vocab_size: 508,
            strategy: StateStrategy::Live,
            graphs: CudaGraphs::Off,
        },
    )
    .unwrap()
}

fn step(maintenance: Vec<Maintenance>) -> StepInput {
    StepInput {
        bucket: Bucket {
            max_seqs: 2,
            max_tokens: 8,
        },
        maintenance,
        kv_keys: vec![KvKey::from_bytes([7; 32]), KvKey::from_bytes([9; 32])],
        table_updates: Vec::new(),
        seqs: Vec::new(),
        token_ids: Vec::new(),
        positions: Vec::new(),
        return_logits: false,
        aux: Default::default(),
    }
}

fn crypt(group: u32, block: u32, encrypt: bool, key: u32) -> Maintenance {
    let nonce = KvNonce::from_words([group, block, key]);
    if encrypt {
        Maintenance::Encrypt {
            group,
            block,
            key,
            nonce,
        }
    } else {
        Maintenance::Decrypt {
            group,
            block,
            key,
            nonce,
        }
    }
}

/// The vector-membership computation, including empty flushes and range order.
fn linear_batches(ex: &QwenCudaExecutor<HostDevice>, step: &StepInput) -> Vec<Vec<CryptRecord>> {
    let mut blocks = Vec::new();
    let mut batch = Vec::new();
    let mut batches = Vec::new();
    for m in &step.maintenance {
        match *m {
            Maintenance::Encrypt { group, block, .. }
            | Maintenance::Decrypt { group, block, .. } => {
                if blocks.contains(&CryptBlock(group, block)) {
                    batches.push(std::mem::take(&mut batch));
                    blocks.clear();
                }
            }
            _ => {
                batches.push(std::mem::take(&mut batch));
                blocks.clear();
            }
        }
        if let Maintenance::Encrypt {
            group,
            block,
            key,
            nonce,
        }
        | Maintenance::Decrypt {
            group,
            block,
            key,
            nonce,
        } = *m
        {
            let mut counter = 0;
            for (addr, bytes) in ex.block_ranges(group, block) {
                let words = n32(bytes / 4);
                batch.push((
                    addr,
                    words,
                    counter,
                    std::ptr::from_ref(&step.kv_keys[key as usize]) as usize,
                    nonce,
                ));
                counter += words.div_ceil(16);
            }
            blocks.push(CryptBlock(group, block));
        }
    }
    batches.push(batch);
    batches
}

#[test]
fn crypt_membership_preserves_batches_with_linear_comparison_bound() {
    let mut ex = executor(false, 16_369, 64, 8);
    let long = step(
        (0..2)
            .flat_map(|g| (1..16_369).map(move |b| crypt(g, b, true, 0)))
            .collect(),
    );
    let mixed = step(vec![
        crypt(0, 1, false, 0),
        crypt(0, 1, true, 1),
        crypt(1, 1, false, 0),
        crypt(2, 1, true, 0),
        Maintenance::Copy {
            group: 0,
            src: 1,
            dst: 2,
        },
        Maintenance::Zero { group: 0, block: 3 },
        crypt(0, 1, false, 1),
        Maintenance::Decrypt {
            group: 0,
            block: 2,
            key: 1,
            nonce: KvNonce::from_words([0, 1, 1]),
        },
        crypt(1, 1, true, 0),
        Maintenance::Demote {
            group: 1,
            block: 1,
            host: 1,
        },
        Maintenance::Zero { group: 1, block: 1 },
        Maintenance::Promote {
            group: 1,
            block: 1,
            host: 1,
        },
        crypt(1, 1, false, 0),
        Maintenance::ZeroHost { group: 1, host: 1 },
        Maintenance::ZeroHost { group: 1, host: 2 },
        crypt(2, 1, false, 0),
        Maintenance::ResetSlot { slot: 0 },
    ]);
    for (i, s) in [long, mixed].iter().enumerate() {
        BLOCK_COMPARISONS.set(0);
        let expected = linear_batches(&ex, s);
        let linear = BLOCK_COMPARISONS.get();
        CRYPT_BATCHES.set(Some(Vec::new()));
        BLOCK_COMPARISONS.set(0);
        ex.maintain(s).unwrap();
        let hashed = BLOCK_COMPARISONS.get();
        assert_eq!(CRYPT_BATCHES.take().unwrap(), expected);
        if i == 0 {
            assert_eq!(linear, 535_806_480);
            assert!(hashed < 10 * s.maintenance.len(), "{hashed} comparisons");
            eprintln!(
                "crypt blocks {}: {linear} vector comparisons -> {hashed} hash-key comparisons",
                s.maintenance.len()
            );
        }
    }
    for (g, b) in [(0, 1), (0, 2), (0, 3), (1, 1), (2, 1)] {
        assert!(ex.block_is_zero(g, b));
    }
    assert!(ex.slot_state_is_zero(0));
    assert_eq!(ex.dev.counters().synchronizes(), 1);
}

#[test]
fn kv_only_rows_omit_read_metadata_and_pack_identically() {
    for fast in [false, true] {
        let ex = executor(fast, 8, 262_144, 256);
        for (c, n, k) in [(261_632, 256, 0), (261_631, 1, 3)] {
            let mut row = ex.pad_row(k);
            row.c = c;
            row.toks = vec![1; n];
            row.run.start = c;
            row.run.src_pos = c;
            row.run.host.clone_from(&row.toks);
            row.run.tail_from = c + n32(n);
            let (p, _) = ex.plan(&[row], true);
            let mut reference = p.clone();
            let mut page_words = 0;
            let mut copied_pages = 0;
            for (d, r) in p
                .trail
                .iter()
                .chain(&p.rewrite)
                .zip(reference.trail.iter_mut().chain(&mut reference.rewrite))
            {
                let positions: Vec<_> = d.attn.query.iter().map(|&s| (ex.pad_slot(), s)).collect();
                r.attn = ex.drafter_attn(&positions, false);
                assert_eq!(d.attn.rope, r.attn.rope);
                assert_eq!(d.attn.query, r.attn.query);
                assert_eq!(d.attn.targets, r.attn.targets);
                assert!(d.attn.tables.is_empty());
                assert!(d.attn.requests.is_empty());
                page_words += r.attn.tables.len()
                    + r.attn.requests.iter().map(|r| r.pages.len()).sum::<usize>();
                if fast {
                    let mut g = ex.geo().drafter;
                    g.partial_rows = u32::MAX;
                    copied_pages += plan::fa2_plan(&r.attn.requests, &g)
                        .unwrap()
                        .passes()
                        .iter()
                        .map(|p| p.indices.len())
                        .sum::<usize>();
                }
            }
            let geo = ex.geo();
            let shape = Shape::of(&p, &geo).unwrap();
            assert_eq!(shape, Shape::of(&reference, &geo).unwrap());
            let layout = Layout::new(&shape);
            assert_eq!(
                plan::pack(&p, &layout, &geo).unwrap(),
                plan::pack(&reference, &layout, &geo).unwrap()
            );
            if fast && k == 0 {
                assert_eq!(page_words, 261_887);
                assert_eq!(copied_pages, 1_308_799);
            }
            eprintln!(
                "KV-only fast={fast} rows={n} drafts={k}: {page_words} read-metadata words + {copied_pages} copied pages -> 0"
            );
        }
    }
}
