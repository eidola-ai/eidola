use super::*;
use crate::architecture::Architecture;
use crate::engine_deployment::grammar::tests::{cuda_env, parse_map};

/// A measured configuration of the values a fit depends on.
fn measured(
    sizing: &Sizing,
    cache: &CacheConfig,
    executor: &ExecutorSettings,
    kv_host_bytes: u64,
) -> MeasuredConfig {
    MeasuredConfig {
        model_id: "m".into(),
        weights_dir: "/tinfoil/models/weights".into(),
        weights_sha256: "ab".repeat(32),
        weights_storage: WeightsStorage::VerifiedReadonly,
        executor: executor.clone(),
        bind_addr: "0.0.0.0:8080".parse().unwrap(),
        sizing: *sizing,
        draft_steps: None,
        drafter: None,
        cache: *cache,
        kv_host_bytes,
    }
}

fn vm(memory_mib: u64, gpus: u64, gpu: SupportedGpu) -> Machine {
    Machine {
        memory_mib,
        gpus,
        gpu,
    }
}

fn cuda(kv_device_bytes: u64) -> ExecutorSettings {
    cuda_on(&[kv_device_bytes])
}

fn cuda_on(budgets: &[u64]) -> ExecutorSettings {
    ExecutorSettings::Cuda {
        kernels_dir: "/opt/eidola/kernels".into(),
        kv_device_bytes: DeviceBudgets::new(budgets.to_vec()).unwrap(),
        graphs: CudaGraphs::On,
        gpu_cc: GpuCc::Required,
    }
}

/// DeepSeek-V4.1-Flash's released sizing on two B300s: its whole context
/// window, 64 seats, a step of 8,192 tokens, three drafts, the cache on.
fn ds_sizing() -> Sizing {
    Sizing {
        kv_block_size: 256,
        max_model_len: 1 << 20,
        max_seqs: 64,
        max_batched_tokens: 8192,
        max_prefill_chunk: 4096,
        draft_tokens: 3,
        max_requests: 64,
    }
}

const DS_CACHE: CacheConfig = CacheConfig {
    enabled: true,
    idle_ttl_secs: 900,
    max_age_secs: 7200,
};

/// Split by conversation, the deployments' 112 GiB host tiers hold more cached
/// conversations than the device pools' mix scaled to the tier would: a conversation
/// of 8,192 positions is its KV and one state image, and the mix spends images on the
/// seats' bases and fresh buffers, which the tier never uses. Qwen3.8's tier holds 163
/// such conversations, not 123 (its image is about 157 MB, and the mix gives it 312);
/// Qwen4's 417, not 383.
#[test]
fn hybrid_host_tiers_hold_more_conversations_split_by_conversation() {
    let tier = 112u64 << 30;
    // Conversations of 8,192 positions a tier of `n` blocks and `s` images holds.
    let held = |n: u64, s: u64| (s - 1).min(n * 16 / 8192);
    // The device pools' mix scaled to the tier.
    let mixed = |n: u64, block: u64, s: u64, image: u64| {
        let device = u128::from(n) * u128::from(block) + u128::from(s) * u128::from(image);
        let scale = |x: u64| (u128::from(x) * u128::from(tier) / device) as u64;
        (scale(n), scale(s))
    };
    // Qwen3.8-27B: 64 seats, the whole context, a 115 GiB KV budget.
    let dims = crate::architecture::QWEN38_DIMS;
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 262_144,
        max_seqs: 64,
        max_batched_tokens: 2048,
        max_prefill_chunk: 256,
        draft_tokens: 3,
        max_requests: 64,
    };
    let (block, image) = (
        recurrent_kv_block_bytes(&dims, &sizing),
        dims.state_image_bytes(),
    );
    let states = recurrent_state_buffers(&sizing, &DS_CACHE);
    let blocks = ((115u64 << 30) - states * image) / block - 1;
    let (n, s) = mixed(blocks, block, states, image);
    let (hn, hs) = hybrid_host_pools(&sizing, block, image, tier).unwrap();
    assert_eq!((n, s, held(n, s)), (63_326, 312, 123));
    assert_eq!((hn, hs, held(hn, hs)), (83_930, 165, 163));
    // Qwen4-35B-A3B: 128 seats, the whole context, a 96 GiB KV budget.
    let dims = crate::architecture::QWEN4_35B_A3B_DIMS;
    let sizing = Sizing {
        max_model_len: 1_048_576,
        max_seqs: 128,
        max_prefill_chunk: 512,
        max_requests: 128,
        ..sizing
    };
    let (block, image) = (
        sparse_moe_kv_block_bytes(&dims, &sizing),
        dims.state_image_bytes(),
    );
    let (blocks, states) = sparse_moe_device_pools(&dims, &sizing, 96u64 << 30).unwrap();
    let (n, s) = mixed(blocks, block, states, image);
    let (hn, hs) = hybrid_host_pools(&sizing, block, image, tier).unwrap();
    assert_eq!((n, s, held(n, s)), (196_161, 533, 383));
    assert_eq!((hn, hs, held(hn, hs)), (213_608, 419, 417));
}

/// Qwen3.8-27B on one B200 at its whole 262,144-position context: 64
/// seats, steps of 2,048 tokens of prefill chunks of 256, three drafts,
/// the cache on. The reserve
/// beside the KV budget is the fixed 4 GiB, 65 seats' state, the RoPE
/// tables and the fast profile's step scratch; a 115 GiB budget then holds
/// the state pool's 321 buffers and about 1,040,000 positions of KV. The
/// state pool is what limits the seats: at 128 the KV would hold about
/// 150,000 positions. The node's 21.3 GiB of host memory and a 112 GiB
/// host tier fit the 192 GiB VM; a 171 GiB tier would not.
#[test]
fn qwen_fits_one_b200_at_its_whole_context() {
    let shape = &Architecture::Qwen38Dense27B.devices()[0];
    let dims = crate::architecture::QWEN38_DIMS;
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 262_144,
        max_seqs: 64,
        max_batched_tokens: 2048,
        max_prefill_chunk: 256,
        draft_tokens: 3,
        max_requests: 64,
    };
    let reserve = cuda_device_reserve_bytes(shape, &sizing);
    assert_eq!(reserve / 100_000_000, 348, "{reserve}");
    let scratch = recurrent_step_scratch_bytes(&dims, &sizing);
    assert_eq!(scratch / 100_000_000, 178, "{scratch}");
    // The pack's data size: the schema 1 modelwrap pack of the checkpoint,
    // every file of the repository at its revision.
    let pack = 30_890_057_728;
    let budget = 115u64 << 30;
    assert_eq!(recurrent_state_buffers(&sizing, &DS_CACHE), 321);
    let blocks =
        (budget - 321 * dims.state_image_bytes()) / recurrent_kv_block_bytes(&dims, &sizing) - 1;
    assert_eq!(blocks * 16 / 10_000, 104, "{blocks}");
    assert!(budget >= cuda_kv_min_bytes(shape, &sizing, &DS_CACHE));
    let check = |budget: u64, host: u64, gpu: SupportedGpu| {
        check_fits(
            core::slice::from_ref(shape),
            &measured(&sizing, &DS_CACHE, &cuda_on(&[budget]), host),
            &vm(196_608, 1, gpu),
            pack,
        )
    };
    check(budget, 112 << 30, SupportedGpu::B200).unwrap();
    check(budget, 170 << 30, SupportedGpu::B200).unwrap();
    // A 171 GiB tier does not fit beside the node's host memory.
    let err = check(budget, 171 << 30, SupportedGpu::B200).unwrap_err();
    assert!(err.contains("(memory)"), "{err}");
    // What the B200 leaves is under 4 GB more.
    let room = SupportedGpu::B200.memory_bytes - pack - reserve;
    assert!(room - budget < 4_000_000_000, "{room}");
    let err = check(room + 1, 0, SupportedGpu::B200).unwrap_err();
    assert!(err.contains("NVIDIA B200"), "{err}");
    check(room + 1, 0, SupportedGpu::B300).unwrap();
    // At 128 seats the state pool leaves the KV about 150,000 positions.
    let wide = Sizing {
        max_seqs: 128,
        max_requests: 128,
        ..sizing
    };
    let room = SupportedGpu::B200.memory_bytes - pack - cuda_device_reserve_bytes(shape, &wide);
    let kv = (room - recurrent_state_buffers(&wide, &DS_CACHE) * dims.state_image_bytes())
        / recurrent_kv_block_bytes(&dims, &wide)
        * 16;
    assert_eq!(kv / 10_000, 14, "{kv}");
}

/// Qwen4-35B-A3B on one B200 at 128 seats and the whole 1,048,576-position
/// context, steps of 2,048 tokens of prefill chunks of 512, three drafts,
/// blocks of 16. Beside the KV budget is the fixed 4 GiB, 129 seats of
/// about 84.7 MB (a 66.2 MB live image, 18 positions of tail, four kept
/// rows), the RoPE tables and the step scratch of either profile (about
/// 10.0 GB); a 96 GiB budget then holds 168,138 blocks of 433,152 bytes
/// (about 2,690,000 positions) and 457 state buffers: a base a seat and a
/// pooled margin of 328, one per 8,192 positions. The margin's floor of 32
/// alone would leave a cache of about 3,410,000 positions 32 snapshots to
/// continue conversations from. Host memory is 35.2 GiB (128 live
/// requests of 184 MiB, eight preparation slots, the block tables and the
/// headroom); with a 112 GiB host tier that is 147.2 GiB.
#[test]
fn qwen4_fits_one_b200_at_128_seats() {
    let shape = &Architecture::Qwen4Moe35BA3B.devices()[0];
    let dims = crate::architecture::QWEN4_35B_A3B_DIMS;
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 1_048_576,
        max_seqs: 128,
        max_batched_tokens: 2048,
        max_prefill_chunk: 512,
        draft_tokens: 3,
        max_requests: 128,
    };
    let block = sparse_moe_kv_block_bytes(&dims, &sizing);
    assert_eq!(block, 433_152);
    assert_eq!(sparse_moe_seat_bytes(&dims, &sizing), 84_679_680);
    assert_eq!(sparse_moe_pad_blocks(&sizing), 1);
    let reserve = cuda_device_reserve_bytes(shape, &sizing);
    assert_eq!(reserve / 100_000_000, 257, "{reserve}");
    let scratch = sparse_moe_step_scratch_bytes(&dims, &sizing);
    assert_eq!(scratch / 100_000_000, 99, "{scratch}");
    // The modelwrap schema 1 pack's data size (hashOffset).
    let pack = 60_201_803_776;
    let budget = 96u64 << 30;
    let (blocks, states) = sparse_moe_device_pools(&dims, &sizing, budget).unwrap();
    assert_eq!((blocks, states), (168_138, 457));
    assert_eq!(states, 1 + 128 + blocks * 16 / 8192);
    assert!(sparse_moe_pools_bytes(&dims, &sizing, blocks) <= budget);
    assert!(sparse_moe_pools_bytes(&dims, &sizing, blocks + 1) > budget);
    // The seats' floor alone: 161 buffers beside about 3.4 M positions.
    assert_eq!(sparse_moe_state_buffers(&sizing, 0), 161);
    let floor = (budget - 161 * dims.state_image_bytes()) / block - 1;
    assert_eq!(floor * 16 / 100_000, 34, "{floor}");
    assert!(budget >= cuda_kv_min_bytes(shape, &sizing, &DS_CACHE));
    let check = |budget: u64, host: u64, memory: u64, gpu: SupportedGpu| {
        check_fits(
            core::slice::from_ref(shape),
            &measured(&sizing, &DS_CACHE, &cuda_on(&[budget]), host),
            &vm(memory, 1, gpu),
            pack,
        )
    };
    assert_eq!(live_request_bytes(shape, &sizing), 184 << 20);
    assert_eq!(host_memory_bytes(shape, &sizing), 36_000 << 20);
    let tier = 112u64 << 30;
    check(budget, tier, 262_144, SupportedGpu::B200).unwrap();
    check(budget, tier, 150_688, SupportedGpu::B200).unwrap();
    let err = check(budget, tier, 150_687, SupportedGpu::B200).unwrap_err();
    assert!(err.contains("(memory)"), "{err}");
    // What the B200 leaves is under 3.3 GB more.
    let room = SupportedGpu::B200.memory_bytes - pack - reserve;
    assert!(room - budget < 3_300_000_000, "{room}");
    let err = check(room + 1, 0, 262_144, SupportedGpu::B200).unwrap_err();
    assert!(err.contains("NVIDIA B200"), "{err}");
    check(room + 1, 0, 262_144, SupportedGpu::B300).unwrap();
}

/// The published text-only pack, bounded: the shards and files of the
/// released checkpoint, 510.29 GB, under the devices' 510.66 GB.
const DS_PACK_BYTES: u64 = 510_300_000_000;

/// The executor's bank groups hold one `MAX_MODEL_LEN` sequence at least,
/// and its window groups every seat's windows: a bank block is 128
/// entries of 356 bytes for each of the three pooled sources on device 0
/// (136,704 bytes) and 256 entries of 356 on device 1 (91,136); a window
/// block is 256 entries of 528 bytes for each of 20 layers (2,703,360
/// bytes), and on device 1 when drafting the drafter's three more
/// (3,108,864). A window group holds 1 + 64 × ((1 + 3) × 2 + 1) + 32 =
/// 609 blocks with the cache, 225 without.
#[test]
fn deepseek_kv_minimum_is_a_sequence_of_banks_beside_every_seats_windows() {
    let [d0, d1] = Architecture::DeepSeekV41Flash.devices() else {
        panic!()
    };
    let sizing = ds_sizing();
    let undrafted = Sizing {
        draft_tokens: 0,
        ..sizing
    };
    let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
    let bank = |d, s| uniform_kv_bank_block_bytes(d, s);
    let window = |d, s| uniform_kv_window_block_bytes(d, s);
    assert_eq!(
        (bank(p0, &sizing), window(p0, &sizing)),
        (136_704, 2_703_360)
    );
    assert_eq!(
        (bank(p1, &sizing), window(p1, &sizing)),
        (91_136, 3_108_864)
    );
    assert_eq!(window(p1, &undrafted), 2_703_360);
    // The host tier still counts a block of every group together.
    assert_eq!(uniform_kv_block_bytes(p0, &sizing), 2_840_064);
    assert_eq!(uniform_kv_block_bytes(p1, &sizing), 3_200_000);
    assert_eq!(uniform_kv_block_bytes(p1, &undrafted), 2_794_496);
    let no_cache = CacheConfig {
        enabled: false,
        ..DS_CACHE
    };
    assert_eq!(uniform_kv_window_blocks(p0, &sizing, &DS_CACHE), 609);
    assert_eq!(uniform_kv_window_blocks(p1, &sizing, &DS_CACHE), 609);
    assert_eq!(uniform_kv_window_blocks(p1, &sizing, &no_cache), 225);
    // 2^20 positions are 4,096 blocks and the null block; 2^17, 512.
    assert_eq!(
        cuda_kv_min_bytes(d0, &sizing, &DS_CACHE),
        4097 * 136_704 + 609 * 2_703_360
    );
    assert_eq!(
        cuda_kv_min_bytes(d1, &sizing, &DS_CACHE),
        4097 * 91_136 + 609 * 3_108_864
    );
    assert_eq!(
        cuda_kv_min_bytes(d1, &undrafted, &DS_CACHE),
        4097 * 91_136 + 609 * 2_703_360
    );
    let short = Sizing {
        max_model_len: 1 << 17,
        ..sizing
    };
    assert_eq!(
        cuda_kv_min_bytes(d0, &short, &DS_CACHE),
        513 * 136_704 + 609 * 2_703_360
    );
    assert_eq!(
        cuda_kv_min_bytes(d1, &short, &DS_CACHE),
        513 * 91_136 + 609 * 3_108_864
    );
    // The seats, the step and the cache size the windows; the context does not.
    let crowded = Sizing {
        max_seqs: 128,
        ..short
    };
    assert_eq!(
        uniform_kv_window_blocks(p1, &crowded, &DS_CACHE),
        1 + 128 * 9 + 32
    );
    assert_eq!(
        cuda_kv_min_bytes(d1, &short, &no_cache),
        513 * 91_136 + 225 * 3_108_864
    );
    // A block rounds up to 16 bytes per group: at two positions, device
    // 0's bank is 3 × 356 = 1,068 bytes, held in 1,072, and a window
    // group holds 1 + 64 × (4 × 65 + 1) + 4,096 blocks.
    let tiny = Sizing {
        kv_block_size: 2,
        ..short
    };
    assert_eq!(uniform_kv_bank_block_bytes(p0, &tiny), 1_072);
    assert_eq!(uniform_kv_window_block_bytes(p0, &tiny), 20 * 2 * 528);
    assert_eq!(
        uniform_kv_window_blocks(p0, &tiny, &DS_CACHE),
        1 + 64 * 261 + 4096
    );
    // The host tier's least is two blocks of every group of each device.
    assert_eq!(
        cuda_kv_host_min_bytes(d0, &sizing, &DS_CACHE, 1),
        2 * 2_840_064
    );
    assert_eq!(
        cuda_kv_host_min_bytes(d1, &sizing, &DS_CACHE, u64::MAX),
        2 * 3_200_000
    );
}

/// DeepSeek-V4.1 at its whole 2^20-position window on two B300s. The step's
/// scratch grows with its rows times the context (the indexer scores every
/// visible entry: 2.1 MB a row on device 1, 1.06 MB on device 0), so the
/// step size decides: undrafted at 8,192-token steps device 1 keeps
/// 10.2 GB of KV room, drafting three at 4,096-token steps 10.8 GB (the
/// least KV is about 2.0 and 2.2 GB, and the room holds about 21 whole
/// sequences of banks), and drafting three at 8,192-token steps device 1's
/// weights and reserve alone pass its memory, so that is refused at any
/// budget.
#[test]
fn deepseek_fits_two_b300s_at_its_whole_window_by_its_step() {
    let devices = Architecture::DeepSeekV41Flash.devices();
    let [d0, d1] = devices else { panic!() };
    let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
    let room = |d: &Shape, s: &Sizing| {
        (SUPPORTED_GPU_MEMORY_BYTES as i128)
            - device_weights_bytes(d, s).unwrap() as i128
            - cuda_device_reserve_bytes(d, s) as i128
    };
    let check = |s: &Sizing, budgets: &[u64]| {
        check_fits(
            devices,
            &measured(s, &DS_CACHE, &cuda_on(budgets), 0),
            &vm(196_608, 2, SupportedGpu::B300),
            DS_PACK_BYTES,
        )
    };
    for (draft_tokens, step, room1) in [(0, 8192, 10_233_054_144), (3, 4096, 10_779_355_392)] {
        let sizing = Sizing {
            draft_tokens,
            max_batched_tokens: step,
            ..ds_sizing()
        };
        let (room0, got1) = (room(d0, &sizing), room(d1, &sizing));
        assert_eq!(got1, room1, "drafts {draft_tokens}");
        let (room0, room1) = (room0 as u64, room1 as u64);
        let min0 = cuda_kv_min_bytes(d0, &sizing, &DS_CACHE);
        let min1 = cuda_kv_min_bytes(d1, &sizing, &DS_CACHE);
        assert!(
            min0 < room0 && min1 < room1,
            "{min0} {room0} {min1} {room1}"
        );
        // The banks the room holds beside the windows, on the tighter device.
        let windows = uniform_kv_window_blocks(p1, &sizing, &DS_CACHE);
        let banks = (room1 - windows * uniform_kv_window_block_bytes(p1, &sizing))
            / uniform_kv_bank_block_bytes(p1, &sizing);
        assert!(banks / 4096 >= 21, "{banks}");
        assert_eq!(check(&sizing, &[room0, room1]), Ok(()));
        assert_eq!(check(&sizing, &[min0, min1]), Ok(()));
        let err = check(&sizing, &[room0, room1 + 1]).unwrap_err();
        assert!(
            err.starts_with("device 1:") && err.contains("device memory"),
            "{err}"
        );
        let err = check(&sizing, &[room0 + 1, room1]).unwrap_err();
        assert!(
            err.starts_with("device 0:") && err.contains("device memory"),
            "{err}"
        );
        let err = check(&sizing, &[room0, min1 - 1]).unwrap_err();
        assert!(
            err.starts_with("device 1:") && err.contains("smallest"),
            "{err}"
        );
    }
    let crowded = Sizing {
        draft_tokens: 3,
        max_batched_tokens: 8192,
        ..ds_sizing()
    };
    assert_eq!(room(d1, &crowded), -317_978_368);
    let min = [d0, d1].map(|d| cuda_kv_min_bytes(d, &crowded, &DS_CACHE));
    let err = check(&crowded, &min).unwrap_err();
    assert!(
        err.starts_with("device 1:") && err.contains("device memory"),
        "{err}"
    );
    // A step's index scratch is its rows times a row's: 2 bytes a visible
    // entry and a mask word per 32 candidate blocks of 8.
    assert_eq!(
        index_scratch_row_bytes(p1, &crowded),
        2 * 1_048_577 + 4 * 4097
    );
    assert_eq!(
        index_scratch_row_bytes(p0, &crowded),
        2 * 524_289 + 4 * 2049
    );
    assert_eq!(step_scratch_rows(p1, &crowded), 8192);
    let few = Sizing {
        max_batched_tokens: 256,
        ..crowded
    };
    // A draft pass computes every slot of every drafting row.
    assert_eq!(step_scratch_rows(p0, &few), 64 * 5);
    // Undrafted, device 1 loads no drafter.
    let undrafted = Sizing {
        draft_tokens: 0,
        ..crowded
    };
    assert_eq!(
        device_weights_bytes(d1, &undrafted),
        Some(259_790_000_000 - 9_257_000_000)
    );
    assert_eq!(device_weights_bytes(d1, &crowded), Some(259_790_000_000));
}

/// The fit arithmetic at the released sizes with a 2^17-position context:
/// device 0 holds 250.87 GB of weights and device 1 259.79 GB, each
/// beside its KV budget and the executor's reserve on a 287.4 GB B300.
#[test]
fn deepseek_fits_two_b300s_at_a_131072_position_context() {
    let devices = Architecture::DeepSeekV41Flash.devices();
    let sizing = Sizing {
        max_model_len: 1 << 17,
        ..ds_sizing()
    };
    let [d0, d1] = devices else { panic!() };
    let [p0, p1] = &crate::architecture::DEEPSEEK_V41_FLASH_DIMS;
    let reserve0 = cuda_device_reserve_bytes(d0, &sizing);
    let reserve1 = cuda_device_reserve_bytes(d1, &sizing);
    // The step's scratch: device 0's indexers score a bank of half the
    // positions, device 1's holds the head's and the drafter's rows.
    assert_eq!((reserve0, reserve1), (10_383_024_128, 12_334_278_528));
    let room0 = SUPPORTED_GPU_MEMORY_BYTES - p0.weights_bytes - reserve0;
    let room1 = SUPPORTED_GPU_MEMORY_BYTES - p1.weights_bytes - reserve1;
    // About 26 GB of KV on device 0 and 15 GB on device 1.
    assert_eq!(room0 / 1_000_000_000, 26, "{room0}");
    assert_eq!(room1 / 1_000_000_000, 15, "{room1}");
    let min0 = cuda_kv_min_bytes(d0, &sizing, &DS_CACHE);
    let min1 = cuda_kv_min_bytes(d1, &sizing, &DS_CACHE);
    assert_eq!(
        (min0, min1),
        (
            513 * 136_704 + 609 * 2_703_360,
            513 * 91_136 + 609 * 3_108_864
        )
    );
    assert!(min0 < room0 && min1 < room1);

    let memory_mib = 196_608;
    let check = |budgets: &[u64], gpus: u64, pack: u64, host: u64| {
        check_fits(
            devices,
            &measured(&sizing, &DS_CACHE, &cuda_on(budgets), host),
            &vm(memory_mib, gpus, SupportedGpu::B300),
            pack,
        )
    };
    assert_eq!(check(&[room0, room1], 2, DS_PACK_BYTES, 0), Ok(()));
    assert_eq!(check(&[min0, min1], 2, DS_PACK_BYTES, 0), Ok(()));
    // More GPUs than devices are attested and left idle.
    assert_eq!(check(&[room0, room1], 8, DS_PACK_BYTES, 0), Ok(()));
    // One byte over on either device, or under its least.
    let err = check(&[room0 + 1, room1], 2, DS_PACK_BYTES, 0).unwrap_err();
    assert!(
        err.starts_with("device 0:") && err.contains("device memory"),
        "{err}"
    );
    let err = check(&[room0, room1 + 1], 2, DS_PACK_BYTES, 0).unwrap_err();
    assert!(
        err.starts_with("device 1:") && err.contains("device memory"),
        "{err}"
    );
    let err = check(&[min0 - 1, room1], 2, DS_PACK_BYTES, 0).unwrap_err();
    assert!(
        err.starts_with("device 0:") && err.contains("smallest"),
        "{err}"
    );
    let err = check(&[room0, min1 - 1], 2, DS_PACK_BYTES, 0).unwrap_err();
    assert!(
        err.starts_with("device 1:") && err.contains("smallest"),
        "{err}"
    );
    // Device 0's room is not device 1's: the same budget on both does not
    // fit.
    assert!(check(&[room0, room0], 2, DS_PACK_BYTES, 0).is_err());
    // The wrong device count, either way, and too few GPUs.
    for budgets in [&[room0][..], &[room0, room1, room1][..]] {
        let err = check(budgets, 3, DS_PACK_BYTES, 0).unwrap_err();
        assert!(err.contains("runs on 2 devices"), "{err}");
    }
    let err = check(&[room0, room1], 1, DS_PACK_BYTES, 0).unwrap_err();
    assert!(err.contains("runs on 2 GPUs"), "{err}");
    // A pack heavier than the devices' bounds together is not this model.
    let total = p0.weights_bytes + p1.weights_bytes;
    assert_eq!(check(&[room0, room1], 2, total, 0), Ok(()));
    let err = check(&[room0, room1], 2, total + 1, 0).unwrap_err();
    assert!(err.contains("weights pack"), "{err}");
    // A host tier gives every pool of both devices two blocks, or is none.
    let least: u64 = devices
        .iter()
        .zip([room0, room1])
        .map(|(d, b)| cuda_kv_host_min_bytes(d, &sizing, &DS_CACHE, b))
        .sum();
    assert_eq!(check(&[room0, room1], 2, DS_PACK_BYTES, least), Ok(()));
    let err = check(&[room0, room1], 2, DS_PACK_BYTES, least - 1).unwrap_err();
    assert!(err.contains("its host pools need"), "{err}");
    // And the VM holds the tier.
    let err = check(&[room0, room1], 2, DS_PACK_BYTES, (memory_mib << 20) - 1).unwrap_err();
    assert!(err.contains("(memory)"), "{err}");
    // A block of the pooled sources holds whole entries.
    let odd = Sizing {
        kv_block_size: 15,
        ..sizing
    };
    let err = check_fits(
        devices,
        &measured(&odd, &DS_CACHE, &cuda_on(&[room0, room1]), 0),
        &vm(memory_mib, 2, SupportedGpu::B300),
        DS_PACK_BYTES,
    )
    .unwrap_err();
    assert!(
        err.starts_with("device 0:") && err.contains("pooling ratio 2"),
        "{err}"
    );

    // The cpu executor runs both devices' pools in host memory.
    let cpu = ExecutorSettings::Cpu { kv_blocks: 64 };
    let per_block = 256 * (534 + 20 * 528 + 356 + 20 * 528 + 3 * 528);
    let host = |mib| {
        check_fits(
            devices,
            &measured(&sizing, &DS_CACHE, &cpu, 0),
            &vm(mib, 0, SupportedGpu::B300),
            0,
        )
    };
    // One node reads both devices' output: DeepSeek-V4.1's reading.
    assert_eq!(
        devices[0].output_bytes_per_token,
        devices[1].output_bytes_per_token
    );
    let needed = host_memory_bytes(&devices[0], &sizing) + 64 * per_block;
    assert_eq!(host(needed.div_ceil(1 << 20)), Ok(()));
    assert!(host(needed / (1 << 20) - 1).is_err());
}

#[test]
fn resources_fit_the_vm_and_gpus() {
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 131_072,
        max_seqs: 64,
        max_batched_tokens: 8192,
        max_prefill_chunk: 4096,
        draft_tokens: 0,
        max_requests: 8,
    };
    let cache = CacheConfig {
        enabled: true,
        idle_ttl_secs: 900,
        max_age_secs: 3600,
    };
    let kv = cuda(64 << 30);
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache, &kv, 0),
            &vm(65_536, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_ok()
    );
    // A preparation slot is 1,082,130,432 bytes at the caps: a 32 MiB body
    // read with both parses (the body and 3 × 32 MiB of text, 512 bytes for
    // each of 2^18 values) and prepared from its tree (32 MiB of text, 160
    // bytes a value) with preparation scratch (22 × 32 MiB).
    assert_eq!(preparation_slot_bytes(), 1_082_130_432);
    // A live request keeps 148,897,792 bytes (142 MiB) to its last token:
    // 131,072 positions of ids (48), 65,536 tokens of output (992), what it
    // keeps of a 32 MiB body (2 a byte, 32 for each of 2^18 values) and 2 MiB.
    assert_eq!(live_request_bytes(FLASH, &sizing), 148_897_792);
    let live = live_request_bytes(FLASH, &sizing);
    let one = Sizing {
        max_requests: 1,
        ..sizing
    };
    let tables = 64 * 8192 * 8;
    assert_eq!(
        host_memory_bytes(FLASH, &one) - tables - PROCESS_HEADROOM_BYTES,
        1_082_130_432 + live
    );
    // Drafting adds the drafter group's block tables to the host mirror
    // (and to the device's): a third 64 × 8,192 × 4 bytes.
    for k in 1..=3 {
        let drafting = Sizing {
            draft_tokens: k,
            ..one
        };
        assert_eq!(kv_groups(k), 3);
        assert_eq!(
            host_memory_bytes(FLASH, &drafting) - host_memory_bytes(FLASH, &one),
            64 * 8192 * 4
        );
    }
    assert_eq!(kv_groups(0), 2);
    let near = |n| Sizing {
        max_requests: n,
        ..sizing
    };
    // Requests past the eight preparation slots add only what a live
    // request keeps.
    assert_eq!(preparation_slots(&near(5)), 5);
    assert_eq!(preparation_slots(&near(374)), u64::from(PREPARATION_SLOTS));
    assert_eq!(
        host_memory_bytes(FLASH, &near(374)) - host_memory_bytes(FLASH, &near(8)),
        366 * live
    );
    // Three requests, the headroom and the tables fit 8 GiB; four do not.
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&near(3), &cache, &kv, 0),
            &vm(8192, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_ok()
    );
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&near(4), &cache, &kv, 0),
            &vm(8192, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_err()
    );
    // Near the limit: eight preparation slots and 374 live requests fit 64
    // GiB; 375 do not.
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&near(374), &cache, &kv, 0),
            &vm(65_536, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_ok()
    );
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&near(375), &cache, &kv, 0),
            &vm(65_536, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_err()
    );
    // The cuda executor needs a GPU.
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache, &kv, 0),
            &vm(65_536, 0, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_err()
    );
    // Block size 1 at the longest model length: 2^20 entries per slot.
    let tables = Sizing {
        kv_block_size: 1,
        max_model_len: caps::MAX_MODEL_LEN,
        max_seqs: caps::MAX_SEQS,
        ..sizing
    };
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&tables, &cache, &kv, 0),
            &vm(16_384, 8, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_err()
    );
    // The cpu executor's KV is host memory: 2^20 blocks of 16 positions
    // are 3.4 TiB.
    let cpu = |kv_blocks| ExecutorSettings::Cpu { kv_blocks };
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache, &cpu(1024), 0),
            &vm(65_536, 0, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_ok()
    );
    assert!(
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache, &cpu(1 << 20), 0),
            &vm(65_536, 0, SupportedGpu::B300),
            FIXTURE_PACK
        )
        .is_err()
    );
}

/// The cpu executor's host memory: K, V and taps in f32, and a recurrent
/// model's state pool and seats, each with and without drafting.
#[test]
fn the_cpu_executors_pools_are_counted_as_it_keeps_them() {
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 16_384,
        max_seqs: 4,
        max_batched_tokens: 512,
        max_prefill_chunk: 512,
        draft_tokens: 0,
        max_requests: 8,
    };
    let drafting = Sizing {
        draft_tokens: 3,
        ..sizing
    };
    let off = CacheConfig {
        enabled: false,
        ..DS_CACHE
    };
    let kv =
        |a: Architecture, s: &Sizing, c: &CacheConfig| cpu_kv_bytes(&a.devices()[0], s, c, 4097);
    // MiMo: 222,720 BF16 bytes a position, and for each draft depth 5,120
    // more and a tap of 4,096 f32 a block.
    let mimo = Architecture::MimoV26Flash;
    assert_eq!(kv(mimo, &sizing, &off), 4097 * 16 * 2 * 222_720);
    assert_eq!(
        kv(mimo, &drafting, &off),
        4097 * (16 * 2 * (222_720 + 3 * 5_120) + 3 * 16_384)
    );
    // Qwen3.5-2B: 12,288 BF16 bytes a position, 9 state buffers (21 with
    // the cache), and 4 seats; drafting, 2,048 bytes a position more and a
    // tap of 2,048 f32.
    let qwen = Architecture::Qwen35Dense2B;
    let dims = &crate::architecture::QWEN35_2B_DIMS;
    let image = dims.state_image_bytes();
    let seats = |s: &Sizing| 4 * recurrent_seat_bytes(dims, s);
    assert_eq!(
        kv(qwen, &sizing, &off),
        4097 * 16 * 2 * 12_288 + 9 * image + seats(&sizing)
    );
    assert_eq!(
        kv(qwen, &drafting, &DS_CACHE),
        4097 * (16 * 2 * (12_288 + 2_048) + 2_048 * 4) + 21 * image + seats(&drafting)
    );
    // Qwen4: 21 state buffers (a base a seat, a margin of 16, the zero).
    let qwen4 = Architecture::Qwen4Moe35BA3B;
    let dims = &crate::architecture::QWEN4_35B_A3B_DIMS;
    assert_eq!(
        kv(qwen4, &sizing, &off),
        4097 * 16 * 2 * dims.row_kv_bytes_per_position()
            + 21 * dims.state_image_bytes()
            + 4 * sparse_moe_seat_bytes(dims, &sizing)
    );
}

/// A one-device model without a weights bound is bounded by its pack; a
/// model split across devices states one for each.
#[test]
fn a_split_model_states_its_weights() {
    let sizing = Sizing {
        max_model_len: 1 << 17,
        ..ds_sizing()
    };
    let devices = [*FLASH, *FLASH];
    let fits = |devices: &[Shape], budgets: &[u64]| {
        check_fits(
            devices,
            &measured(&sizing, &DS_CACHE, &cuda_on(budgets), 0),
            &vm(196_608, 2, SupportedGpu::B300),
            FLASH_PACK,
        )
    };
    let budget = 64 << 30;
    assert_eq!(fits(&devices[..1], &[budget]), Ok(()));
    let err = fits(&devices, &[budget, budget]).unwrap_err();
    assert!(err.contains("device 0 states no weights bound"), "{err}");
}

#[test]
fn kv_device_bytes_hold_the_pools_at_their_smallest() {
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 131_072,
        max_seqs: 64,
        max_batched_tokens: 8192,
        max_prefill_chunk: 4096,
        draft_tokens: 0,
        max_requests: 8,
    };
    let cache = |enabled| CacheConfig {
        enabled,
        idle_ttl_secs: 900,
        max_age_secs: 3600,
    };
    // Sliding: R = ⌈127/16⌉ + 1 = 9; 1 + 64 × (4 × 9 + 1) + 512 = 2,881
    // blocks, one pad more, × 16 × 199,680. Global: 8,192 + 1 blocks,
    // one pad more, × 16 × 23,040.
    assert_eq!(
        cuda_kv_min_bytes(FLASH, &sizing, &cache(true)),
        12_228_280_320
    );
    // Without the cache, no retained windows: 1 + 64 × 10 + 512 = 1,153.
    assert_eq!(
        cuda_kv_min_bytes(FLASH, &sizing, &cache(false)),
        6_707_527_680
    );
    // Drafting k tokens adds a drafter pool of the sliding pool's
    // blocks, each 16 positions × k × 5,120 bytes and a tap of k × 16 KiB.
    for k in 1..=3u64 {
        let drafting = Sizing {
            draft_tokens: u32::try_from(k).unwrap(),
            ..sizing
        };
        assert_eq!(
            cuda_kv_min_bytes(FLASH, &drafting, &cache(true)),
            12_228_280_320 + 2_882 * (16 * k * 5_120 + k * 16_384)
        );
    }
    let min = cuda_kv_min_bytes(FLASH, &sizing, &cache(true));
    let fits = |bytes| {
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache(true), &cuda(bytes), 0),
            &vm(65_536, 1, SupportedGpu::B300),
            FIXTURE_PACK,
        )
    };
    assert!(fits(min).is_ok());
    assert!(fits(min - 1).is_err());
}

/// The shape every check below is held to.
const FLASH: &Shape = &crate::architecture::MIMO_V26_FLASH;

/// The weights pack in the gateway's fixture: 17,419,419,648 bytes.
const FIXTURE_PACK: u64 = 17_419_419_648;

/// MiMo-V2.6-Flash's checkpoint, about 177.7 GB.
const FLASH_PACK: u64 = 177_700_003_840;

#[test]
fn the_device_holds_kv_weights_and_the_executors_reserve() {
    let sizing = Sizing {
        kv_block_size: 16,
        max_model_len: 131_072,
        max_seqs: 64,
        max_batched_tokens: 8192,
        max_prefill_chunk: 4096,
        draft_tokens: 0,
        max_requests: 8,
    };
    let cache = CacheConfig {
        enabled: true,
        idle_ttl_secs: 900,
        max_age_secs: 3600,
    };
    // 4 GiB fixed; 8,192 step tokens × 1.25 MiB; the 1.5 GiB expert
    // floor; 64 seats × one sampler row of 1.25 MiB; 64 × 8,192 table
    // entries × 2 groups × 4 bytes; split attention's 64 tokens × 128
    // chunks of partial rows of 16,640 bytes; 131,072 positions × 768
    // bytes of RoPE tables.
    let reserve = cuda_device_reserve_bytes(FLASH, &sizing);
    assert_eq!(split_partial_rows(&sizing), 64 * 128);
    assert_eq!(
        crate::architecture::MIMO_V26_FLASH_DIMS.split_partial_row_bytes,
        16_640
    );
    assert_eq!(
        reserve,
        (4 << 30)
            + 8192 * (5 << 18)
            + 65_536 * (24 << 10)
            + 64 * (5 << 18)
            + 64 * 8192 * 8
            + 64 * 128 * 16_640
            + 131_072 * 768
    );
    assert_eq!(reserve, 16_968_056_832);
    // A sampler row holds an f64 distribution over every id of the head.
    const { assert!(crate::architecture::MIMO_V26_FLASH_DIMS.sampler_row_device_bytes >= 152_576 * 8) };
    // Drafting three tokens: per seat 7 sampler rows, 39 rows of 16 KiB
    // (12 of drafter state, 3 + 24 level rows), 32 KiB of step tables,
    // four global page lists of 8,192 entries and 48 bytes of work items
    // per chunk; a third group's block tables; and the partial rows of
    // 64 rows of four tokens.
    let drafting = Sizing {
        draft_tokens: 3,
        ..sizing
    };
    assert_eq!(sampler_rows(3), 7);
    assert_eq!(drafter_seat_rows(3), 39);
    assert_eq!(split_partial_rows(&drafting), 256 * 128);
    assert_eq!(
        cuda_device_reserve_bytes(FLASH, &drafting),
        (4 << 30)
            + 8192 * (5 << 18)
            + 65_536 * (24 << 10)
            + 64 * (7 * (5 << 18) + 39 * (16 << 10) + (32 << 10) + 8192 * 16 + 128 * 48)
            + 64 * 8192 * 12
            + 256 * 128 * 16_640
            + 131_072 * 768
    );
    for k in 1..=3 {
        assert!(
            cuda_device_reserve_bytes(
                FLASH,
                &Sizing {
                    draft_tokens: k,
                    ..sizing
                }
            ) > reserve
        );
    }
    // Pinned deployments draft three tokens: with the drafter pool in the
    // KV budget and the larger reserve, 64 GiB of KV still fits beside
    // Flash's checkpoint, and the device is still the bound.
    let drafting_reserve = cuda_device_reserve_bytes(FLASH, &drafting);
    assert!(cuda_kv_min_bytes(FLASH, &drafting, &cache) < 64 << 30);
    let fits_drafting = |kv: u64| {
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&drafting, &cache, &cuda(kv), 0),
            &vm(65_536, 8, SupportedGpu::B300),
            FLASH_PACK,
        )
    };
    assert!(fits_drafting(64 << 30).is_ok());
    let room = SUPPORTED_GPU_MEMORY_BYTES - FLASH_PACK - drafting_reserve;
    assert!(fits_drafting(room).is_ok());
    assert!(fits_drafting(room + 1).is_err());
    let fits = |kv: u64, weights: u64, gpus: u64| {
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&sizing, &cache, &cuda(kv), 0),
            &vm(65_536, gpus, SupportedGpu::B300),
            weights,
        )
    };
    // A realistic Flash deployment: 64 GiB of KV beside the checkpoint.
    assert!(fits(64 << 30, FLASH_PACK, 1).is_ok());
    assert!(fits(64 << 30, FLASH_PACK, 8).is_ok());
    // Exactly the device, and one byte past it.
    let room = SUPPORTED_GPU_MEMORY_BYTES - FLASH_PACK - reserve;
    assert!(fits(room, FLASH_PACK, 1).is_ok());
    let err = fits(room + 1, FLASH_PACK, 1).unwrap_err();
    assert!(err.contains(SUPPORTED_GPU), "{err}");
    // The device is what the driver reports, not the HBM it is sold
    // with: a budget that would fill 288 GiB does not fit.
    assert!(fits((288 << 30) - FLASH_PACK - reserve, FLASH_PACK, 1).is_err());
    // A budget that fits only without the weights.
    let without_weights = SUPPORTED_GPU_MEMORY_BYTES - reserve;
    assert!(fits(without_weights, 0, 1).is_ok());
    assert!(fits(without_weights, FIXTURE_PACK, 1).is_err());
    // 288 GiB is more than the device holds, whatever else; and eight
    // GPUs do not widen one node's device.
    assert!(fits(288 << 30, 0, 8).is_err());
    // The node refuses a budget not less than its device's memory; this
    // rule refuses one less than that too, as the reserve is never zero.
    assert!(fits(SUPPORTED_GPU_MEMORY_BYTES, 0, 8).is_err());
    assert!(fits(SUPPORTED_GPU_MEMORY_BYTES - 1, 0, 8).is_err());
}

/// The host tier's size is required, a number of bytes up to its cap,
/// bound into the measured configuration as given, refused with the
/// prefix cache off unless 0, and charged to the VM's memory.
#[test]
fn the_host_tier_size_is_measured_and_charged_to_the_vm() {
    let base = cuda_env();
    assert_eq!(parse_map(&base).unwrap().kv_host_bytes, 32 << 30);
    let mut map = base.clone();
    map.remove(env::KV_HOST_BYTES);
    assert!(parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES));
    for bad in ["", "-1", "1.5", "32GiB", " 1", "0x10"] {
        let mut map = base.clone();
        map.insert(env::KV_HOST_BYTES, bad.into());
        assert!(
            parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES),
            "{bad:?}"
        );
    }
    let mut map = base.clone();
    map.insert(env::KV_HOST_BYTES, caps::KV_HOST_BYTES.to_string());
    assert_eq!(parse_map(&map).unwrap().kv_host_bytes, caps::KV_HOST_BYTES);
    map.insert(env::KV_HOST_BYTES, (caps::KV_HOST_BYTES + 1).to_string());
    assert!(parse_map(&map).unwrap_err().contains(env::KV_HOST_BYTES));
    // Without the prefix cache only 0 parses.
    let mut map = base.clone();
    map.insert(env::PREFIX_CACHE, "false".into());
    let err = parse_map(&map).unwrap_err();
    assert!(
        err.contains(env::KV_HOST_BYTES) && err.contains(env::PREFIX_CACHE),
        "{err}"
    );
    map.insert(env::KV_HOST_BYTES, "0".into());
    assert_eq!(parse_map(&map).unwrap().kv_host_bytes, 0);
    assert!(env::MEASURED.contains(&env::KV_HOST_BYTES));

    // The VM must hold the tier besides everything else: exactly.
    let m = parse_map(&base).unwrap();
    let rest = host_memory_bytes(FLASH, &m.sizing);
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    let fits = |host: u64, memory: u64| {
        check_fits(
            core::slice::from_ref(FLASH),
            &measured(&m.sizing, &m.cache, &m.executor, host),
            &vm(memory, 8, SupportedGpu::B300),
            FIXTURE_PACK,
        )
    };
    let room = 65_536u64 << 20;
    assert!(fits(room - rest, mib(room)).is_ok());
    let err = fits(room - rest + 1, mib(room)).unwrap_err();
    assert!(err.contains(env::KV_HOST_BYTES), "{err}");

    // A tier is none (0) or holds two blocks of every pool: the node
    // refuses to boot with less.
    let least = cuda_kv_host_min_bytes(
        FLASH,
        &m.sizing,
        &m.cache,
        m.executor.kv_device_budgets()[0],
    );
    assert!(least > 1 && least < 32 << 30, "{least}");
    assert!(fits(0, mib(room)).is_ok());
    assert!(fits(least, mib(room)).is_ok());
    for short in [1, least - 1] {
        let err = fits(short, mib(room)).unwrap_err();
        assert!(
            err.contains(env::KV_HOST_BYTES) && err.contains("its host pools need"),
            "{err}"
        );
    }
}

/// What every device of every architecture is counted at: its least device
/// and host pools, reserve, loaded weights, host memory and CPU pools, across block sizes,
/// context lengths, seats, draft widths and the cache switch, folded into
/// one digest a device. A digest moves only with a deliberate change to
/// that device's sizing.
#[test]
fn every_device_keeps_its_sizing() {
    let digest = |shape: &Shape| {
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut fold = |v: u64| {
            for b in v.to_le_bytes() {
                digest = (digest ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for block in [16u32, 64, 256] {
            for len in [4096u32, 262_144] {
                for seats in [1u32, 64, 256] {
                    for draft in [0u32, 1, 3] {
                        for enabled in [false, true] {
                            let sizing = Sizing {
                                kv_block_size: block,
                                max_model_len: len,
                                max_seqs: seats,
                                max_batched_tokens: 2048,
                                max_prefill_chunk: 256,
                                draft_tokens: draft,
                                max_requests: seats,
                            };
                            let cache = CacheConfig {
                                enabled,
                                ..DS_CACHE
                            };
                            let least = cuda_kv_min_bytes(shape, &sizing, &cache);
                            fold(least);
                            for budget in [least, least * 3 + 12_345] {
                                fold(cuda_kv_host_min_bytes(shape, &sizing, &cache, budget));
                            }
                            fold(cuda_device_reserve_bytes(shape, &sizing));
                            fold(device_weights_bytes(shape, &sizing).unwrap_or(0));
                            fold(host_memory_bytes(shape, &sizing));
                            fold(cpu_kv_bytes(shape, &sizing, &cache, 4097));
                        }
                    }
                }
            }
        }
        digest
    };
    let digests: Vec<(&str, usize, u64)> = Architecture::ALL
        .into_iter()
        .filter(|a| a.is_implemented())
        .flat_map(|a| {
            let devices = a.devices().iter().enumerate();
            devices.map(move |(d, shape)| (a.name(), d, digest(shape)))
        })
        .collect();
    assert_eq!(
        digests,
        [
            ("MimoV26Flash", 0, 14_252_883_489_116_761_269),
            ("DeepSeekV41Flash", 0, 28_014_894_849_381_882),
            ("DeepSeekV41Flash", 1, 18_189_816_342_129_413_187),
            ("Qwen38Dense27B", 0, 11_475_553_423_679_137_001),
            ("Qwen35Dense2B", 0, 14_232_060_059_303_803_942),
            ("Qwen35Dense08B", 0, 15_392_188_348_466_886_750),
            ("Qwen4Moe35BA3B", 0, 6_602_027_281_626_060_649),
            ("MuseGlimmer15Dense30B", 0, 1_626_198_484_594_270_292),
        ]
    );
}

/// Muse Glimmer 1.5's shape for its sizing.
const MUSE: Shape = Shape {
    mtp_layers: 7,
    output_bytes_per_token: 992,
    memory: MemoryModel::SharedWindows(crate::architecture::MUSE_GLIMMER_DIMS),
};

/// 128 seats at the whole context, steps of 2,048 tokens, seven drafts.
fn muse_sizing() -> Sizing {
    Sizing {
        kv_block_size: 128,
        max_model_len: 1 << 20,
        max_seqs: 128,
        max_batched_tokens: 2048,
        max_prefill_chunk: 2048,
        draft_tokens: 7,
        max_requests: 128,
    }
}

/// The released dimensions give the KV of `eidola-engine-model`'s configuration a
/// position, and about 25.9 GB of weights on the device, 31.5 GB with the drafter's.
#[test]
fn muse_sizes_follow_its_dimensions() {
    let dims = crate::architecture::MUSE_GLIMMER_DIMS;
    assert_eq!(dims.global_kv_bytes_per_position(), 13_312);
    assert_eq!(dims.sliding_kv_bytes_per_position(), 39_936);
    assert_eq!(dims.drafter_kv_bytes_per_position(), 20_480);
    assert_eq!(dims.rope_bytes_per_position(), 256);
    assert_eq!(dims.weights_bytes(false), 25_908_000_768);
    assert_eq!(dims.weights_bytes(true), 31_453_015_040);
    let sizing = muse_sizing();
    assert_eq!(
        device_weights_bytes(&MUSE, &sizing),
        Some(dims.weights_bytes(true))
    );
    assert_eq!(shared_windows_scratch_bytes(&dims, &sizing), 10_042_335_500);
    // Running drafted, a step's rows at the whole context take most of it.
    let plain = Sizing {
        draft_tokens: 0,
        ..sizing
    };
    assert!(shared_windows_scratch_bytes(&dims, &plain) < 2_000_000_000);
}

/// 128 seats, a 110 GiB budget, a 128 GiB host tier: the floor is 2,321 blocks of each
/// windowed pool, a set 20, and there is a set for each 16,384 positions. No larger
/// global pool fits. The numbers were computed apart from this code.
#[test]
fn muse_pools_split_what_the_floor_leaves_by_conversation() {
    let dims = crate::architecture::MUSE_GLIMMER_DIMS;
    let sizing = muse_sizing();
    assert_eq!(shared_window_floor_blocks(&dims, &sizing), 2_321);
    assert_eq!(window_set_blocks(&dims, &sizing), 20);
    let budget = 110u64 << 30;
    let pools =
        |cache: &CacheConfig, budget| shared_windows_device_pools(&dims, &sizing, cache, budget);
    let off = CacheConfig {
        enabled: false,
        ..DS_CACHE
    };
    assert_eq!(pools(&DS_CACHE, budget), Some((34_254, 7_681)));
    assert_eq!(pools(&off, budget), Some((58_580, 2_321)));
    for cache in [DS_CACHE, off] {
        let bytes = |n| shared_windows_pools_bytes(&dims, &sizing, &cache, n);
        let (n, _) = pools(&cache, budget).unwrap();
        assert!(bytes(n) <= budget && bytes(n + 1) > budget);
        let least = cuda_kv_min_bytes(&MUSE, &sizing, &cache);
        assert_eq!(pools(&cache, least).unwrap().0, 8_193);
        assert_eq!(pools(&cache, least - 1), None);
    }
    assert_eq!(cuda_kv_min_bytes(&MUSE, &sizing, &DS_CACHE), 42_152_755_200);

    let block = SharedWindowBlockBytes::of(&dims, &sizing);
    let host = |bytes| shared_windows_host_pools(&dims, &sizing, block, bytes);
    assert_eq!(host(128 << 30), Some((47_161, 7_381)));
    let least = cuda_kv_host_min_bytes(&MUSE, &sizing, &DS_CACHE, budget);
    assert_eq!(least, 382_205_952);
    assert_eq!(host(least), Some((129, 21)));
    assert_eq!(host(least - 1), None);
}

/// Every running sequence's window and its row fit the floor, wherever blocks cut them
/// and however the step's tokens are shared out.
#[test]
fn the_floor_holds_every_running_window() {
    let dims = crate::architecture::MUSE_GLIMMER_DIMS;
    let mut seed = 7u64;
    let mut below = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    for (kv_block_size, draft_tokens) in [(16, 0), (16, 7), (64, 3), (128, 0), (128, 7), (256, 7)] {
        let sizing = Sizing {
            kv_block_size,
            draft_tokens,
            max_seqs: 32,
            ..muse_sizing()
        };
        let b = u64::from(kv_block_size);
        let floor = shared_window_floor_blocks(&dims, &sizing);
        let mut most = 0;
        for _ in 0..4000 {
            let mut left = u64::from(sizing.max_batched_tokens);
            let mut blocks = 1;
            for seat in 0..32u64 {
                // A token at least for each seat still to come.
                let spare = left - (32 - seat);
                let widest = [spare + 1, 3, b + 2][below(3) as usize].min(spare + 1);
                let row = 1 + below(widest);
                left -= row;
                let first = 2_048 + below(8_192);
                let window = first + 1 - dims.window;
                blocks += (first + row - 1) / b - window / b + 1;
            }
            most = most.max(blocks);
        }
        assert!(most <= floor, "{kv_block_size}: {most} of {floor}");
    }
}

/// Muse on one B200 at 128 seats and its whole context: 135 GiB of KV fit beside 31.5 GB
/// of weights and about 15 GB of working memory; 137 GiB do not. Every refusal names what
/// is too small.
#[test]
fn muse_fits_one_b200_at_128_seats() {
    let fits = |sizing: &Sizing, cache: &CacheConfig, kv: u64, host: u64| {
        check_fits(
            &[MUSE],
            &measured(sizing, cache, &cuda(kv), host),
            &vm(393_216, 1, SupportedGpu::B200),
            // Both packs.
            20_000_000_000,
        )
    };
    let sizing = muse_sizing();
    fits(&sizing, &DS_CACHE, 135 << 30, 128 << 30).unwrap();
    let err = fits(&sizing, &DS_CACHE, 137 << 30, 0).unwrap_err();
    assert!(err.contains("executor's reserve"), "{err}");
    let least = cuda_kv_min_bytes(&MUSE, &sizing, &DS_CACHE);
    fits(&sizing, &DS_CACHE, least, 0).unwrap();
    let err = fits(&sizing, &DS_CACHE, least - 1, 0).unwrap_err();
    assert!(err.contains("at their smallest"), "{err}");
    let err = fits(&sizing, &DS_CACHE, 135 << 30, 382_205_951).unwrap_err();
    assert!(err.contains("its host pools need"), "{err}");
    fits(&sizing, &DS_CACHE, 135 << 30, 382_205_952).unwrap();
}

/// The committed deployment's sizes, 120 GiB of KV and a 112 GiB host tier in a 256 GiB
/// VM: 16 GB of the card stay free beside everything counted, and the host holds 35 GiB
/// beside the tier.
#[test]
fn muse_leaves_room_for_confidential_computing() {
    let sizing = muse_sizing();
    let (kv, tier) = (120u64 << 30, 112u64 << 30);
    check_fits(
        &[MUSE],
        &measured(&sizing, &DS_CACHE, &cuda(kv), tier),
        &vm(262_144, 1, SupportedGpu::B200),
        20_000_000_000,
    )
    .unwrap();
    let used = kv
        + device_weights_bytes(&MUSE, &sizing).unwrap()
        + cuda_device_reserve_bytes(&MUSE, &sizing);
    let free = SupportedGpu::B200.memory_bytes - used;
    assert_eq!(free / 1_000_000_000, 16, "{free}");
    assert_eq!(live_request_bytes(&MUSE, &sizing), 184 << 20);
    assert_eq!(host_memory_bytes(&MUSE, &sizing), 35_916 << 20);
}

/// On the CPU both windowed pools follow the count of global blocks as they do on a
/// device, in f32.
#[test]
fn muse_cpu_pools_follow_the_global_count() {
    let dims = crate::architecture::MUSE_GLIMMER_DIMS;
    let sizing = Sizing {
        max_seqs: 2,
        ..muse_sizing()
    };
    let windows = shared_window_blocks(&dims, &sizing, &DS_CACHE, 257);
    assert_eq!(windows, 1 + 2 * 18 + 16 + 2 * 20);
    assert_eq!(
        cpu_kv_bytes(&MUSE, &sizing, &DS_CACHE, 257),
        2 * 128 * (257 * 13_312 + windows * (39_936 + 20_480))
    );
}
