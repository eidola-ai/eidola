//! What the shared sizing aid counts for the CPU executor's pools
//! (`engine_deployment::cpu_kv_bytes`) is what the executor allocates for them, over the
//! dev models: every KV block, state buffer and seat.

mod common;

use common::{qwen_loaded, qwen4_loaded};
use eidola_common::architecture::{MemoryModel, QWEN4_MOE_35B_A3B, QWEN38_DENSE_27B, Shape};
use eidola_common::engine_deployment::{
    CacheConfig, Sizing, cpu_kv_bytes, recurrent_seat_bytes, recurrent_state_buffers,
    sparse_moe_seat_bytes, sparse_moe_state_buffers,
};
use eidola_engine_cpu::qwen::QwenCpuExecutor;
use eidola_engine_cpu::qwen4::Qwen4CpuExecutor;
use eidola_server_engine::model::{Served, qwen_dims, qwen4_dims};
use eidola_server_engine::{qwen_cpu_config, qwen4_cpu_config};

const BLOCKS: u32 = 64;

const CACHE: CacheConfig = CacheConfig {
    enabled: true,
    idle_ttl_secs: 900,
    max_age_secs: 7200,
};

fn sizing(draft_tokens: u32) -> Sizing {
    Sizing {
        kv_block_size: 16,
        max_model_len: 512,
        max_seqs: 4,
        max_batched_tokens: 64,
        max_prefill_chunk: 64,
        draft_tokens,
        max_requests: 4,
    }
}

/// The tags and flag the executor keeps with a block of `layers` layers, which the aid
/// leaves to its headroom: eight bytes a row, the tap's four and the flag.
fn instrumentation(layers: u64) -> u64 {
    layers * 16 * 8 + 5
}

#[test]
fn the_qwen_executors_pools_are_the_sizing_aids() {
    let model = qwen_loaded();
    let Served::Qwen {
        model: reference, ..
    } = model.served()
    else {
        panic!("the Qwen dev model")
    };
    let dims = qwen_dims(reference.config());
    let shape = Shape {
        memory: MemoryModel::Hybrid(dims),
        ..QWEN38_DENSE_27B
    };
    for k in [0, 3] {
        let sizing = sizing(k);
        let config = qwen_cpu_config(reference.config(), &sizing, &CACHE, BLOCKS, 0, 512).unwrap();
        let exec = QwenCpuExecutor::new(reference.clone(), config);
        let mut block = exec.block_bytes(0) as u64 - instrumentation(dims.attention_layers);
        if k > 0 {
            block += exec.block_bytes(1) as u64 - instrumentation(1);
        }
        let states = recurrent_state_buffers(&sizing, &CACHE) * dims.state_image_bytes();
        let seats = 4 * recurrent_seat_bytes(&dims, &sizing);
        assert_eq!(
            cpu_kv_bytes(&shape, &sizing, &CACHE, BLOCKS),
            u64::from(BLOCKS) * block + states + seats,
            "drafting {k}"
        );
    }
}

#[test]
fn the_qwen4_executors_pools_are_the_sizing_aids() {
    let model = qwen4_loaded();
    let Served::Qwen4 {
        model: reference, ..
    } = model.served()
    else {
        panic!("the Qwen4 dev model")
    };
    let dims = qwen4_dims(reference.config());
    let shape = Shape {
        memory: MemoryModel::SparseMoe(dims),
        ..QWEN4_MOE_35B_A3B
    };
    for k in [0, 3] {
        let sizing = sizing(k);
        let config = qwen4_cpu_config(reference.config(), &sizing, BLOCKS, 0, 512).unwrap();
        let exec = Qwen4CpuExecutor::new(reference.clone(), config);
        let mut block = exec.block_bytes(0) as u64 - instrumentation(dims.attention_layers);
        if k > 0 {
            block += exec.block_bytes(1) as u64 - instrumentation(1);
        }
        let states =
            sparse_moe_state_buffers(&sizing, u64::from(BLOCKS)) * dims.state_image_bytes();
        let seats = 4 * sparse_moe_seat_bytes(&dims, &sizing);
        assert_eq!(
            cpu_kv_bytes(&shape, &sizing, &CACHE, BLOCKS),
            u64::from(BLOCKS) * block + states + seats,
            "drafting {k}"
        );
    }
}
