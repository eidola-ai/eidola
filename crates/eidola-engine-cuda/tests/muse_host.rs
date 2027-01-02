//! The Muse CUDA executor on host memory, every launch the kernels' own bodies compiled
//! for the host: step for step equal to the CPU reference executor through the real
//! engine, in the exact profile and under the fast profile's plans (whose launches compute
//! the exact values here), eagerly and on the decode rungs; and reproducible between calls.
//! Skipped, saying why, without a C++ compiler.

mod muse_exec;

/// Drafts a step: none, some, and a whole block's.
const WIDTHS: [u32; 3] = [0, 3, 15];

use muse_exec::{DIRECT, EAGER, REPLAY, exact, invariance, library, planning_fast, scenarios};

#[test]
fn the_exact_profile_equals_the_reference() {
    let Some(lib) = library() else { return };
    for k in WIDTHS {
        scenarios::all(&|| exact(&lib), EAGER, k);
    }
}

#[test]
fn the_exact_profiles_rungs_equal_the_reference() {
    let Some(lib) = library() else { return };
    for k in [0, 15] {
        let n = scenarios::all(&|| exact(&lib), DIRECT, k);
        assert!(n > 100, "{n} steps ran a rung");
    }
}

#[test]
fn the_fast_profiles_plans_give_the_references_values() {
    let Some(lib) = library() else { return };
    for k in [0, 15] {
        scenarios::all(&|| planning_fast(&lib), EAGER, k);
    }
}

#[test]
fn the_fast_profiles_rungs_give_the_references_values() {
    let Some(lib) = library() else { return };
    for (path, k) in [(DIRECT, 0), (REPLAY, 15)] {
        let n = scenarios::all(&|| planning_fast(&lib), path, k);
        assert!(n > 100, "{n} steps ran a rung");
    }
}

#[test]
fn a_request_does_not_depend_on_its_schedule() {
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (DIRECT, 0), (EAGER, 15), (DIRECT, 15)] {
        invariance::all(&|| exact(&lib), path, k, 35);
        invariance::all(&|| planning_fast(&lib), path, k, 35);
    }
}

#[test]
fn every_path_gives_the_same_bits() {
    let Some(lib) = library() else { return };
    let paths = [EAGER, DIRECT, REPLAY];
    for k in [0, 15] {
        invariance::across_paths(&|| exact(&lib), &paths, k, 40);
        invariance::across_paths(&|| planning_fast(&lib), &paths, k, 40);
    }
}

#[test]
fn every_draft_width_emits_the_same() {
    let Some(lib) = library() else { return };
    for path in [EAGER, DIRECT] {
        invariance::widths(&|| exact(&lib), path, &[0, 1, 2, 7, 15]);
        invariance::widths(&|| planning_fast(&lib), path, &[0, 1, 2, 7, 15]);
    }
}

/// A width that follows the load: the reference's values at every width and change, and
/// the replies and logits of plain decoding.
#[test]
fn a_width_that_follows_the_load_changes_no_reply() {
    let Some(lib) = library() else { return };
    scenarios::stepped(&|| exact(&lib), EAGER);
    let n = scenarios::stepped(&|| planning_fast(&lib), REPLAY);
    assert!(n > 20, "{n} steps ran a rung");
    for path in [EAGER, DIRECT] {
        invariance::stepped(&|| exact(&lib), path);
    }
    invariance::stepped(&|| planning_fast(&lib), REPLAY);
}

/// Only the widths the steps name have rungs, each for as many rows as run at it.
#[test]
fn every_step_has_its_rungs() {
    use muse_exec::pair::{config, executor};
    let Some(lib) = library() else { return };
    let rungs = |steps: Option<&str>| {
        let mut cfg = config(64, 64, 7);
        cfg.draft_steps = steps.map(|s| eidola_engine::spec::DraftSteps::parse(s).expect("steps"));
        executor(planning_fast(&lib), cfg, REPLAY).rungs()
    };
    let of = |w, rows: &[u32]| rows.iter().map(|&r| (w, r)).collect::<Vec<_>>();
    let whole = [1, 2, 4, 8, 16, 32];
    assert_eq!(rungs(None), [of(0, &whole), of(7, &whole)].concat());
    let stepped = [of(7, &whole[..3]), of(3, &whole[..5]), of(0, &whole)].concat();
    assert_eq!(rungs(Some("7:2-4,3:6-9,0")), stepped);
}

#[test]
fn drafts_wrong_at_any_depth_change_only_the_step_count() {
    let Some(lib) = library() else { return };
    for path in [EAGER, REPLAY] {
        invariance::wrong_at_each_depth(&|| planning_fast(&lib), path, 15);
        invariance::wrong_at_each_depth(&|| exact(&lib), path, 4);
    }
}

#[test]
fn keys_past_the_split_do_not_depend_on_the_schedule() {
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (DIRECT, 15)] {
        invariance::past_the_split(&|| planning_fast(&lib), path, k);
    }
}

/// Sliding layers that split their windows at fixed positions see the same keys.
#[test]
fn split_windows_give_the_references_values() {
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (DIRECT, 15)] {
        scenarios::all(&|| planning_fast(&lib), path.split(), k);
    }
}

#[test]
fn split_windows_do_not_depend_on_the_schedule() {
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (DIRECT, 15)] {
        invariance::all(&|| planning_fast(&lib), path.split(), k, 90);
    }
    invariance::widths(&|| planning_fast(&lib), DIRECT.split(), &[0, 3, 15]);
}

/// Decoding rows that attend apart from a step's prefill: the reference's values, and
/// those of one launch for all, bit for bit.
#[test]
fn decoding_rows_apart_give_the_same() {
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (EAGER, 3), (DIRECT, 15), (EAGER.split(), 3)] {
        scenarios::all(&|| planning_fast(&lib), path.apart(), k);
        invariance::apart(&|| planning_fast(&lib), path, k);
    }
    scenarios::stepped(&|| planning_fast(&lib), REPLAY.apart());
}

/// Every step, drafting or not, runs the target's layers once: one quantiser launch an MLP
/// product, of which the drafter has none.
#[test]
fn a_step_runs_the_target_once() {
    use eidola_engine::engine::Engine;
    use muse_exec::pair::*;
    let Some(lib) = library() else { return };
    for (path, k) in [(EAGER, 0), (EAGER, 15), (DIRECT, 15)] {
        let counts = muse_exec::Counts::default();
        let ex = executor(
            muse_exec::counting(&lib, counts.clone()),
            config(64, 64, k),
            path,
        );
        let mut eng = Engine::new(ex, sched(16, k > 0)).expect("config");
        for id in 0..3 {
            let prompt = TestRng(id.into()).tokens(9 + id, VOCAB);
            let ask = request(id, prompt, params(id), 20, keyed(id));
            eng.submit(ask).expect("submit");
        }
        let mut now = 0;
        while eng.unfinished() > 0 {
            eng.step(now).expect("step");
            now += 1;
        }
        let of = |family| counts.lock().expect("counts").get(family).copied();
        let s = eng.executor().decode_stats();
        let steps = s.eager + s.direct;
        assert!(k == 0 || of("muse_path") > Some(0), "no step drafted");
        let layers = fixture().config().layers.len() as u64;
        assert_eq!(of("muse_quant"), Some(layers * steps), "{path:?} {k}");
        // Every step here has few rows.
        assert_eq!(
            of("muse_norms_few"),
            Some(2 * layers * steps),
            "{path:?} {k}"
        );
    }
}
