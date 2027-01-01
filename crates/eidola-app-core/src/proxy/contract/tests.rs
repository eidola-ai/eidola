use super::*;
use serde_json::json;

const LIMIT: usize = eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES;

/// A body asking for items, as the proxy builds it around `input`.
fn built(input: Value) -> Value {
    json!({"model": "m", "input": input, "max_output_tokens": 64})
}

fn user(text: &str) -> Value {
    json!([{"type": "message", "role": "user", "content": text}])
}

fn hold(body: &Value) -> Result<(), RequestRefusal> {
    let values = check_size(body, LIMIT, true)?;
    check_items(body, values, None)
}

/// What the shared type or its subset refuses is refused here, naming where.
#[test]
fn the_shared_type_and_its_subset_refuse_by_member() {
    hold(&built(user("q"))).unwrap();
    for (member, value, param, kind) in [
        ("input", json!([]), "input", RefusalKind::Invalid),
        (
            "temperature",
            json!(-1),
            "temperature",
            RefusalKind::Invalid,
        ),
        ("top_p", json!(0), "top_p", RefusalKind::Invalid),
        ("stop", json!(""), "stop", RefusalKind::Invalid),
        ("seed", json!(-1), "seed", RefusalKind::Invalid),
        (
            "seed",
            json!(i64::MAX as u64 + 1),
            "seed",
            RefusalKind::Invalid,
        ),
        ("top_k", json!(-2), "top_k", RefusalKind::Invalid),
        ("min_p", json!(1.1), "min_p", RefusalKind::Invalid),
        (
            "reasoning_effort",
            json!("max"),
            "reasoning_effort",
            RefusalKind::Invalid,
        ),
        (
            "tool_choice",
            json!("required"),
            "tool_choice",
            RefusalKind::Unsupported,
        ),
        (
            "tool_choice",
            json!({"type": "function", "name": "f"}),
            "tool_choice",
            RefusalKind::Unsupported,
        ),
        (
            "tools",
            json!([{"type": "function", "name": "f", "strict": true}]),
            "tools[0].strict",
            RefusalKind::Unsupported,
        ),
    ] {
        let mut body = built(user("q"));
        body[member] = value.clone();
        let refusal = hold(&body).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (param, kind),
            "{member}: {value}: {refusal}"
        );
    }
    for (member, value) in [
        ("seed", json!(0)),
        ("seed", json!(i64::MAX)),
        ("top_k", json!(-1)),
        ("top_k", json!(u32::MAX)),
        ("min_p", json!(1)),
        ("reasoning_effort", json!("xhigh")),
        ("tool_choice", json!("none")),
    ] {
        let mut body = built(user("q"));
        body[member] = value.clone();
        hold(&body).unwrap_or_else(|refusal| panic!("{member}: {value}: {refusal}"));
    }
}

/// A name too long to quote is refused by the path holding it, and a value
/// the reader quotes is quoted in part.
#[test]
fn what_a_request_chose_is_never_quoted_at_length() {
    let long = "k".repeat(MAX_QUOTED_NAME_BYTES + 1);
    for (at, name, param) in [
        ("", long.as_str(), ""),
        ("input[0]", long.as_str(), "input[0]"),
        ("input[0]", &long[1..], &*format!("input[0].{}", &long[1..])),
        ("", "x", "x"),
    ] {
        let refusal = RequestRefusal::unknown(at, name);
        assert_eq!(refusal.param, param);
        assert!(!refusal.to_string().contains(&long));
    }
    let mut body = built(user("q"));
    body["reasoning_effort"] = "e".repeat(4096).into();
    let refusal = hold(&body).unwrap_err();
    assert!(refusal.to_string().len() < 400, "{refusal}");
}

/// The body is judged at the size its reader sees: padded to the route's
/// limit once a payment and a key are added.
#[test]
fn a_body_past_the_route_s_size_with_its_payment_is_refused() {
    let (spend, _) = crate::eidola_spend_allowance();
    let (key, _) = keyed_allowance();
    let text = |n: usize| built(user(&"a".repeat(n)));
    let base = serde_json::to_vec(&text(0)).unwrap().len();
    let fits = LIMIT - spend - key - base;
    hold(&text(fits)).unwrap();
    let refusal = hold(&text(fits + 1)).unwrap_err();
    assert_eq!(refusal.kind.code(), "request_too_large");
    // Unpaid, the same body fits.
    check_size(&text(fits + 1), LIMIT, false).unwrap();
}

/// [`member_refused`] names every member a caller's value reaches unread: a
/// member added to the type and not there is caught.
#[test]
fn every_member_of_the_request_is_named_when_refused() {
    let named = [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "tool_choice",
        "reasoning_effort",
    ];
    // Built by the proxy: as what they are, or after the body is held to the
    // contract.
    let built_here = [
        "model",
        "input",
        "tools",
        "max_output_tokens",
        "cache_key",
        "credentials",
        "cached_prefix",
    ];
    // The type's own refusal of a member it has not lists those it has.
    let refusal = serde_json::from_str::<items::Request>(r#"{"?": 1}"#)
        .unwrap_err()
        .to_string();
    let members: Vec<&str> = refusal.split('`').skip(3).step_by(2).collect();
    assert_eq!(members.len(), named.len() + built_here.len(), "{refusal}");
    for member in members {
        assert!(
            named.contains(&member) || built_here.contains(&member),
            "{member}"
        );
    }
    for member in named {
        let mut body = built(user("q"));
        body[member] = json!({"x": [1]});
        assert_eq!(member_refused(&body), member);
    }
}

/// On a local route, a seed is held to the 32 bits `llama-server` takes, short
/// of the value it reads as "random".
#[test]
fn a_seed_is_held_to_what_a_local_model_takes() {
    for (seed, ok) in [
        (None, true),
        (Some(json!(0)), true),
        (Some(json!(LOCAL_MAX_SEED)), true),
        (Some(json!(LOCAL_MAX_SEED + 1)), false),
        (Some(json!(-1)), false),
        (Some(json!(i64::MAX)), false),
    ] {
        let verdict = local_seed(seed.as_ref());
        assert_eq!(verdict.is_ok(), ok, "{seed:?}");
        if let Err(refusal) = verdict {
            assert_eq!(
                (refusal.param.as_str(), refusal.kind),
                ("seed", RefusalKind::Unsupported)
            );
        }
    }
}

/// On a local route, `top_k` and `min_p` are held to the shared type's ranges,
/// and `top_k` to the 32 bits `llama-server` reads.
#[test]
fn top_k_and_min_p_are_held_to_what_a_local_model_takes() {
    let local = |top_k: Option<Value>, min_p: Option<Value>| {
        local_sampling(None, top_k.as_ref(), min_p.as_ref())
    };
    for (top_k, min_p) in [
        (None, None),
        (Some(Value::Null), Some(Value::Null)),
        (Some(json!(-1)), Some(json!(0))),
        (Some(json!(0)), Some(json!(1))),
        (Some(json!(LOCAL_MAX_TOP_K)), Some(json!(0.05))),
    ] {
        local(top_k.clone(), min_p.clone()).unwrap_or_else(|r| panic!("{top_k:?} {min_p:?}: {r}"));
    }
    for (top_k, min_p, param, kind) in [
        (
            Some(json!(LOCAL_MAX_TOP_K + 1)),
            None,
            "top_k",
            RefusalKind::Unsupported,
        ),
        (
            Some(json!(u32::MAX)),
            None,
            "top_k",
            RefusalKind::Unsupported,
        ),
        (Some(json!(-2)), None, "top_k", RefusalKind::Invalid),
        (None, Some(json!(-0.5)), "min_p", RefusalKind::Invalid),
        (None, Some(json!(1.5)), "min_p", RefusalKind::Invalid),
    ] {
        let refusal = local(top_k.clone(), min_p.clone()).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (param, kind),
            "{top_k:?} {min_p:?}"
        );
    }
    // The seed is held there too.
    assert_eq!(
        local_sampling(Some(&json!(-1)), None, None)
            .unwrap_err()
            .param,
        "seed"
    );
}
