use super::*;
use serde_json::json;

const LIMIT: usize = eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES;

fn object(v: Value) -> Map<String, Value> {
    v.as_object().expect("an object").clone()
}

/// The body the proxy builds around `messages` and `tools`.
fn built(messages: Value, tools: Option<Value>) -> Value {
    let messages = messages.as_array().unwrap().clone();
    let tools = tools
        .map(|t| t.as_array().unwrap().clone())
        .unwrap_or_default();
    eidola_common::chat_completion_request_body("m", &messages, 64, &tools, true, false, None, None)
}

fn hold(body: &mut Value, mode: UnknownMembers) -> Result<(), RequestRefusal> {
    hold_to_contract(body, mode, LIMIT, true)
}

#[test]
fn a_member_no_route_honors_is_refused_unless_it_changes_nothing() {
    for (key, neutral, honored) in [
        ("n", json!(1), json!(2)),
        (
            "response_format",
            json!({"type": "text"}),
            json!({"type": "json_object"}),
        ),
        ("logprobs", json!(false), json!(true)),
        ("presence_penalty", json!(0), json!(0.5)),
        ("frequency_penalty", json!(0.0), json!(1)),
        ("logit_bias", json!({}), json!({"50256": -100})),
        ("functions", json!([]), json!([{"name": "f"}])),
        ("function_call", json!("auto"), json!({"name": "f"})),
    ] {
        let mut body = json!({"model": "m", "messages": []});
        body[key] = neutral;
        assert_eq!(
            read_members(&object(body.clone())).unwrap(),
            Vec::<String>::new(),
            "{key}"
        );
        body[key] = honored;
        let refusal = read_members(&object(body)).unwrap_err();
        assert_eq!(refusal.param, key);
        assert_eq!(refusal.kind.code(), "unsupported_value");
    }
}

#[test]
fn unknown_members_are_listed_unless_they_say_nothing() {
    let body = object(json!({
        "model": "m", "messages": [], "user": "u", "metadata": {}, "store": null,
        "cache_key": "k", "credentials": [{"token": "t"}], "x_extra": 1,
        "stream_options": {"include_usage": true, "continuous_usage_stats": true},
    }));
    let unknown = read_members(&body).unwrap();
    // In the body's order, which `serde_json`'s map keeps or sorts by the
    // features the build unifies.
    let mut listed = unknown.clone();
    listed.sort();
    assert_eq!(
        listed,
        [
            "cache_key",
            "credentials",
            "stream_options.continuous_usage_stats",
            "user",
            "x_extra"
        ]
    );
    assert!(refuse_unknown(&unknown, UnknownMembers::Drop).is_ok());
    let refusal = refuse_unknown(&unknown, UnknownMembers::Refuse).unwrap_err();
    assert_eq!(
        (refusal.param.as_str(), refusal.kind.code()),
        (unknown[0].as_str(), "unsupported_value")
    );
}

/// A member name too long to quote is refused by the path holding it, and
/// a value the reader quotes is quoted in part.
#[test]
fn a_long_member_name_is_never_quoted() {
    let long = "k".repeat(65);
    let unknown = read_members(&object(
        json!({"model": "m", "messages": [], long.clone(): 1}),
    ))
    .unwrap();
    let refusal = refuse_unknown(&unknown, UnknownMembers::Refuse).unwrap_err();
    assert_eq!(refusal.param, "");
    assert!(!refusal.to_string().contains(&long));
    let mut body = built(
        json!([{"role": "user", "content": "q", long.clone(): 1}]),
        None,
    );
    let refusal = hold(&mut body, UnknownMembers::Refuse).unwrap_err();
    assert_eq!(refusal.param, "messages[0]");
    let mut body = built(
        json!([{"role": "user", "content": "q", &long[..64]: 1}]),
        None,
    );
    let refusal = hold(&mut body, UnknownMembers::Refuse).unwrap_err();
    assert_eq!(refusal.param, format!("messages[0].{}", &long[..64]));
    let role = "r".repeat(4096);
    let mut body = built(json!([{"role": role.clone(), "content": "q"}]), None);
    let refusal = hold(&mut body, UnknownMembers::Drop).unwrap_err();
    assert_eq!(refusal.param, "messages[0]");
    assert!(refusal.to_string().len() < 400, "{refusal}");
}

#[test]
fn the_members_the_proxy_reads_are_typed() {
    for (key, value) in [
        ("temperature", json!("hot")),
        ("stream", json!(1)),
        ("tools", json!(["f"])),
        ("stop", json!([1])),
        ("max_tokens", json!(0)),
        ("max_completion_tokens", json!(1.5)),
        ("stream_options", json!({"include_usage": "yes"})),
    ] {
        let mut body = json!({"model": "m", "messages": []});
        body[key] = value;
        let refusal = read_members(&object(body)).unwrap_err();
        assert!(refusal.param.starts_with(key), "{key}: {refusal}");
        assert_eq!(refusal.kind.code(), "invalid_value");
    }
    let parallel = json!({
        "model": "m", "messages": [], "parallel_tool_calls": false,
        "tools": [{"type": "function", "function": {"name": "f"}}],
    });
    assert_eq!(
        read_members(&object(parallel)).unwrap_err().param,
        "parallel_tool_calls"
    );
    let cap = |v: Value| token_cap(&object(v)).unwrap();
    assert_eq!(
        cap(json!({"max_completion_tokens": null, "max_tokens": 9})),
        Some(9)
    );
    assert_eq!(
        cap(json!({"max_completion_tokens": 5, "max_tokens": 9})),
        Some(5)
    );
}

/// Every depth the shared type is strict at: an unknown member is dropped,
/// or refused by name, and `cache_control` is dropped either way.
#[test]
fn nested_members_are_dropped_or_refused_by_path() {
    let messages = json!([
        {"role": "system", "content": "s", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [
            {"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}
        ]},
        {"role": "assistant", "content": null, "refusal": null, "tool_calls": [
            {"id": "c", "type": "function", "index": 0,
             "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "c", "content": "r"},
    ]);
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
    let mut body = built(messages.clone(), Some(tools.clone()));
    hold(&mut body, UnknownMembers::Drop).unwrap();
    assert!(body["messages"][0].get("cache_control").is_none());
    assert!(
        body["messages"][1]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert!(body["messages"][2].get("refusal").is_none());
    assert!(body["messages"][2]["tool_calls"][0].get("index").is_none());

    // Under a refusing key, only `index` says something the type does not
    // name.
    let mut body = built(messages, Some(tools));
    let refusal = hold(&mut body, UnknownMembers::Refuse).unwrap_err();
    assert_eq!(refusal.param, "messages[2].tool_calls[0].index");
    assert_eq!(refusal.kind.code(), "unsupported_value");

    for (messages, tools, param) in [
        (
            json!([{"role": "user", "content": "q", "x": 1}]),
            None,
            "messages[0].x",
        ),
        (
            json!([{"role": "user", "content": [{"type": "text", "text": "q", "x": 1}]}]),
            None,
            "messages[0].content[0].x",
        ),
        (
            json!([{"role": "user", "content": "q"}]),
            Some(json!([{"type": "function", "function": {"name": "f"}, "x": 1}])),
            "tools[0].x",
        ),
        (
            json!([{"role": "user", "content": "q"}]),
            Some(json!([{"type": "function", "function": {"name": "f", "x": 1}}])),
            "tools[0].function.x",
        ),
        (
            json!([
                {"role": "assistant", "tool_calls": [{"function": {"name": "f", "x": 1}}]},
                {"role": "user", "content": "q"}
            ]),
            None,
            "messages[0].tool_calls[0].function.x",
        ),
    ] {
        let mut body = built(messages.clone(), tools.clone());
        assert_eq!(
            hold(&mut body, UnknownMembers::Refuse).unwrap_err().param,
            param
        );
        let mut body = built(messages, tools);
        hold(&mut body, UnknownMembers::Drop).unwrap();
        let _: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    }
}

/// What the shared type or its subset refuses is refused here, naming where.
#[test]
fn the_shared_type_and_its_subset_refuse_by_member() {
    let user = json!({"role": "user", "content": "q"});
    for (messages, extra, param, code) in [
        (
            json!([{"role": "developer", "content": "d"}, user]),
            json!({}),
            "messages[0]",
            "invalid_value",
        ),
        (
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]}]),
            json!({}),
            "messages[0].content[0]",
            "unsupported_value",
        ),
        (
            json!([user]),
            json!({"temperature": -1}),
            "temperature",
            "invalid_value",
        ),
        (json!([user]), json!({"top_p": 0}), "top_p", "invalid_value"),
        (json!([user]), json!({"stop": ""}), "stop", "invalid_value"),
        (
            json!([user]),
            json!({"tool_choice": "required"}),
            "tool_choice",
            "unsupported_value",
        ),
        (
            json!([user]),
            json!({"continue_final_message": true}),
            "continue_final_message",
            "unsupported_value",
        ),
        (json!([]), json!({}), "messages", "invalid_value"),
    ] {
        let mut body = built(messages, None);
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let refusal = hold(&mut body, UnknownMembers::Drop).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind.code()),
            (param, code),
            "{refusal}"
        );
    }
    let tools = json!([{"type": "function", "function": {"name": "f", "strict": true}}]);
    let mut body = built(json!([user]), Some(tools));
    assert_eq!(
        hold(&mut body, UnknownMembers::Drop).unwrap_err().param,
        "tools[0].function.strict"
    );
}

/// The body is judged at the size its reader sees: padded to the route's
/// limit once a payment and a key are added.
#[test]
fn a_body_past_the_route_s_size_with_its_payment_is_refused() {
    let (spend, _) = crate::eidola_spend_allowance();
    let (key, _) = keyed_allowance();
    let text = |n: usize| json!([{"role": "user", "content": "a".repeat(n)}]);
    let base = serde_json::to_vec(&built(text(0), None)).unwrap().len();
    let fits = LIMIT - spend - key - base;
    hold(&mut built(text(fits), None), UnknownMembers::Drop).unwrap();
    let refusal = hold(&mut built(text(fits + 1), None), UnknownMembers::Drop).unwrap_err();
    assert_eq!(refusal.kind.code(), "request_too_large");
    // Unpaid, the same body fits.
    hold_to_contract(
        &mut built(text(fits + 1), None),
        UnknownMembers::Drop,
        LIMIT,
        false,
    )
    .unwrap();
}

/// [`member_refused`] names a member of every type the request reads: a
/// member added to the type and not there is caught.
#[test]
fn every_member_of_the_request_is_named_when_refused() {
    let named = [
        "model",
        "messages",
        "tools",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stream",
        "add_generation_prompt",
        "stream_options",
        "stop",
        "tool_choice",
        "continue_final_message",
        "reasoning_effort",
        "enable_thinking",
    ];
    // Never built by this proxy: the key, the payment and the declared prefix
    // are added after the body is held to the contract.
    let added = ["cache_key", "credentials", "cached_prefix"];
    for member in contract::members::<ChatCompletionRequest>() {
        assert!(named.contains(member) || added.contains(member), "{member}");
    }
    for member in named {
        let mut body = built(json!([{"role": "user", "content": "q"}]), None);
        body[member] = json!({"x": [1]});
        assert_eq!(member_refused(&body), member);
    }
}

#[test]
fn the_thinking_switch_is_read_in_either_spelling_and_nothing_else_of_the_template() {
    let read = |v: Value| thinking_enable(&object(v));
    assert_eq!(read(json!({})), Ok(None));
    assert_eq!(read(json!({"enable_thinking": false})), Ok(Some(false)));
    assert_eq!(
        read(json!({"chat_template_kwargs": {"enable_thinking": true}})),
        Ok(Some(true))
    );
    assert_eq!(
        read(
            json!({"enable_thinking": true, "chat_template_kwargs": {"enable_thinking": true, "x": null}})
        ),
        Ok(Some(true))
    );
    assert_eq!(
        read(json!({"chat_template_kwargs": {"enable_thinking": null}})),
        Ok(None)
    );
    let refused =
        read(json!({"enable_thinking": true, "chat_template_kwargs": {"enable_thinking": false}}))
            .unwrap_err();
    assert_eq!(
        (refused.param.as_str(), refused.kind),
        ("enable_thinking", RefusalKind::Invalid)
    );
    let refused = read(json!({"chat_template_kwargs": {"enable_thinking": "yes"}})).unwrap_err();
    assert_eq!(refused.param, "chat_template_kwargs.enable_thinking");
    let refused = read(json!({"chat_template_kwargs": {"reasoning_effort": "low"}})).unwrap_err();
    assert_eq!(
        (refused.param.as_str(), refused.kind),
        (
            "chat_template_kwargs.reasoning_effort",
            RefusalKind::Unsupported
        )
    );
    let long = "k".repeat(MAX_QUOTED_NAME_BYTES + 1);
    let refused = read(json!({"chat_template_kwargs": {long: 1}})).unwrap_err();
    assert_eq!(refused.param, "chat_template_kwargs");
    // The members' types are the request's to check.
    for (key, value) in [
        ("enable_thinking", json!("true")),
        ("reasoning_effort", json!(3)),
        ("chat_template_kwargs", json!([])),
    ] {
        let mut body = json!({"model": "m", "messages": []});
        body[key] = value;
        let refusal = read_members(&object(body)).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (key, RefusalKind::Invalid)
        );
    }
}

#[test]
fn a_reasoning_effort_outside_openais_levels_is_refused_by_the_type() {
    let mut body = built(json!([{"role": "user", "content": "q"}]), None);
    body["reasoning_effort"] = json!("max");
    let refusal = hold(&mut body, UnknownMembers::Drop).unwrap_err();
    assert_eq!(
        (refusal.param.as_str(), refusal.kind),
        ("reasoning_effort", RefusalKind::Invalid)
    );
    body["reasoning_effort"] = json!("xhigh");
    body["enable_thinking"] = json!(true);
    hold(&mut body, UnknownMembers::Refuse).unwrap();
}

/// A seed is read on every route: an integer of any size passes the read (an
/// external backend judges its own), anything else is refused as invalid. On
/// an Eidola route the shared type holds it to its range; on a local one,
/// [`local_seed`] holds it to the 32 bits `llama-server` takes, short of the
/// value it reads as "random".
#[test]
fn a_seed_is_held_to_what_the_route_takes() {
    for seed in [json!(0), json!(7), json!(-1), json!(u64::MAX), Value::Null] {
        let body = json!({"model": "m", "messages": [], "seed": seed});
        assert_eq!(read_members(&object(body)).unwrap(), Vec::<String>::new());
    }
    for seed in [json!("7"), json!(7.5), json!(true), json!([7])] {
        let body = json!({"model": "m", "messages": [], "seed": seed});
        let refusal = read_members(&object(body)).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            ("seed", RefusalKind::Invalid)
        );
    }

    let messages = json!([{"role": "user", "content": "hi"}]);
    for (seed, ok) in [
        (json!(0), true),
        (json!(i64::MAX), true),
        (json!(-1), false),
        (json!(i64::MAX as u64 + 1), false),
    ] {
        let mut body = built(messages.clone(), None);
        body["seed"] = seed.clone();
        match hold(&mut body, UnknownMembers::Refuse) {
            Ok(()) => assert!(ok, "{seed}"),
            Err(refusal) => {
                assert!(!ok, "{seed}: {refusal}");
                assert_eq!(
                    (refusal.param.as_str(), refusal.kind),
                    ("seed", RefusalKind::Invalid)
                );
                assert!(!refusal.message.contains(&seed.to_string()), "{refusal}");
            }
        }
    }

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

/// `top_k` and `min_p` are read on every route: an integer `top_k` and a
/// numeric `min_p` pass the read (an external backend judges its own), any
/// other type is refused as invalid. On an Eidola route the shared type holds
/// them to its ranges; on a local one, [`local_sampling`] holds them to the
/// same ranges and `top_k` to the 32 bits `llama-server` reads.
#[test]
fn top_k_and_min_p_are_held_to_what_the_route_takes() {
    for (key, value) in [
        ("top_k", json!(40)),
        ("top_k", json!(-7)),
        ("top_k", json!(u64::MAX)),
        ("min_p", json!(0.05)),
        ("min_p", json!(3)),
        ("top_k", Value::Null),
        ("min_p", Value::Null),
    ] {
        let body = json!({"model": "m", "messages": [], key: value});
        assert_eq!(
            read_members(&object(body)).unwrap(),
            Vec::<String>::new(),
            "{key}: {value}"
        );
    }
    for (key, value) in [
        ("top_k", json!("40")),
        ("top_k", json!(4.5)),
        ("top_k", json!(true)),
        ("min_p", json!("0.1")),
        ("min_p", json!([0.1])),
    ] {
        let body = json!({"model": "m", "messages": [], key: value});
        let refusal = read_members(&object(body)).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (key, RefusalKind::Invalid),
            "{value}"
        );
    }

    let messages = json!([{"role": "user", "content": "hi"}]);
    for (key, value, ok) in [
        ("top_k", json!(0), true),
        ("top_k", json!(-1), true),
        ("top_k", json!(u32::MAX), true),
        ("top_k", json!(-2), false),
        ("top_k", json!(u64::from(u32::MAX) + 1), false),
        ("min_p", json!(0), true),
        ("min_p", json!(1), true),
        ("min_p", json!(0.05), true),
        ("min_p", json!(-0.1), false),
        ("min_p", json!(1.1), false),
    ] {
        let mut body = built(messages.clone(), None);
        body[key] = value.clone();
        match hold(&mut body, UnknownMembers::Refuse) {
            Ok(()) => assert!(ok, "{key}: {value}"),
            Err(refusal) => {
                assert!(!ok, "{key}: {value}: {refusal}");
                assert_eq!(
                    (refusal.param.as_str(), refusal.kind),
                    (key, RefusalKind::Invalid),
                    "{value}"
                );
                assert!(!refusal.message.contains(&value.to_string()), "{refusal}");
            }
        }
    }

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
