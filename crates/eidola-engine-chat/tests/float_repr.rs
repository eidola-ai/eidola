//! The request JSON's float repr (`eidola_common::py_json`, this crate's `json`) held
//! to CPython's, over the fixture `dev/gen_float_repr_cases.py` generates.

use eidola_engine_chat::json::py_float_repr;

/// Every value in the CPython-generated fixture (`dev/gen_float_repr_cases.py`:
/// exact ties between shortest candidates, powers of two, the fixed/exponent
/// switch, subnormals, random bit patterns and decimals) prints exactly as
/// `float.__repr__` does.
#[test]
fn float_repr_matches_cpython() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/float_repr_cases.json"
    );
    let cases: Vec<(String, String)> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(cases.len() > 10_000);
    let mut failures = Vec::new();
    for (bits, expected) in &cases {
        let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
        let got = py_float_repr(x);
        if &got != expected {
            failures.push(format!("{bits}: {got} != {expected}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ, e.g. {:?}",
        failures.len(),
        cases.len(),
        &failures[..failures.len().min(5)]
    );
    // The tie that `{:e}` breaks the other way.
    assert_eq!(py_float_repr(181703637716804.12), "181703637716804.12");
}
