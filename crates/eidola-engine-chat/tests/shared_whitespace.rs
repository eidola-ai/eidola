//! The shared prompt rules strip text with Python's whitespace, as this crate's
//! templates do: held to one answer here on every character.

use eidola_common::prompt_rules::is_py_whitespace;

#[test]
fn the_shared_whitespace_is_the_templates() {
    for c in (0..=0x10ffff).filter_map(char::from_u32) {
        assert_eq!(
            is_py_whitespace(c),
            eidola_engine_chat::pysem::is_py_space(c),
            "{c:?}"
        );
    }
}
