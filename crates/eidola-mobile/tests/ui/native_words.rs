//! The native shells' own words: iOS and Android say the same things in every
//! language the app speaks, and the app's pointer to the bundle sheet names
//! the menu item as the shell does.

use std::collections::BTreeMap;
use std::path::PathBuf;

/// The app's locales, and each one's Android resource directory.
const LANGUAGES: [(&str, &str); 5] = [
    ("en", "values"),
    ("es", "values-es"),
    ("fr", "values-fr"),
    ("zh-Hans", "values-b+zh+Hans"),
    ("zh-Hant", "values-b+zh+Hant"),
];

fn read(path: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Android's strings by name, their placeholders written as iOS writes them.
fn android(directory: &str) -> BTreeMap<String, String> {
    read(&format!("mobile/android/res/{directory}/strings.xml"))
        .lines()
        .filter_map(|line| {
            let line = line.trim().strip_prefix("<string name=\"")?;
            let (name, rest) = line.split_once("\">")?;
            let value = rest.strip_suffix("</string>")?;
            Some((name.to_owned(), value.replace("$s", "$@")))
        })
        .collect()
}

/// iOS's strings by their key, which is the English.
fn ios(language: &str, table: &str) -> BTreeMap<String, String> {
    read(&format!(
        "mobile/ios/Shell/{language}.lproj/{table}.strings"
    ))
    .lines()
    .filter_map(|line| {
        let line = line.strip_prefix('"')?.strip_suffix("\";")?;
        let (key, value) = line.split_once("\" = \"")?;
        Some((key.to_owned(), value.to_owned()))
    })
    .collect()
}

#[test]
fn both_shells_say_the_same_in_every_language() {
    let english = android("values");
    assert!(english.len() >= 10, "read only {english:?}");
    for (language, directory) in LANGUAGES {
        let android = android(directory);
        assert!(android.keys().eq(english.keys()), "{directory}");

        let mut ios_words = ios(language, "Localizable");
        let mut info = ios(language, "InfoPlist");
        assert!(info.remove("NSLocalNetworkUsageDescription").is_some());
        ios_words.append(&mut info);
        let expected: BTreeMap<_, _> = english
            .iter()
            .map(|(name, words)| (words.clone(), android[name].clone()))
            .collect();
        assert_eq!(ios_words, expected, "{language}");
    }
}

#[test]
fn the_app_names_the_bundle_sheet_as_the_shell_does() {
    for (language, directory) in LANGUAGES {
        let about = read(&format!(
            "crates/eidola-mobile/locales/{language}/about.ftl"
        ));
        let pointer = about
            .lines()
            .find(|line| line.starts_with("about-sheet-pointer = "))
            .unwrap();
        let name = &android(directory)["bundle_digest"];
        assert!(pointer.contains(name.as_str()), "{language}: {pointer}");
    }
}
