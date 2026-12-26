//! What each platform is told about the apps' languages matches the locales the
//! apps ship. These files are read by the operating system, not by the build, so
//! a language added to `locales/` would otherwise be missing from them silently.

use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    std::fs::read_to_string(repo().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The locale directories of a crate, sorted.
fn shipped(crate_name: &str) -> Vec<String> {
    let dir = repo().join("crates").join(crate_name).join("locales");
    let mut tags: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.path().is_dir())
        .map(|entry| entry.file_name().into_string().unwrap())
        .collect();
    tags.sort();
    assert!(tags.len() > 1, "{crate_name} ships {tags:?}");
    tags
}

/// The strings of a property list's `CFBundleLocalizations`, sorted.
fn declared(plist: &str) -> Vec<String> {
    let text = read(plist);
    let (_, rest) = text
        .split_once("<key>CFBundleLocalizations</key>")
        .unwrap_or_else(|| panic!("{plist} declares no CFBundleLocalizations"));
    let (array, _) = rest
        .split_once("</array>")
        .expect("an array follows the key");
    let mut tags: Vec<String> = array
        .split("<string>")
        .skip(1)
        .map(|item| item.split("</string>").next().unwrap().to_string())
        .collect();
    tags.sort();
    tags
}

#[test]
fn the_bundles_declare_the_languages_the_apps_ship() {
    assert_eq!(
        declared("crates/eidola-gui/Support/Info.plist"),
        shipped("eidola-gui-common")
    );
    assert_eq!(declared("mobile/ios/Info.plist"), shipped("eidola-mobile"));
}

/// Every key the desktop entry translates, it translates into every language.
#[test]
fn the_desktop_entry_speaks_the_languages_the_app_ships() {
    let entry = read("releases/linux/ai.eidola.app.desktop");
    // Desktops match Chinese by region, falling back to the bare language.
    let suffixes: Vec<String> = shipped("eidola-gui-common")
        .iter()
        .filter(|tag| *tag != "en")
        .flat_map(|tag| match tag.as_str() {
            "zh-Hans" => vec!["zh"],
            "zh-Hant" => vec!["zh_TW", "zh_HK", "zh_MO"],
            other => vec![other],
        })
        .map(String::from)
        .collect();
    for key in ["Comment", "Keywords"] {
        assert!(entry.contains(&format!("\n{key}=")), "{key} has no default");
        for suffix in &suffixes {
            assert!(
                entry.contains(&format!("\n{key}[{suffix}]=")),
                "`{key}[{suffix}]` is missing"
            );
        }
    }
}
