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

/// The names of a directory's entries that carry `prefix` and `suffix`, less
/// both, sorted.
fn named(dir: &str, prefix: &str, suffix: &str) -> Vec<String> {
    let mut tags: Vec<String> = std::fs::read_dir(repo().join(dir))
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            Some(name.strip_prefix(prefix)?.strip_suffix(suffix)?.to_string())
        })
        .collect();
    tags.sort();
    tags
}

/// The shells' own words, which the system shows before the app is running.
#[test]
fn the_phone_shells_speak_the_languages_the_app_ships() {
    let shipped = shipped("eidola-mobile");
    assert_eq!(named("mobile/ios/Shell", "", ".lproj"), shipped);

    let project = read("mobile/ios/EidolaShell.xcodeproj/project.pbxproj");
    let (_, rest) = project
        .split_once("knownRegions = (")
        .expect("the project lists its regions");
    let mut regions: Vec<&str> = rest
        .split(')')
        .next()
        .unwrap()
        .split(',')
        .map(|region| region.trim().trim_matches('"'))
        .filter(|region| !region.is_empty() && *region != "Base")
        .collect();
    regions.sort_unstable();
    assert_eq!(regions, shipped);

    // `res/values` is English; a tag with a script is spelled `b+zh+Hant`.
    let mut resources: Vec<String> = named("mobile/android/res", "values-", "")
        .iter()
        .map(|tag| tag.trim_start_matches("b+").replace('+', "-"))
        .collect();
    resources.push("en".into());
    resources.sort();
    assert_eq!(resources, shipped);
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
