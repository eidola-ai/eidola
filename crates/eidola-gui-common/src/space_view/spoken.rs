//! A post as words: what its editor shows, on one line and without markup.
//! It names a post where the post itself is not on screen to be read.

use std::collections::HashMap;

use eidola_app_core::PostReference;
use gpui::SharedString;
use gpui_markdown_editor::render::{FrontMatter, render_readonly};
use gpui_markdown_editor::visible::Visible;
use gpui_markdown_editor::{EditorState, EmbedMap};

use super::SpaceView;
use super::find::post_embed_map;
use super::model::PostData;

/// The words `content` shows. A quote is left out: it belongs to the post it
/// was taken from, and is listed with the quoting post's references.
pub fn spoken_text(content: &str, embeds: &EmbedMap) -> String {
    let state = EditorState::with_markdown(content);
    let tree = gpui_markdown_editor::parse(content);
    let spec = render_readonly(&state, &tree, embeds, FrontMatter::Hide);
    let mut words = String::new();
    for block in &spec.blocks {
        let shown = Visible::new(content, block).text(block.source_range.clone());
        for word in shown.split_whitespace() {
            if !words.is_empty() {
                words.push(' ');
            }
            words.push_str(word);
        }
    }
    words
}

/// The words of posts already asked for, by action id: they are wanted every
/// frame, and finding them parses the post.
#[derive(Default)]
pub(crate) struct SpokenPosts(HashMap<SharedString, SpokenPost>);

struct SpokenPost {
    content: SharedString,
    references: Vec<PostReference>,
    words: SharedString,
}

impl SpokenPosts {
    fn of(&mut self, post: &PostData) -> SharedString {
        let id = post.action_id.clone().unwrap_or_default();
        if let Some(known) = self.0.get(&id)
            && known.content == post.content
            && known.references == post.references
        {
            return known.words.clone();
        }
        let words = SharedString::from(spoken_text(&post.content, &post_embed_map(post)));
        let known = SpokenPost {
            content: post.content.clone(),
            references: post.references.clone(),
            words: words.clone(),
        };
        self.0.insert(id, known);
        words
    }

    pub(crate) fn retain(&mut self, live: impl Fn(&SharedString) -> bool) {
        self.0.retain(|id, _| live(id));
    }
}

impl SpaceView {
    pub(crate) fn spoken_post(&self, post: &PostData) -> SharedString {
        self.spoken.borrow_mut().of(post)
    }
}

#[cfg(test)]
mod tests {
    use super::spoken_text;
    use gpui_markdown_editor::EmbedMap;

    fn spoken(content: &str) -> String {
        spoken_text(content, &EmbedMap::default())
    }

    #[test]
    fn markup_is_not_spoken() {
        assert_eq!(
            spoken("# Heading\n\n**This week: the bargain.** In *Republic* I,"),
            "Heading This week: the bargain. In Republic I,"
        );
        assert_eq!(spoken("> # A heading"), "A heading");
        assert_eq!(spoken("1. first thing\n2. second"), "first thing second");
        assert_eq!(
            spoken("call snake_case not _this_"),
            "call snake_case not this"
        );
        assert_eq!(spoken("```\nlet z = a * b;\n```"), "let z = a * b;");
        assert_eq!(spoken("| a | b |\n| --- | --- |\n| c | d |"), "a b c d");
    }

    #[test]
    fn literal_punctuation_is_spoken() {
        assert_eq!(spoken("`x * y` and *z*"), "x * y and z");
        assert_eq!(spoken("a ` b"), "a ` b");
        assert_eq!(spoken(r"a \* b &amp; c"), "a * b & c");
        assert_eq!(spoken("2 * 3 = 6"), "2 * 3 = 6");
        assert_eq!(spoken("2*3 and *so*"), "2*3 and so");
    }

    #[test]
    fn what_a_post_hides_is_not_spoken() {
        assert_eq!(spoken("---\ntitle: draft\n---\n\nThe body."), "The body.");
        assert_eq!(
            spoken("See [the docs](https://example.com/a?b=c) and ![a kite](kite.png)."),
            "See the docs and a kite."
        );
        let quoting = "I keep snagging on:\n\n{{ embed 1 }}\n\nIf so, then";
        let embeds = EmbedMap::new([(1, "quoted passage".to_string())]);
        assert_eq!(
            spoken_text(quoting, &embeds),
            "I keep snagging on: If so, then"
        );
        assert_eq!(
            spoken(quoting),
            "I keep snagging on: {{ embed 1 }} If so, then",
            "a marker for no quote is text"
        );
    }
}
