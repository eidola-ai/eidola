//! A window's accessibility tree, as a screen reader would receive it, and
//! what a screen reader does with it.
//!
//! ```ignore
//! let tree = a11y::tree(cx, window);
//! let send = tree.named(Role::Button, "Send");
//! a11y::click(cx, window, send);
//! ```
//!
//! Accessibility is off on a test window until the first [`tree`] activates
//! it. From then on every frame builds its tree, and gpui panics, in a debug
//! build, on a tree no platform could take: two nodes with one id, or two
//! focused elements.

// Each test crate that includes this uses its own part of it.
#![allow(dead_code)]

use gpui::accesskit::{Action, NodeId};
use gpui::{AnyWindowHandle, AppContext, Role, TestAppContext};
use serde_json::Value;

/// One frame's tree.
pub struct Tree {
    pub root: Node,
    /// The node holding the keyboard, or the one its holder points at.
    focus: Option<NodeId>,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: NodeId,
    pub role: String,
    pub label: Option<String>,
    /// The probe name, while probes are enabled.
    pub probe: Option<String>,
    pub value: Option<String>,
    pub disabled: bool,
    /// Everything reported about the node, for what has no field here:
    /// `selected`, `expanded`, `toggled`, `position_in_set`, `on_action`, …
    pub aria: Value,
    pub children: Vec<Node>,
}

impl Node {
    /// This node and everything under it, in reading order.
    pub fn walk(&self) -> Vec<&Node> {
        let mut nodes = vec![self];
        nodes.extend(self.children.iter().flat_map(Node::walk));
        nodes
    }

    /// How it is announced as it changes: `"Assertive"`, `"Polite"` or `"Off"`,
    /// or `None` where it inherits that.
    pub fn live(&self) -> Option<&str> {
        self.aria["live"].as_str()
    }

    /// Its name, which for plain text is its value.
    pub fn name(&self) -> Option<&str> {
        if self.is(Role::Label) {
            self.value.as_deref()
        } else {
            self.label.as_deref()
        }
    }

    pub fn is(&self, role: Role) -> bool {
        self.role == format!("{role:?}")
    }
}

impl Tree {
    /// The one node with this role and name.
    #[track_caller]
    pub fn named(&self, role: Role, label: &str) -> &Node {
        self.only(&format!("{role:?} named {label:?}"), |node| {
            node.is(role) && node.name() == Some(label)
        })
    }

    /// The one node annotated with this probe name.
    #[track_caller]
    pub fn probed(&self, name: &str) -> &Node {
        self.only(&format!("node probed as {name:?}"), |node| {
            node.probe.as_deref() == Some(name)
        })
    }

    pub fn focused(&self) -> Option<&Node> {
        let focus = self.focus?;
        self.root.walk().into_iter().find(|node| node.id == focus)
    }

    #[track_caller]
    fn only(&self, wanted: &str, matches: impl Fn(&Node) -> bool) -> &Node {
        let found: Vec<_> = self
            .root
            .walk()
            .into_iter()
            .filter(|node| matches(node))
            .collect();
        let [node] = found[..] else {
            panic!("{} nodes, not one, are a {wanted}:\n{self}", found.len());
        };
        node
    }
}

/// An indented outline, for failure messages.
impl std::fmt::Display for Tree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn outline(node: &Node, depth: usize, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let label = node.name().unwrap_or_default();
            writeln!(f, "{:1$}{2} {label:?}", "", depth * 2, node.role)?;
            node.children
                .iter()
                .try_for_each(|child| outline(child, depth + 1, f))
        }
        outline(&self.root, 0, f)
    }
}

/// The tree of the window's current frame.
pub fn tree(cx: &mut TestAppContext, window: AnyWindowHandle) -> Tree {
    cx.activate_accessibility(window);
    cx.update_window(window, |_, window, _| window.refresh())
        .expect("the window is open");
    cx.run_until_parked();
    let json = cx
        .update_window(window, |_, window, _| window.debug_a11y_tree_json())
        .expect("the window is open")
        .expect("an active window has a tree");
    let json: Value = serde_json::from_str(&json).expect("the dump is JSON");
    let focus = ["active_descendant_focus", "gpui_focus"]
        .iter()
        .find_map(|key| json[key].as_str())
        .map(|key| node_id(&json["nodes"][key]));
    let root = json["root"].as_str().expect("a tree has a root");
    Tree {
        root: node(&json["nodes"], root),
        focus,
    }
}

/// Activate a node, as a screen reader does.
#[track_caller]
pub fn click(cx: &mut TestAppContext, window: AnyWindowHandle, node: &Node) {
    assert!(!node.disabled, "{node:?} is disabled");
    cx.simulate_accessibility_action(window, node.id, Action::Click, None);
}

fn node_id(json: &Value) -> NodeId {
    let id = json["accesskit_id"].as_str().expect("a node has an id");
    NodeId(id.parse().expect("an id is a number"))
}

fn node(nodes: &Value, key: &str) -> Node {
    let json = &nodes[key];
    let aria = &json["aria"];
    let text = |name: &str| aria[name].as_str().map(str::to_owned);
    Node {
        id: node_id(json),
        role: text("role").expect("a node has a role"),
        label: text("label"),
        probe: text("id"),
        value: text("value"),
        disabled: aria["disabled"].as_bool().unwrap_or(false),
        aria: aria.clone(),
        children: json["children"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|child| node(nodes, child.as_str().expect("children are keys")))
            .collect(),
    }
}
