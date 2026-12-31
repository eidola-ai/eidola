//! The fixed sets of words the local database stores as text, as types.
//!
//! Each is parsed where its column is read. A word outside the set is an
//! error, never a guess: the schema's `CHECK` admits only these, and a
//! database a newer build has migrated is refused before any row is read, so
//! the only file that can hold another word is a damaged one.

use crate::AppError;

/// Declares a set of stored words: the enum, its text, and its parser. The
/// serde name of each variant is the stored word.
macro_rules! stored_words {
    (
        $(#[$meta:meta])*
        $name:ident ($column:literal) {
            $($(#[$vmeta:meta])* $variant:ident = $word:literal,)+
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
        pub enum $name {
            $($(#[$vmeta])* #[serde(rename = $word)] $variant,)+
        }

        impl $name {
            /// Every word in the set.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// The word as it is stored.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $word,)+
                }
            }

            /// The value a stored word names.
            pub(crate) fn parse(word: &str) -> Result<Self, AppError> {
                match word {
                    $($word => Ok(Self::$variant),)+
                    _ => Err(AppError::Database {
                        message: format!(concat!("unknown ", $column, " `{}`"), word),
                    }),
                }
            }

            /// The value in column `index` of `row`.
            #[allow(dead_code)]
            pub(crate) fn column(row: &turso::Row, index: usize) -> Result<Self, AppError> {
                Self::parse(&row.get::<String>(index).map_err(AppError::db)?)
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

stored_words! {
    /// What an action is (`action.action_type`).
    ActionType ("action_type") {
        UserInput = "user_input",
        Inference = "inference",
        /// A post an agent wrote directly rather than by inferring it: the
        /// one that opens an agent-spawned sub-space.
        Brief = "brief",
        ToolCall = "tool_call",
        ToolResult = "tool_result",
        Retrieval = "retrieval",
        Request = "request",
        Checkpoint = "checkpoint",
        Decision = "decision",
        /// One generation of an agent's memory block.
        Memory = "memory",
        Publish = "publish",
        System = "system",
        Error = "error",
    }
}

impl ActionType {
    /// Whether it renders as a post in the threaded view, and so may be
    /// replied to, notified about and quoted. Everything else is a trace.
    pub const fn is_post(self) -> bool {
        matches!(self, Self::UserInput | Self::Inference | Self::Brief)
    }

    /// Whether it is a post an **agent** authored. What a model is sent splits
    /// roles by participant instead (only the responder's own posts are
    /// `assistant`); a view with no responder to ask reads this.
    pub const fn is_agent_post(self) -> bool {
        matches!(self, Self::Inference | Self::Brief)
    }
}

/// The kinds [`ActionType::is_post`] accepts, as a SQL `IN` list.
pub(crate) const POST_TYPES_SQL: &str = "'user_input', 'inference', 'brief'";

stored_words! {
    /// Where an action's own lifecycle stands (`action.status`).
    ActionStatus ("action status") {
        Draft = "draft",
        Streaming = "streaming",
        Complete = "complete",
        /// Nothing writes this today. Readers count it as finished.
        Cancelled = "cancelled",
        Error = "error",
    }
}

/// The statuses of an action that finished and may be shown, as a SQL `IN`
/// list.
pub(crate) const FINISHED_STATUSES_SQL: &str = "'complete', 'cancelled'";

stored_words! {
    /// What a participant is (`participant.kind`).
    ParticipantKind ("participant kind") {
        Human = "human",
        Agent = "agent",
        Tool = "tool",
        System = "system",
    }
}

stored_words! {
    /// How a participant belongs to a space or template: by a row the space
    /// owns, or by a membership that names a shared one.
    ParticipantSource ("participant source") {
        Owned = "owned",
        Referenced = "referenced",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words a `CHECK (<column> IN (…))` of `table` admits, from the
    /// schema a new database starts with.
    fn checked_words(table: &str, column: &str) -> Vec<String> {
        let schema: String = include_str!("../schema/schema.sql")
            .lines()
            .map(|line| line.split("--").next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n");
        let start = schema
            .find(&format!("CREATE TABLE {table} ("))
            .expect("the table");
        let body = &schema[start..];
        let body = &body[..body.find("\n);").expect("the table's end")];
        let check = format!("CHECK ({column} IN (");
        let list = &body[body.find(&check).expect("the column's check") + check.len()..];
        quoted(&list[..list.find(')').expect("the list's end")])
    }

    fn quoted(list: &str) -> Vec<String> {
        let mut words: Vec<String> = list
            .split(',')
            .map(|w| w.trim().trim_matches('\'').to_string())
            .collect();
        words.sort();
        words
    }

    fn words<T: Copy>(all: &[T], as_str: impl Fn(T) -> &'static str) -> Vec<String> {
        let mut words: Vec<String> = all.iter().map(|v| as_str(*v).to_string()).collect();
        words.sort();
        words
    }

    #[test]
    fn the_types_hold_exactly_the_words_the_schema_admits() {
        assert_eq!(
            words(ActionType::ALL, ActionType::as_str),
            checked_words("action", "action_type")
        );
        assert_eq!(
            words(ActionStatus::ALL, ActionStatus::as_str),
            checked_words("action", "status")
        );
        assert_eq!(
            words(ParticipantKind::ALL, ParticipantKind::as_str),
            checked_words("participant", "kind")
        );
    }

    #[test]
    fn the_sql_list_of_posts_is_the_kinds_that_are_posts() {
        let posts: Vec<ActionType> = ActionType::ALL
            .iter()
            .copied()
            .filter(|k| k.is_post())
            .collect();
        assert_eq!(words(&posts, ActionType::as_str), quoted(POST_TYPES_SQL));
    }

    #[test]
    fn a_word_outside_the_set_is_an_error() {
        for kind in ActionType::ALL {
            assert_eq!(ActionType::parse(kind.as_str()).unwrap(), *kind);
        }
        assert!(ActionType::parse("Inference").is_err());
        assert!(ActionType::parse("").is_err());
    }
}
