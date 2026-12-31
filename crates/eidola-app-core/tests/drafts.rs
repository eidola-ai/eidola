//! Unsent drafts: what a save keeps, what a post consumes, and what a draft
//! never does (hold an untouched space back, or come back after its post).

use eidola_app_core::changes::{Change, ChangeEvent};
use eidola_app_core::drafts::{DraftWrite, PostEdit, new_draft_id};
use eidola_app_core::{AppCore, ReferenceSpec};

fn make_core_in(dir: &std::path::Path) -> AppCore {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    AppCore::new(dir.to_path_buf(), dir.join("data")).expect("open core")
}

/// Each case gets its own thread: `AppCore` owns a runtime, which must not be
/// dropped inside another.
fn with_core(f: impl FnOnce(AppCore, &std::path::Path) + Send + 'static) {
    std::thread::spawn(move || {
        let dir = tempfile::tempdir().unwrap();
        f(make_core_in(dir.path()), dir.path());
    })
    .join()
    .unwrap();
}

fn drain(rx: &mut tokio::sync::broadcast::Receiver<ChangeEvent>) -> Vec<Change> {
    std::iter::from_fn(|| rx.try_recv().ok())
        .map(|e| e.change)
        .collect()
}

fn space(core: &AppCore) -> String {
    core.runtime()
        .block_on(core.create_space(None))
        .expect("create space")
        .id
}

fn draft(space: &str, body: &str, revision: u64) -> DraftWrite {
    DraftWrite {
        id: new_draft_id(),
        space_id: space.into(),
        parent_action_id: None,
        body: body.into(),
        references: Vec::new(),
        revision,
        edits: None,
    }
}

fn save(core: &AppCore, draft: &DraftWrite) -> bool {
    core.runtime()
        .block_on(core.save_draft(draft.clone()))
        .expect("save")
}

fn bodies(core: &AppCore, space: &str) -> Vec<String> {
    core.runtime()
        .block_on(core.space_drafts(space.into()))
        .expect("drafts")
        .into_iter()
        .map(|d| d.body)
        .collect()
}

#[test]
fn a_draft_outlives_the_process_that_saved_it() {
    with_core(|core, dir| {
        let space = space(&core);
        let posted = core
            .runtime()
            .block_on(core.post("The tide is the moon's doing.".into(), Some(space.clone())))
            .unwrap();
        let block = core
            .runtime()
            .block_on(core.get_space_tree(space.clone()))
            .unwrap()[0]
            .blocks[0]
            .id
            .clone();
        let spec = ReferenceSpec {
            antecedent_action_id: posted.action_id.clone(),
            content_block_id: Some(block),
            range_start: Some(4),
            range_end: Some(8),
            annotation: None,
        };
        let written = DraftWrite {
            parent_action_id: Some(posted.action_id.clone()),
            references: vec![(3, spec.clone())],
            ..draft(&space, "About that: {{ embed 3 }}", 1)
        };
        let mut rx = core.subscribe_changes();
        assert!(save(&core, &written));
        assert_eq!(
            drain(&mut rx),
            vec![Change::Drafts(space.clone())],
            "a save announces the drafts and nothing the conversation shows"
        );
        drop(core);

        let core = make_core_in(dir);
        let drafts = core
            .runtime()
            .block_on(core.space_drafts(space.clone()))
            .unwrap();
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].id, written.id);
        assert_eq!(drafts[0].body, written.body);
        assert_eq!(drafts[0].parent_action_id, written.parent_action_id);
        let quoted = &drafts[0].references[0];
        assert_eq!((quoted.ordinal, &quoted.spec), (3, &spec));
        assert_eq!(quoted.snippet.as_deref(), Some("tide"));
        assert_eq!(quoted.author_kind, eidola_app_core::ParticipantKind::Human);
    });
}

#[test]
fn a_draft_follows_its_parent_to_a_new_generation() {
    with_core(|core, _| {
        let space = space(&core);
        let first = core
            .runtime()
            .block_on(core.post("first".into(), Some(space.clone())))
            .unwrap();
        save(
            &core,
            &DraftWrite {
                parent_action_id: Some(first.action_id.clone()),
                ..draft(&space, "a reply", 1)
            },
        );
        let edited = core
            .runtime()
            .block_on(core.edit_post(first.action_id, "first, reworded".into()))
            .unwrap();
        let drafts = core.runtime().block_on(core.space_drafts(space)).unwrap();
        assert_eq!(drafts[0].parent_action_id, Some(edited.action_id));
    });
}

#[test]
fn an_older_save_never_replaces_a_newer_one() {
    with_core(|core, _| {
        let space = space(&core);
        let newer = draft(&space, "The tide is the moon's doing.", 2);
        let older = DraftWrite {
            body: "The tide".into(),
            revision: 1,
            ..newer.clone()
        };
        save(&core, &newer);
        save(&core, &older);
        assert_eq!(bodies(&core, &space), vec![newer.body.clone()]);
    });
}

#[test]
fn emptying_a_draft_removes_it() {
    with_core(|core, _| {
        let space = space(&core);
        let written = draft(&space, "never mind", 1);
        save(&core, &written);
        save(
            &core,
            &DraftWrite {
                body: " \n".into(),
                revision: 2,
                ..written.clone()
            },
        );
        assert!(bodies(&core, &space).is_empty());
        // And writing in it again keeps it.
        save(
            &core,
            &DraftWrite {
                body: "on second thought".into(),
                revision: 3,
                ..written
            },
        );
        assert_eq!(bodies(&core, &space), vec!["on second thought"]);
    });
}

#[test]
fn a_post_takes_its_draft_with_it_and_a_late_save_cannot_bring_it_back() {
    with_core(|core, _| {
        let space = space(&core);
        let written = draft(&space, "hello", 1);
        save(&core, &written);
        let other = draft(&space, "another thought", 2);
        save(&core, &other);

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.post_draft(
                written.id.clone(),
                "hello".into(),
                space.clone(),
                None,
                Vec::new(),
            ))
            .unwrap();
        let said = drain(&mut rx);
        assert!(said.contains(&Change::Space(space.clone())), "{said:?}");
        assert!(said.contains(&Change::Drafts(space.clone())), "{said:?}");

        save(
            &core,
            &DraftWrite {
                revision: 9,
                ..written
            },
        );
        assert_eq!(bodies(&core, &space), vec!["another thought"]);
        let tree = core.runtime().block_on(core.get_space_tree(space)).unwrap();
        assert_eq!(tree.len(), 1);
    });
}

#[test]
fn a_refused_post_leaves_its_draft_and_the_draft_goes_on_saving() {
    with_core(|core, _| {
        let space = space(&core);
        let written = draft(&space, "hello", 1);
        save(&core, &written);

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.post_draft(
                written.id.clone(),
                "hello".into(),
                space.clone(),
                Some("no-such-post".into()),
                Vec::new(),
            ))
            .expect_err("a reply to nothing is refused");
        assert!(drain(&mut rx).is_empty(), "a refusal announces nothing");
        assert_eq!(bodies(&core, &space), vec!["hello"]);

        save(
            &core,
            &DraftWrite {
                body: "hello again".into(),
                revision: 2,
                ..written
            },
        );
        assert_eq!(bodies(&core, &space), vec!["hello again"]);
    });
}

#[test]
fn a_space_holding_only_drafts_is_still_discarded_and_takes_them() {
    with_core(|core, _| {
        let space = space(&core);
        let written = draft(&space, "an abandoned thought", 1);
        save(&core, &written);
        assert!(
            core.runtime()
                .block_on(core.discard_if_pristine(space.clone()))
                .unwrap(),
            "a draft is not a use of the space"
        );
        assert!(bodies(&core, &space).is_empty());

        let mut rx = core.subscribe_changes();
        assert!(
            !save(
                &core,
                &DraftWrite {
                    revision: 2,
                    ..written
                }
            ),
            "a save that lands after its space is gone writes nothing"
        );
        assert!(drain(&mut rx).is_empty());
    });
}

/// Words written while their post is on its way to being refused are saved,
/// whichever of the two goes first.
#[test]
fn a_save_that_meets_a_refused_post_is_kept() {
    with_core(|core, _| {
        let space = space(&core);
        for round in 0..20 {
            let written = draft(&space, "hello", 1);
            let later = DraftWrite {
                body: format!("hello {round}"),
                revision: 2,
                ..written.clone()
            };
            save(&core, &written);
            core.runtime().block_on(async {
                let post = core.post_draft(
                    written.id.clone(),
                    "hello".into(),
                    space.clone(),
                    Some("no-such-post".into()),
                    Vec::new(),
                );
                let (posted, saved) = tokio::join!(post, core.save_draft(later));
                assert!(posted.is_err());
                assert!(saved.unwrap());
            });
            assert!(bodies(&core, &space).contains(&format!("hello {round}")));
        }
    });
}

/// An unsaved edit of a post is kept the same way, emptied or not, with the
/// quotes it takes off. Saving the post ends it, in the same transaction, and
/// nothing sent late brings it back.
#[test]
fn an_unsaved_edit_outlives_the_process_and_ends_with_the_next_generation() {
    with_core(|core, dir| {
        let space = space(&core);
        let post = core
            .runtime()
            .block_on(core.post("The tide is late.".into(), Some(space.clone())))
            .unwrap();
        let edit = DraftWrite {
            edits: Some(PostEdit {
                action_id: post.action_id.clone(),
                removed_references: vec![2, 5],
            }),
            ..draft(&space, "", 1)
        };
        save(&core, &edit);
        drop(core);

        let core = make_core_in(dir);
        let stored = core
            .runtime()
            .block_on(core.space_drafts(space.clone()))
            .unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].edits, edit.edits);
        assert_eq!(stored[0].parent_action_id, None);

        let mut rx = core.subscribe_changes();
        core.runtime()
            .block_on(core.edit_post(post.action_id.clone(), "The tide was late.".into()))
            .unwrap();
        assert!(drain(&mut rx).contains(&Change::Drafts(space.clone())));
        assert!(bodies(&core, &space).is_empty());
        let late = DraftWrite {
            body: "Late".into(),
            revision: 9,
            ..edit
        };
        assert!(save(&core, &late));
        assert!(bodies(&core, &space).is_empty());
    });
}
