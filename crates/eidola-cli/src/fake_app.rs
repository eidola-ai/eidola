//! A stand-in for the Eidola that holds the profile, for tests: connections
//! on the control socket, one at a time, answered from a script, with every
//! request recorded. Written with the protocol's own codec, so what a test
//! proves is the contract and not a spelling.
use std::path::Path;
use std::sync::{Arc, Mutex};

use eidola_app_core::ipc::{
    FrameReader, HelloResult, PROTOCOL_VERSION, Request, Response, decode_request, encode_line,
    path_bytes, socket_path,
};
use tokio::io::AsyncWriteExt;

pub struct FakeApp {
    seen: Arc<Mutex<Vec<Request>>>,
}

/// The greeting of an app serving `dir` as its profile. Every process
/// speaking this protocol states its config root, so an app that is to be
/// adopted states one too.
pub fn greeting(dir: &Path) -> HelloResult {
    HelloResult {
        protocol: PROTOCOL_VERSION,
        app_version: "9.9.9".into(),
        config_dir: Some(path_bytes(dir)),
    }
}

impl FakeApp {
    /// An app serving `dir`: it greets, and answers the rest from `script`.
    pub fn start(
        dir: &Path,
        script: impl Fn(&Request) -> Vec<Response> + Send + 'static,
    ) -> FakeApp {
        let hello = greeting(dir);
        Self::start_ungreeted(dir, move |request| match request.verb.as_str() {
            "hello" => vec![Response::end(request.id, &hello)],
            _ => script(request),
        })
    }

    /// An app that answers everything from `script`, the greeting included.
    /// It serves on a thread and runtime of its own, because a command blocks
    /// the thread it runs on.
    pub fn start_ungreeted(
        dir: &Path,
        script: impl Fn(&Request) -> Vec<Response> + Send + 'static,
    ) -> FakeApp {
        let seen: Arc<Mutex<Vec<Request>>> = Arc::default();
        let recorder = Arc::clone(&seen);
        let listener =
            std::os::unix::net::UnixListener::bind(socket_path(dir)).expect("bind the socket");
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async move {
                listener.set_nonblocking(true).expect("nonblocking");
                let listener = tokio::net::UnixListener::from_std(listener).expect("adopt");
                loop {
                    let (stream, _) = listener.accept().await.expect("accept");
                    let (reader, mut writer) = stream.into_split();
                    let mut frames = FrameReader::new(tokio::io::BufReader::new(reader));
                    while let Ok(Some(line)) = frames.next_line().await {
                        let request = decode_request(line).expect("a frame");
                        recorder.lock().expect("seen").push(request.clone());
                        for answer in script(&request) {
                            if writer.write_all(&encode_line(&answer)).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            });
        });
        FakeApp { seen }
    }

    /// The params `verb` was sent with.
    pub fn params_of(&self, verb: &str) -> serde_json::Value {
        let seen = self.seen.lock().expect("seen");
        let sent = seen.iter().find(|r| r.verb == verb);
        sent.unwrap_or_else(|| panic!("`{verb}` was never sent"))
            .params
            .clone()
    }

    /// The verbs it was sent, in order.
    pub fn verbs(&self) -> Vec<String> {
        let seen = self.seen.lock().expect("seen");
        seen.iter().map(|r| r.verb.clone()).collect()
    }
}
