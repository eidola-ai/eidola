//! Request bodies held in one buffer as they arrive.
//!
//! A frame hyper hands over is a slice of the read buffer it was read into,
//! at least 8 KiB, and keeps all of that buffer alive while it is held. The
//! extractors collect a body as its frames, so a body sent a few bytes per
//! TCP segment would hold a buffer per segment until it ends: hundreds of
//! times its length, from one slow connection. [`one_buffer`] copies each
//! frame into one buffer and drops it at once, which hands its read buffer
//! back to the connection, so a body takes about its own length however it
//! arrives.

use std::pin::Pin;
use std::task::{Context, Poll, ready};

use axum::body::{Body, Bytes, HttpBody};
use axum::extract::Request;
use http_body::Frame;
use http_body_util::Limited;

/// The largest request body any route reads (the router's
/// `DefaultBodyLimit`).
pub(crate) const MAX_BODY_BYTES: usize = crate::webhooks::MAX_WEBHOOK_BYTES;

/// `request`, its body read into one buffer as it arrives ([`OneBuffer`]),
/// once a handler reads it.
pub(crate) async fn one_buffer(request: Request) -> Request {
    if request.body().is_end_stream() {
        return request;
    }
    request.map(|body| Body::new(OneBuffer::new(body, MAX_BODY_BYTES)))
}

/// A body that copies each frame of `inner` into one buffer and yields it
/// whole as one frame at its end. Past its limit it fails as
/// [`http_body_util::Limited`] does, which the extractors refuse with 413.
struct OneBuffer {
    inner: Limited<Body>,
    buf: Vec<u8>,
    /// The most `buf` grows to before more arrives: what the body declares,
    /// within the limit.
    bound: usize,
    done: bool,
}

impl OneBuffer {
    fn new(inner: Body, limit: usize) -> Self {
        let declared = inner.size_hint().exact().map_or(limit, |len| len as usize);
        Self {
            inner: Limited::new(inner, limit),
            buf: Vec::new(),
            bound: declared.min(limit),
            done: false,
        }
    }
}

impl HttpBody for OneBuffer {
    type Data = Bytes;
    type Error = axum::BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        loop {
            match ready!(Pin::new(&mut this.inner).poll_frame(cx)) {
                Some(Ok(frame)) => {
                    // Trailers are dropped: no route reads them.
                    if let Ok(data) = frame.into_data() {
                        let len = this.buf.len() + data.len();
                        if len > this.buf.capacity() {
                            let grown = len.max((this.buf.capacity() * 2).min(this.bound));
                            this.buf.reserve_exact(grown - this.buf.len());
                        }
                        this.buf.extend_from_slice(&data);
                    }
                }
                Some(Err(error)) => return Poll::Ready(Some(Err(error))),
                None => {
                    this.done = true;
                    let whole = Bytes::from(std::mem::take(&mut this.buf));
                    return Poll::Ready(Some(Ok(Frame::data(whole))));
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use tower::ServiceExt;

    /// A body of `frames`, each `each` bytes sliced from one shared buffer,
    /// then `then`.
    fn sliced(
        shared: &Bytes,
        each: usize,
        then: impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
    ) -> Body {
        use futures_util::StreamExt;
        let frames: Vec<_> = (0..shared.len() / each)
            .map(|i| Ok(shared.slice(i * each..(i + 1) * each)))
            .collect();
        Body::from_stream(futures_util::stream::iter(frames).chain(then))
    }

    /// **A frame is released as soon as it arrives.** Frames sliced from
    /// one buffer, as hyper slices its reads, leave that buffer unshared once
    /// they are read, while the body is still unfinished; the body is then
    /// read whole.
    #[tokio::test]
    async fn frames_are_released_as_they_arrive() {
        use futures_util::StreamExt;
        let shared = Bytes::from(vec![b'x'; 8192]);
        let (more, rest) = tokio::sync::mpsc::unbounded_channel::<Bytes>();
        let rest = futures_util::stream::unfold(rest, |mut rest| async move {
            rest.recv().await.map(|b| (Ok(b), rest))
        });
        let request = Request::new(sliced(&shared, 8, rest));
        let mut body = one_buffer(request).await.into_body().into_data_stream();
        let reading = tokio::spawn(async move { body.next().await.unwrap().unwrap() });
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !shared.is_unique() {
            assert!(
                std::time::Instant::now() < until,
                "the frames read are still held"
            );
            tokio::task::yield_now().await;
        }
        more.send(Bytes::from_static(b"end")).unwrap();
        drop(more);
        let whole = reading.await.unwrap();
        assert_eq!(whole.len(), 8192 + 3);
        assert!(whole.ends_with(b"xend"));
    }

    /// The limits and refusals are the extractors' own: a body within the
    /// limit is read, and one past it is refused 413 as soon as it passes
    /// the limit, not held until it ends.
    #[tokio::test]
    async fn a_body_past_the_limit_is_refused() {
        async fn read(body: Bytes) -> String {
            body.len().to_string()
        }
        let app = axum::Router::new()
            .route("/", axum::routing::post(read))
            .layer(axum::middleware::map_request(one_buffer))
            .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES));
        let post = async |body: Body| {
            let answer = app.clone().oneshot(Request::post("/").body(body).unwrap());
            tokio::time::timeout(std::time::Duration::from_secs(10), answer)
                .await
                .expect("the body is answered without waiting for its end")
                .unwrap()
                .status()
        };
        let within = Bytes::from(vec![b' '; MAX_BODY_BYTES]);
        let within = sliced(&within, 1024, futures_util::stream::empty());
        assert_eq!(post(within).await, StatusCode::OK);
        let past = Bytes::from(vec![b' '; MAX_BODY_BYTES + 1024]);
        let past = sliced(&past, 1024, futures_util::stream::pending());
        assert_eq!(post(past).await, StatusCode::PAYLOAD_TOO_LARGE);
    }
}
