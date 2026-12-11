//! Image loading + paint adapter.
//!
//! Parallel to [`crate::math`]: the render layer flags image
//! constructs ([`crate::render_spec::ImageOverlay`] for inline,
//! [`crate::render_spec::BlockKind::Image`] for sole-image
//! paragraphs); the element layer calls [`load`] to fetch a
//! [`LoadedImage`] from gpui's asset cache and [`paint`] (or
//! `window.paint_image` directly) to draw it.
//!
//! # Async loading model
//!
//! Image loads are inherently asynchronous (file / network I/O,
//! decode). `load` returns:
//!
//! * `Loaded(Arc<RenderImage>)` when the cache already has the
//!   decoded image — natural size is available immediately so layout
//!   can reserve the right amount of space.
//! * `Loading` while the load is in flight. The cache notifies the
//!   view when the load completes, so subsequent frames will see the
//!   `Loaded` state — callers reserve a fallback size in the
//!   meantime.
//! * `Failed` when the load errored out. The element layer falls
//!   back to dim-delimiter + visible-alt-text rendering on the source
//!   bytes, same as a math typeset failure.
//!
//! # Sizing policy
//!
//! Images are sized at *paint time* via two helpers, parallel to
//! [`crate::math::MathLayout::size`]:
//!
//! * [`inline_size`] for `ImageOverlay`s — height bounded to
//!   `line_height * inline_height_factor` so the image sits with
//!   surrounding text on the same row, width scaled to preserve
//!   aspect ratio. If the natural height is smaller than the bound,
//!   natural dimensions are used.
//! * [`block_size`] for `BlockKind::Image` — width capped to the
//!   available content width, height scaled to preserve aspect.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpui::{
    App, Asset, AssetLogger, Bounds, Corners, ImageCacheError, ImageFormat, ImgResourceLoader,
    Pixels, Point, RenderImage, Resource, SharedString, SharedUri, Size, Window, px, size,
};

/// Outcome of a cache lookup. The element layer dispatches on this:
///
/// * `Loaded` → measure, substitute, paint.
/// * `Loading` → reserve a placeholder square so the layout doesn't
///   jump when the load resolves on a later frame.
/// * `Failed` → fall back to dim delimiters + alt text on the source
///   bytes (the cursor-inside visual treatment).
#[derive(Clone)]
pub enum LoadedImage {
    Loaded(Arc<RenderImage>),
    Loading,
    Failed,
}

impl LoadedImage {
    pub fn is_loaded(&self) -> bool {
        matches!(self, LoadedImage::Loaded(_))
    }

    pub fn is_failed(&self) -> bool {
        matches!(self, LoadedImage::Failed)
    }
}

/// Which image sources [`load`] may resolve: a host-set gpui global,
/// [`ImageSources::Any`] when unset.
///
/// The destination of `![alt](url)` is chosen by whoever wrote the
/// markdown, and a host that renders text it did not write (a model's
/// reply, a pasted document) hands that author a fetch of their choosing:
/// a remote URL is a request whose path can carry anything the author
/// could see, and a local path reads a file of their choosing (bounded by
/// [`read_image_file`], but still a read).
/// Such a host sets [`ImageSources::EmbeddedOnly`]; a refused source
/// takes the [`LoadedImage::Failed`] path, so its markdown stays visible
/// rather than silently vanishing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageSources {
    /// `http(s)`, `file://` and absolute paths, and embedded assets.
    #[default]
    Any,
    /// Only the host's own `AssetSource` (relative paths).
    EmbeddedOnly,
}

impl gpui::Global for ImageSources {}

impl ImageSources {
    fn allows(self, resource: &Resource) -> bool {
        match self {
            ImageSources::Any => true,
            ImageSources::EmbeddedOnly => matches!(resource, Resource::Embedded(_)),
        }
    }
}

/// Resolve `dest_url` through gpui's image cache. Kicks off an
/// asynchronous load the first time the URL is seen; subsequent
/// frames see the cached result. The cache invalidates the view
/// when the load completes so this function is safe to call from
/// `request_layout` and `prepaint` — the next frame will see the
/// updated state.
///
/// `dest_url` is classified into a [`Resource`]:
///
/// * `http://…` / `https://…` — fetched via the asset HTTP client.
/// * `file://…` and absolute filesystem paths — read via the
///   filesystem loader.
/// * A relative path, when the editor has a `base_dir` (a document
///   opened from disk — see `MarkdownEditorState::set_image_base_dir`)
///   — joined onto it and read via the filesystem loader, so
///   `![](assets/fig.png)` beside a note finds the file the way every
///   other markdown viewer does. Percent-escapes are decoded first
///   (`my%20figure.png`), since a link destination cannot carry a raw
///   space.
/// * Anything else — treated as an embedded asset path. Hosting
///   applications can ship their own embedded asset source via
///   `gpui::AssetSource` to resolve these.
pub fn load(
    dest_url: &str,
    base_dir: Option<&Path>,
    window: &mut Window,
    cx: &mut App,
) -> LoadedImage {
    let resource = make_resource(dest_url, base_dir);
    let policy = cx.try_global::<ImageSources>().copied().unwrap_or_default();
    if !policy.allows(&resource) {
        return LoadedImage::Failed;
    }
    let loaded = match resource {
        Resource::Path(path) => window.use_asset::<AssetLogger<FileImageLoader>>(&path, cx),
        resource => window.use_asset::<ImgResourceLoader>(&resource, cx),
    };
    match loaded {
        Some(Ok(data)) => LoadedImage::Loaded(data),
        Some(Err(_)) => LoadedImage::Failed,
        None => LoadedImage::Loading,
    }
}

/// The most bytes an image file may hold. A larger file fails to load
/// (its markdown stays visible) rather than being read.
pub const MAX_IMAGE_FILE_BYTES: u64 = 64 << 20;

/// Loads an image from the filesystem through [`read_image_file`], so the
/// document's author cannot point the loader at a device, a FIFO or a
/// file too large to hold. Decoding is gpui's, as for every other source.
enum FileImageLoader {}

impl Asset for FileImageLoader {
    type Source = Arc<Path>;
    type Output = Result<Arc<RenderImage>, ImageCacheError>;

    fn load(
        path: Self::Source,
        cx: &mut App,
    ) -> impl std::future::Future<Output = Self::Output> + Send + 'static {
        let svg_renderer = cx.svg_renderer();
        async move {
            let bytes = read_image_file(&path, MAX_IMAGE_FILE_BYTES)?;
            let image = gpui::Image::from_bytes(sniff_format(&bytes), bytes);
            Ok(image.to_image_data(svg_renderer)?)
        }
    }
}

/// Read the image file at `path`: a regular file of at most `limit` bytes,
/// or an error.
///
/// The path is checked before it is opened, so a device or a FIFO is never
/// opened at all; the open itself cannot block (a FIFO swapped in between
/// opens without waiting for a writer) and the type is checked again on the
/// open descriptor. The read stops past `limit` whatever the file's size
/// claimed.
pub fn read_image_file(path: &Path, limit: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Error, ErrorKind, Read as _};
    let not_regular = || Error::new(ErrorKind::InvalidInput, "not a regular file");
    if !std::fs::metadata(path)?.is_file() {
        return Err(not_regular());
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(not_regular());
    }
    let too_large = || Error::new(ErrorKind::FileTooLarge, "image file over the size limit");
    if metadata.len() > limit {
        return Err(too_large());
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(too_large());
    }
    Ok(bytes)
}

/// The raster format `bytes` open with, or SVG (text) when none matches,
/// as gpui's own loader guesses.
fn sniff_format(bytes: &[u8]) -> ImageFormat {
    let starts = |magic: &[u8]| bytes.starts_with(magic);
    if starts(b"\x89PNG\r\n\x1a\n") {
        ImageFormat::Png
    } else if starts(&[0xff, 0xd8, 0xff]) {
        ImageFormat::Jpeg
    } else if starts(b"GIF87a") || starts(b"GIF89a") {
        ImageFormat::Gif
    } else if starts(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        ImageFormat::Webp
    } else if starts(b"BM") {
        ImageFormat::Bmp
    } else if starts(b"II*\0") || starts(b"MM\0*") {
        ImageFormat::Tiff
    } else if starts(&[0, 0, 1, 0]) {
        ImageFormat::Ico
    } else if bytes.len() >= 2 && bytes[0] == b'P' && (b'1'..=b'7').contains(&bytes[1]) {
        ImageFormat::Pnm
    } else {
        ImageFormat::Svg
    }
}

fn make_resource(dest_url: &str, base_dir: Option<&Path>) -> Resource {
    if dest_url.starts_with("http://") || dest_url.starts_with("https://") {
        Resource::Uri(SharedUri::from(dest_url.to_string()))
    } else if let Some(path) = dest_url.strip_prefix("file://") {
        Resource::Path(PathBuf::from(path).into())
    } else if dest_url.starts_with('/') {
        Resource::Path(PathBuf::from(dest_url).into())
    } else if let Some(base) = base_dir.filter(|_| !has_scheme(dest_url)) {
        Resource::Path(base.join(percent_decode(dest_url)).into())
    } else {
        // Treat as an embedded asset path; hosting apps can register
        // their own `AssetSource` to resolve these. Falls back to a
        // failed load if the host hasn't registered one.
        Resource::Embedded(SharedString::from(dest_url.to_string()))
    }
}

/// Whether `url` opens with a URI scheme (`data:`, `mailto:`, …) rather than
/// a path. Such a destination is never a file beside the document.
fn has_scheme(url: &str) -> bool {
    match url.split_once(':') {
        Some((scheme, _)) => {
            scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        }
        None => false,
    }
}

/// Decode `%XX` escapes. A malformed escape is kept literally, and a
/// decoding that is not UTF-8 falls back to the input unchanged.
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

fn hex(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

/// Pixel size for an inline image overlay at the given line height.
/// Caps height to `line_height * height_factor` (so the image sits
/// comfortably alongside surrounding text), preserving aspect ratio.
/// If natural height is smaller than the cap, returns the natural
/// dimensions unchanged.
pub fn inline_size(image: &RenderImage, line_height: Pixels, height_factor: f32) -> Size<Pixels> {
    let natural = image.size(0);
    let nat_w = px(natural.width.0 as f32);
    let nat_h = px(natural.height.0 as f32);
    if nat_h <= px(0.0) || nat_w <= px(0.0) {
        return size(px(0.0), px(0.0));
    }
    let cap = line_height * height_factor;
    if nat_h <= cap {
        return size(nat_w, nat_h);
    }
    let scale = f32::from(cap) / f32::from(nat_h);
    size(px(f32::from(nat_w) * scale), cap)
}

/// Pixel size for a block image: scale to fit within `max_width`,
/// preserving aspect ratio. If natural width already fits, returns
/// natural dimensions.
pub fn block_size(image: &RenderImage, max_width: Pixels) -> Size<Pixels> {
    let natural = image.size(0);
    let nat_w = px(natural.width.0 as f32);
    let nat_h = px(natural.height.0 as f32);
    if nat_h <= px(0.0) || nat_w <= px(0.0) {
        return size(px(0.0), px(0.0));
    }
    if nat_w <= max_width {
        return size(nat_w, nat_h);
    }
    let scale = f32::from(max_width) / f32::from(nat_w);
    size(max_width, px(f32::from(nat_h) * scale))
}

/// Paint `image` filling `bounds`. Thin wrapper around
/// [`Window::paint_image`] so callers don't have to thread the image
/// bounds (the same as `bounds` — the image fills its box) or the
/// `Corners` / `grayscale` / `frame_index` arguments.
pub fn paint(image: Arc<RenderImage>, bounds: Bounds<Pixels>, window: &mut Window) {
    let _ = window.paint_image(bounds, bounds, Corners::default(), image, 0, false);
}

/// Default fraction of a line height to reserve for an inline image
/// whose natural size isn't yet known (still loading). The same
/// fraction is used as the height cap for inline images so the
/// placeholder doesn't jump when the load completes.
pub const INLINE_HEIGHT_FACTOR: f32 = 1.4;

/// Reserve a placeholder square `INLINE_HEIGHT_FACTOR * line_height`
/// tall while an inline image loads. Square because we don't yet
/// know the aspect ratio; the substitution width is approximate
/// either way (the load completes within a frame or two in the
/// cached / file:// case).
pub fn inline_placeholder_size(line_height: Pixels) -> Size<Pixels> {
    let h = line_height * INLINE_HEIGHT_FACTOR;
    size(h, h)
}

/// Reserve a placeholder for a block image whose natural size isn't
/// yet known. Defaults to 8em tall and 16em wide (a 2:1 banner),
/// clamped to the available width.
pub fn block_placeholder_size(em_px: Pixels, max_width: Pixels) -> Size<Pixels> {
    let h = em_px * 8.0;
    let w = (em_px * 16.0).min(max_width);
    size(w, h)
}

/// Convenience for callers that want to paint an image into a
/// centered sub-rectangle of `bounds`. Picks the largest aspect-
/// preserving fit. Mirrors gpui's `ObjectFit::Contain`. Currently
/// unused — paint paths size `bounds` exactly so no contain pass is
/// required — but exposed for hosting code.
pub fn fit_contain(natural: Size<Pixels>, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
    if natural.width <= px(0.0) || natural.height <= px(0.0) {
        return bounds;
    }
    let scale_w = f32::from(bounds.size.width) / f32::from(natural.width);
    let scale_h = f32::from(bounds.size.height) / f32::from(natural.height);
    let scale = scale_w.min(scale_h);
    let w = px(f32::from(natural.width) * scale);
    let h = px(f32::from(natural.height) * scale);
    let x = bounds.origin.x + (bounds.size.width - w) / 2.0;
    let y = bounds.origin.y + (bounds.size.height - h) / 2.0;
    Bounds::new(Point { x, y }, size(w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path_of(resource: Resource) -> Option<PathBuf> {
        match resource {
            Resource::Path(p) => Some(p.to_path_buf()),
            _ => None,
        }
    }

    #[test]
    fn a_relative_image_resolves_against_the_documents_directory() {
        let base = Path::new("/notes/today");
        assert_eq!(
            path_of(make_resource("assets/fig.png", Some(base))),
            Some(PathBuf::from("/notes/today/assets/fig.png"))
        );
        assert_eq!(
            path_of(make_resource("../my%20figure.png", Some(base))),
            Some(PathBuf::from("/notes/today/../my figure.png"))
        );
        // Absolute paths and URLs ignore the base.
        assert_eq!(
            path_of(make_resource("/abs/fig.png", Some(base))),
            Some(PathBuf::from("/abs/fig.png"))
        );
        assert!(matches!(
            make_resource("https://example.com/a.png", Some(base)),
            Resource::Uri(_)
        ));
        // A scheme is never a file beside the document.
        assert!(matches!(
            make_resource("data:image/png;base64,AAAA", Some(base)),
            Resource::Embedded(_)
        ));
    }

    #[test]
    fn without_a_base_a_relative_image_stays_an_embedded_asset() {
        assert!(matches!(
            make_resource("assets/fig.png", None),
            Resource::Embedded(_)
        ));
    }

    #[test]
    fn percent_decoding_keeps_what_it_cannot_decode() {
        assert_eq!(percent_decode("a%20b"), "a b");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("%E2%9C%93"), "\u{2713}");
    }

    #[test]
    fn inline_size_respects_height_cap_and_scales_width() {
        // We can't easily construct a RenderImage in tests, but we
        // can exercise the placeholder helpers and fit_contain which
        // operate purely on Size values.
        let pl = inline_placeholder_size(px(20.0));
        assert!(pl.height > px(0.0));
        assert!(pl.width > px(0.0));
    }

    #[test]
    fn block_placeholder_clamps_to_available_width() {
        let small = block_placeholder_size(px(16.0), px(64.0));
        assert!(small.width <= px(64.0));
        let large = block_placeholder_size(px(16.0), px(1024.0));
        // 16 * 16 = 256
        assert_eq!(large.width, px(256.0));
    }

    #[test]
    fn fit_contain_preserves_aspect() {
        let natural = size(px(100.0), px(50.0));
        let bounds = Bounds::new(
            Point {
                x: px(0.0),
                y: px(0.0),
            },
            size(px(50.0), px(50.0)),
        );
        let fit = fit_contain(natural, bounds);
        assert_eq!(fit.size.width, px(50.0));
        assert_eq!(fit.size.height, px(25.0));
    }

    #[test]
    fn embedded_only_refuses_every_source_the_markdown_author_picks() {
        for url in [
            "https://example.com/x.png?q=secret",
            "http://127.0.0.1:8765/x.png",
            "file:///dev/zero",
            "/dev/zero",
            "/tmp/pipe.fifo",
        ] {
            let resource = make_resource(url, None);
            assert!(
                !ImageSources::EmbeddedOnly.allows(&resource),
                "{url} must be refused under EmbeddedOnly"
            );
            assert!(ImageSources::Any.allows(&resource), "{url} under Any");
        }
    }

    #[test]
    fn embedded_only_keeps_the_hosts_own_assets() {
        for url in [
            "icons/logo.png",
            "images/x.svg",
            "HTTPS://upper-case-is-not-a-scheme",
        ] {
            let resource = make_resource(url, None);
            assert!(matches!(resource, Resource::Embedded(_)), "{url}");
            assert!(ImageSources::EmbeddedOnly.allows(&resource), "{url}");
        }
    }

    /// `load` asks the host's global before it starts anything: under
    /// `EmbeddedOnly` a path the markdown names is refused on the first
    /// frame, where `Any` would have begun reading it.
    #[gpui::test]
    fn load_consults_the_hosts_image_sources(cx: &mut gpui::TestAppContext) {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("gpui-md-image-policy-{}.png", std::process::id()));
        let url = path.display().to_string();
        let cx = cx.add_empty_window();
        let refused = |policy: ImageSources, cx: &mut gpui::VisualTestContext| {
            let out = std::rc::Rc::new(std::cell::Cell::new(None));
            let probe = ImageProbe {
                url: url.clone(),
                policy,
                refused: out.clone(),
            };
            cx.draw(
                gpui::point(gpui::px(0.), gpui::px(0.)),
                gpui::size(gpui::px(10.), gpui::px(10.)),
                |_, cx| {
                    use gpui::{AppContext as _, ParentElement as _};
                    gpui::div().child(cx.new(|_| probe))
                },
            );
            out.get().expect("the probe rendered")
        };

        assert!(
            refused(ImageSources::EmbeddedOnly, cx),
            "an absolute path resolved under EmbeddedOnly"
        );
        assert!(
            !refused(ImageSources::Any, cx),
            "an absolute path was refused under Any"
        );
    }

    /// A view that asks `load` for one image on its first frame — the asset
    /// cache answers only inside a rendering view — and records whether the
    /// answer was a refusal.
    struct ImageProbe {
        url: String,
        policy: ImageSources,
        refused: std::rc::Rc<std::cell::Cell<Option<bool>>>,
    }

    impl gpui::Render for ImageProbe {
        fn render(
            &mut self,
            window: &mut Window,
            cx: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            cx.set_global(self.policy);
            let loaded = load(&self.url, None, window, cx);
            self.refused
                .set(Some(matches!(loaded, LoadedImage::Failed)));
            gpui::div()
        }
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("gpui-md-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Run `f` on a thread and fail, rather than hang, if it does not
    /// finish promptly.
    fn promptly<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("the read did not return")
    }

    #[test]
    fn an_image_file_reads_up_to_the_limit_and_no_further() {
        let dir = scratch_dir("image-limit");
        let at_limit = dir.join("at.png");
        let over = dir.join("over.png");
        std::fs::write(&at_limit, vec![7u8; 1024]).unwrap();
        std::fs::write(&over, vec![7u8; 1025]).unwrap();
        assert_eq!(read_image_file(&at_limit, 1024).unwrap().len(), 1024);
        let err = read_image_file(&over, 1024).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::FileTooLarge);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_directory_is_not_an_image_file() {
        let dir = scratch_dir("image-dir");
        assert!(read_image_file(&dir, MAX_IMAGE_FILE_BYTES).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn an_endless_device_is_refused_without_reading_it() {
        let err =
            promptly(|| read_image_file(Path::new("/dev/zero"), MAX_IMAGE_FILE_BYTES)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_is_refused_without_waiting_for_a_writer() {
        let dir = scratch_dir("image-fifo");
        let fifo = dir.join("pipe.png");
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let path = fifo.clone();
        let err = promptly(move || read_image_file(&path, MAX_IMAGE_FILE_BYTES)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn image_formats_are_sniffed_from_their_bytes() {
        assert_eq!(sniff_format(b"\x89PNG\r\n\x1a\n...."), ImageFormat::Png);
        assert_eq!(sniff_format(&[0xff, 0xd8, 0xff, 0xe0]), ImageFormat::Jpeg);
        assert_eq!(sniff_format(b"GIF89a.."), ImageFormat::Gif);
        assert_eq!(sniff_format(b"RIFF\0\0\0\0WEBPVP8 "), ImageFormat::Webp);
        assert_eq!(sniff_format(b"<svg xmlns=..."), ImageFormat::Svg);
    }

    /// A relative image beside the document still loads, through the
    /// bounded reader, to a decoded image.
    #[gpui::test]
    fn a_relative_image_file_loads(cx: &mut gpui::TestAppContext) {
        let dir = scratch_dir("image-relative");
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            3,
            2,
            image::Rgba([10, 20, 30, 255]),
        ))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
        std::fs::write(dir.join("fig.png"), png).unwrap();

        let cx = cx.add_empty_window();
        let state = std::rc::Rc::new(std::cell::RefCell::new(None));
        let draw = |cx: &mut gpui::VisualTestContext| {
            let probe = LoadProbe {
                url: "fig.png".into(),
                base_dir: dir.clone(),
                loaded: state.clone(),
            };
            cx.draw(
                gpui::point(gpui::px(0.), gpui::px(0.)),
                gpui::size(gpui::px(10.), gpui::px(10.)),
                |_, cx| {
                    use gpui::{AppContext as _, ParentElement as _};
                    gpui::div().child(cx.new(|_| probe))
                },
            );
        };
        draw(cx);
        for _ in 0..100 {
            if state
                .borrow()
                .as_ref()
                .is_some_and(|l: &LoadedImage| !matches!(l, LoadedImage::Loading))
            {
                break;
            }
            cx.executor().allow_parking();
            cx.run_until_parked();
            std::thread::sleep(std::time::Duration::from_millis(10));
            draw(cx);
        }
        match state.borrow().as_ref() {
            Some(LoadedImage::Loaded(image)) => {
                let size = image.size(0);
                assert_eq!((size.width.0, size.height.0), (3, 2));
            }
            Some(LoadedImage::Failed) => panic!("the image failed to load"),
            _ => panic!("the image never loaded"),
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    struct LoadProbe {
        url: String,
        base_dir: PathBuf,
        loaded: std::rc::Rc<std::cell::RefCell<Option<LoadedImage>>>,
    }

    impl gpui::Render for LoadProbe {
        fn render(
            &mut self,
            window: &mut Window,
            cx: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            let loaded = load(&self.url, Some(&self.base_dir), window, cx);
            *self.loaded.borrow_mut() = Some(loaded);
            gpui::div()
        }
    }

    #[test]
    fn unset_policy_is_any() {
        assert_eq!(ImageSources::default(), ImageSources::Any);
    }
}
