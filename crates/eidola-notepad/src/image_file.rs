//! Which images a note may load, and the reading of the files it names.
//!
//! An image destination is chosen by whoever wrote the note, and a note can
//! come from anyone. The editor resolves a path and hands it here; this
//! reads it only if it is a regular file of bounded size, without blocking,
//! so `![](/dev/zero)` or a FIFO fails to load (its markdown stays visible)
//! instead of exhausting memory or hanging the loader.

use std::path::Path;
use std::sync::Arc;

use gpui::{App, Asset, AssetLogger, ImageCacheError, ImageFormat, RenderImage, Window};
use gpui_markdown_editor::image::{ImagePolicy, LoadedImage};

/// The policy for the note at `path` (`None` before its first save). A note
/// is a file the reader chose to open, so its images load wherever they are,
/// relative ones from beside it.
pub fn policy(path: Option<&Path>) -> ImagePolicy {
    ImagePolicy::Open {
        base_dir: path.and_then(crate::document::parent_dir),
        read_file: load,
    }
}

/// [`read_image_file`] off the main thread through gpui's asset cache, then
/// gpui's decoder.
fn load(path: &Arc<Path>, window: &mut Window, cx: &mut App) -> LoadedImage {
    match window.use_asset::<AssetLogger<FileImageLoader>>(path, cx) {
        Some(Ok(image)) => LoadedImage::Loaded(image),
        Some(Err(_)) => LoadedImage::Failed,
        None => LoadedImage::Loading,
    }
}

/// The most bytes an image file may hold. A larger file fails to load
/// (its markdown stays visible) rather than being read.
pub const MAX_IMAGE_FILE_BYTES: u64 = 64 << 20;

/// Loads an image file through [`read_image_file`]; decoding is gpui's, as
/// for every other source.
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
    #[cfg(any(target_os = "linux", target_os = "macos"))]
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("eidola-notepad-{name}-{}", std::process::id()));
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

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn an_endless_device_is_refused_without_reading_it() {
        let err =
            promptly(|| read_image_file(Path::new("/dev/zero"), MAX_IMAGE_FILE_BYTES)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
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
                policy: policy(Some(&dir.join("a.md"))),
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
        policy: ImagePolicy,
        loaded: std::rc::Rc<std::cell::RefCell<Option<LoadedImage>>>,
    }

    impl gpui::Render for LoadProbe {
        fn render(
            &mut self,
            window: &mut Window,
            cx: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            let loaded = gpui_markdown_editor::image::load(&self.url, &self.policy, window, cx);
            *self.loaded.borrow_mut() = Some(loaded);
            gpui::div()
        }
    }
}
