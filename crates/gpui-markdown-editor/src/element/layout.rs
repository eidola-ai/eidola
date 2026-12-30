//! One block laid out in its own box, and drawn from that. Measuring a block
//! and painting it are the same layout asked twice, so the room a block takes
//! is the room it fills.

use super::*;
use crate::image::LoadedImage;

/// What a block is laid out among.
pub(super) struct Surroundings<'a> {
    pub(super) source: &'a str,
    pub(super) style: &'a MarkdownStyle,
    /// The containers of the blocks before and after.
    pub(super) prev: Option<&'a [Container]>,
    pub(super) next: Option<&'a [Container]>,
    /// `None` in a quote, whose blocks are not the document's to be kept by
    /// their place in it.
    pub(super) cache: Option<&'a RefCell<ShapeCache>>,
    pub(super) images: &'a BlockImages,
    /// What the host has for the block, if it is an embed.
    pub(super) embed: Option<&'a str>,
    /// Whether the block is part of an embed. There it is only to be read: a
    /// fenced block has no fence rows, nothing scrolls, and an image shows its
    /// markup, since there is nowhere to ask for it from.
    pub(super) quoted: bool,
}

impl Surroundings<'_> {
    fn shape(
        &self,
        block: &RenderBlock,
        font_size: Pixels,
        width: Option<Pixels>,
        window: &mut Window,
    ) -> Rc<Vec<ShapedLine>> {
        let Self { source, style, .. } = *self;
        match self.cache {
            Some(cache) => {
                shape_block_lines_cached(cache, source, block, style, font_size, width, window)
            }
            None => shape_block_lines(source, block, style, font_size, width, window).into(),
        }
    }

    fn table(
        &self,
        block: &RenderBlock,
        font_size: Pixels,
        width: Pixels,
        window: &mut Window,
    ) -> Rc<Option<TableLayoutOut>> {
        let Self { source, style, .. } = *self;
        match self.cache {
            Some(cache) => {
                layout_table_cached(cache, block, source, font_size, style, width, window)
            }
            None => layout_table(block, source, font_size, style, width, window).into(),
        }
    }
}

/// The images a block shows. They are asked for before it is laid out:
/// `Window::use_asset` needs the entity being rendered on the window's stack,
/// and gpui measures after that has gone.
#[derive(Default)]
pub(super) struct BlockImages {
    /// A [`BlockKind::Image`]'s own.
    block: Option<LoadedImage>,
    /// One for each of `RenderBlock::image_overlays`.
    inline: Vec<LoadedImage>,
}

impl BlockImages {
    pub(super) fn load(
        block: &RenderBlock,
        policy: &crate::image::ImagePolicy,
        window: &mut Window,
        cx: &mut App,
    ) -> Self {
        let mut load = |url: &str| crate::image::load(url, policy, window, cx);
        Self {
            block: match &block.kind {
                BlockKind::Image { dest_url, .. } => Some(load(dest_url)),
                _ => None,
            },
            inline: block
                .image_overlays
                .iter()
                .map(|overlay| load(&overlay.dest_url))
                .collect(),
        }
    }

    fn block_size(&self, font_size: Pixels, max_width: Pixels) -> Option<Size<Pixels>> {
        match self.block.as_ref()? {
            LoadedImage::Loaded(image) => Some(crate::image::block_size(image.as_ref(), max_width)),
            LoadedImage::Loading => {
                Some(crate::image::block_placeholder_size(font_size, max_width))
            }
            LoadedImage::Failed => None,
        }
    }
}

/// What a block draws besides its lines, in place of them or behind them.
pub(super) enum Chrome {
    None,
    /// A thematic break's rule.
    Rule,
    /// A fenced block's background, with the content between its fence rows
    /// set off from them. The range is from the block's own top.
    Code {
        strip: Range<Pixels>,
    },
    /// A quoted fenced block's background, which is all content.
    Panel,
    /// The rules between a table's rows, from the block's own top.
    Table {
        rules: Vec<Pixels>,
    },
    Math(crate::math::MathLayout),
    Image(Arc<gpui::RenderImage>, Size<Pixels>),
    /// The blocks of a quoted passage, in a quote of its own.
    Embed(Vec<BlockLayout>),
}

/// The bar beside a quote. It reaches the edge of the block's box on a side
/// where the neighbour is in the same quote, and meets the neighbour's.
struct Bar {
    left: Pixels,
    joins_above: bool,
    joins_below: bool,
    color: gpui::Hsla,
}

/// A container's marker, beside the line it marks.
struct Marker {
    glyph: Arc<WrappedLine>,
    origin: Point<Pixels>,
    row_height: Pixels,
}

/// A block laid out. The places in it are from the top left of its box, but
/// for its lines and markers, which [`Self::place`] moves with that.
pub(super) struct BlockLayout {
    origin: Point<Pixels>,
    /// What the lines were shaped from: the block, with room made in it for
    /// what is drawn among its words. A question about how a glyph is styled
    /// is one about this.
    pub(super) block: Rc<RenderBlock>,
    pub(super) lines: Vec<LaidOutLine>,
    /// The left edge and the width of what is inside the containers.
    pub(super) left: Pixels,
    pub(super) width: Pixels,
    /// How far the lines are inset from that.
    pub(super) pad: Pixels,
    /// Between the gaps to the blocks above and below.
    pub(super) top: Pixels,
    pub(super) bottom: Pixels,
    /// Where the lines and the inset below them end.
    lines_bottom: Pixels,
    gap_below: Pixels,
    pub(super) line_height: Pixels,
    quoted: bool,
    /// The widest line that scrolls, for a block that does not wrap.
    content_width: Pixels,
    pub(super) scroll_x: Pixels,
    chrome: Chrome,
    /// Over an embed's whole box, under what is in it.
    pub(super) wash: Option<gpui::Hsla>,
    bars: Vec<Bar>,
    markers: Vec<Marker>,
    inline_math: Vec<InlineMathPaintSpec>,
    inline_images: Vec<InlineImagePaintSpec>,
}

impl BlockLayout {
    pub(super) fn new(
        block: &RenderBlock,
        among: &Surroundings,
        width: Pixels,
        window: &mut Window,
    ) -> Self {
        let Surroundings { source, style, .. } = *among;
        let kind = &block.kind;
        let containers = &block.containers;
        let font_size = font_size_for_block(kind, style);
        let line_height = line_height_for_block(kind, style);
        let is_code = is_code_block(kind);
        let pad = block_inner_padding(kind, style);
        let left = containers_left_indent(containers, style, window);
        let width = (width - left).max(px(1.0));
        let top = container_boundary_extra(containers, among.prev, style)
            + spacing_above_for_block(kind, containers, style);
        let gap_below = spacing_below_for_block(kind, containers, style)
            + container_boundary_extra(containers, among.next, style);

        let math = typeset_display_math_block(block, source);
        let mut shaped = block.clone();
        if among.quoted {
            show_image_markup(&mut shaped);
            if math.is_none() && matches!(kind, BlockKind::DisplayMath { .. }) {
                shaped.hidden_ranges.clear();
            }
        }
        let (shaped, inline_math) =
            augment_block_with_math(&shaped, source, font_size, style, window);
        let (mut shaped, inline_images) = augment_block_with_images(
            &shaped,
            &among.images.inline,
            font_size,
            line_height,
            style,
            window,
        );
        let image = among.images.block_size(font_size, width);
        // An image that failed shows its markup, so that it can be put right.
        if matches!(
            kind,
            BlockKind::Image {
                edit_mode: false,
                ..
            }
        ) && image.is_some()
        {
            shaped.hidden_ranges.push(block.source_range.clone());
        }

        let mut lines = Vec::new();
        let mut content_width = px(0.0);
        let mut chrome = Chrome::None;
        let mut y = top + pad;
        let table = is_table_block(kind)
            .then(|| among.table(&shaped, font_size, width, window))
            .and_then(|table| Option::clone(&table));
        if let Some(table) = table {
            lines.extend(table.pieces.into_iter().map(|piece| LaidOutLine {
                line: piece.line,
                origin: point(left + pad + piece.rel_origin.x, y + piece.rel_origin.y),
                row_height: line_height,
                row_stride: line_height,
                wrapped_height: piece.wrapped_height,
                source_range: piece.source_range,
                display_to_source: piece.display_to_source,
                is_delimiter: false,
            }));
            content_width = table.size.width;
            chrome = Chrome::Table {
                rules: table.rule_ys.iter().map(|rule| y + *rule).collect(),
            };
            y += table.size.height;
        } else {
            let wrap_width = (!is_code && !is_table_block(kind)).then_some(width);
            let rows = among.shape(&shaped, font_size, wrap_width, window);
            let (ascent, descent) = body_metrics_for_block(kind, style, font_size, window);
            let mut strip: (Option<Pixels>, Option<Pixels>) = (None, None);
            // The content is set in from the fence rows, and from the block's
            // own edge where a fence is missing.
            let mut after_fence = true;
            let framed = is_code && !among.quoted;
            for row in rows.iter() {
                if among.quoted && row.is_delimiter {
                    continue;
                }
                if framed && row.is_delimiter != after_fence {
                    if after_fence {
                        strip.0 = Some(y);
                    }
                    y += style.code_block_content_padding_y;
                    if row.is_delimiter {
                        strip.1 = Some(y);
                    }
                }
                after_fence = row.is_delimiter;
                // Room for a formula or an image taller than the row goes in
                // the stride, so that every visual row of a wrapped line has
                // it; the words keep the place a plain row would give them.
                let extra = combined_row_extra(
                    compute_math_row_extra(
                        &row.source_range,
                        &inline_math,
                        ascent,
                        descent,
                        line_height,
                    ),
                    compute_image_row_extra(&row.source_range, &inline_images, line_height),
                );
                let row_stride = line_height + extra.total();
                let rows = row.line.wrap_boundaries().len() + 1;
                if !row.is_delimiter {
                    content_width = content_width.max(row.line.width());
                }
                lines.push(LaidOutLine {
                    line: row.line.clone(),
                    origin: point(left + pad, y + extra.top),
                    row_height: line_height,
                    row_stride,
                    wrapped_height: row_stride * rows as f32,
                    source_range: row.source_range.clone(),
                    display_to_source: row.display_to_source.clone(),
                    is_delimiter: row.is_delimiter,
                });
                y += row_stride * rows as f32;
            }
            if framed && !after_fence {
                y += style.code_block_content_padding_y;
                strip.1 = Some(y);
            }
            if framed {
                let (from, to) = strip;
                chrome = Chrome::Code {
                    strip: from.unwrap_or(top + pad)..to.unwrap_or(y.max(top + pad + line_height)),
                };
            } else if is_code {
                chrome = Chrome::Panel;
            }
        }
        if lines.is_empty() {
            // Somewhere for the caret to stand in an empty block.
            if let Some(line) = empty_shaped_line(font_size, window) {
                lines.push(LaidOutLine {
                    line,
                    origin: point(left + pad, y),
                    row_height: line_height,
                    row_stride: line_height,
                    wrapped_height: line_height,
                    source_range: block.source_range.clone(),
                    display_to_source: [block.source_range.start].into(),
                    is_delimiter: false,
                });
            }
            y += line_height;
        }
        let lines_bottom = y + pad;

        // What is drawn in place of the lines says how tall the block is; a
        // block being edited in its source keeps at least that height, so that
        // the blocks round it stay where they are.
        let mut content = lines_bottom - top;
        let drawn = match (kind, math) {
            (BlockKind::DisplayMath { edit_mode, .. }, Some(math)) => {
                let height = math.size(font_size).height;
                if !edit_mode {
                    chrome = Chrome::Math(math);
                }
                Some((*edit_mode, height))
            }
            (BlockKind::Image { edit_mode, .. }, _) => image.map(|size| {
                if let Some(LoadedImage::Loaded(image)) = &among.images.block
                    && !edit_mode
                {
                    chrome = Chrome::Image(image.clone(), size);
                }
                (*edit_mode, size.height)
            }),
            (BlockKind::Embed { .. }, _) => among.embed.map(|content| {
                let inset = style.blockquote_indent;
                let mut blocks = quoted_blocks(content, style, width - inset, window);
                let height = blocks.last().map_or(px(0.0), |b| b.origin.y + b.height());
                for block in &mut blocks {
                    block.translate(point(left + inset, top));
                }
                chrome = Chrome::Embed(blocks);
                (false, height)
            }),
            (BlockKind::ThematicBreak, _) => {
                chrome = Chrome::Rule;
                None
            }
            _ => None,
        };
        if let Some((edited, height)) = drawn {
            let height = height.max(line_height);
            content = if edited { content.max(height) } else { height };
        }

        let bars = containers.iter().enumerate();
        let bars = bars
            .filter(|(_, container)| matches!(container, Container::BlockQuote { .. }))
            .map(|(level, container)| Bar {
                left: container_x_at_level(containers, level, style, window)
                    + style.blockquote_border_inset,
                joins_above: level_shared_with_neighbor(level, containers, among.prev),
                joins_below: level_shared_with_neighbor(level, containers, among.next),
                color: blockquote_bar_color(container, style),
            })
            .collect();
        let markers = markers(block, &lines, style, window);
        Self {
            origin: Point::default(),
            block: shaped.into(),
            lines,
            left,
            width,
            pad,
            top,
            bottom: top + content,
            lines_bottom,
            gap_below,
            line_height,
            quoted: among.quoted,
            content_width,
            scroll_x: px(0.0),
            chrome,
            wash: None,
            bars,
            markers,
            inline_math,
            inline_images,
        }
    }

    /// The height of the block's box, with the gaps above and below.
    pub(super) fn height(&self) -> Pixels {
        self.bottom + self.gap_below
    }

    /// Put the box at `origin`, as tall as gpui made it: it snaps an element's
    /// edges to the device's pixels, which moves them a little.
    pub(super) fn place(&mut self, origin: Point<Pixels>, height: Pixels) {
        self.bottom = (height - self.gap_below).max(self.lines_bottom);
        self.translate(origin);
    }

    fn translate(&mut self, by: Point<Pixels>) {
        self.origin += by;
        for line in &mut self.lines {
            line.origin += by;
        }
        for marker in &mut self.markers {
            marker.origin += by;
        }
        if let Chrome::Embed(blocks) = &mut self.chrome {
            blocks.iter_mut().for_each(|block| block.translate(by));
        }
    }

    /// The width there is for the lines.
    pub(super) fn visible_width(&self) -> Pixels {
        (self.width - self.pad * 2.).max(px(1.0))
    }

    /// Whether the block scrolls sideways where another would wrap.
    pub(super) fn scrolls(&self) -> bool {
        is_code_block(&self.block.kind) || is_table_block(&self.block.kind)
    }

    /// How far the block scrolls at most.
    pub(super) fn max_scroll(&self) -> Pixels {
        if !self.scrolls() || self.quoted {
            return px(0.0);
        }
        (self.content_width - self.visible_width()).max(px(0.0))
    }

    /// Scroll sideways. The fence rows are a frame that stays where it is.
    pub(super) fn scroll_to(&mut self, x: Pixels) {
        let by = x - self.scroll_x;
        self.scroll_x = x;
        for line in self.lines.iter_mut().filter(|line| !line.is_delimiter) {
            line.origin.x -= by;
        }
    }

    fn rect(&self, left: Pixels, top: Pixels, width: Pixels, height: Pixels) -> Bounds<Pixels> {
        Bounds::new(
            self.origin + point(left, top),
            size(width, height.max(px(0.0))),
        )
    }

    /// What is inside the containers and between the gaps.
    pub(super) fn content_bounds(&self) -> Bounds<Pixels> {
        self.rect(self.left, self.top, self.width, self.bottom - self.top)
    }

    /// Draw the block, whose lines are `lines`, with `live` over it.
    pub(super) fn paint(
        &self,
        lines: &[LaidOutLine],
        live: Live,
        style: &MarkdownStyle,
        window: &mut Window,
        cx: &mut App,
    ) {
        for bar in &self.bars {
            let top = if bar.joins_above { px(0.0) } else { self.top };
            let bottom = if bar.joins_below {
                self.height()
            } else {
                self.bottom
            };
            let width = style.blockquote_border_width;
            window.paint_quad(fill(
                self.rect(bar.left, top, width, bottom - top),
                bar.color,
            ));
        }
        for marker in &self.markers {
            paint_line(&marker.glyph, marker.origin, marker.row_height, window, cx);
        }

        let origin = self.origin + point(self.left + self.pad, self.top + self.pad);
        let text_color = style.text_color_in(&self.block.containers);
        match &self.chrome {
            Chrome::None | Chrome::Table { .. } => {}
            Chrome::Rule => {
                let thickness = style.thematic_break_thickness;
                let top = self.top + (self.line_height - thickness) / 2.0;
                let rule = self.rect(self.left, top, self.width, thickness);
                window.paint_quad(fill(rule, style.thematic_break_color));
            }
            Chrome::Code { strip } => {
                paint_panel(
                    self.content_bounds(),
                    style.code_block_background,
                    style,
                    window,
                );
                let strip = self.strip_bounds(strip);
                if strip.size.height > px(0.0) {
                    window.paint_quad(fill(strip, style.code_block_content_background));
                }
            }
            Chrome::Math(math) => {
                let _ = crate::math::register_katex_fonts(&window.text_system().clone());
                let font_size = font_size_for_block(&self.block.kind, style);
                math.paint(origin, font_size, text_color, window, cx);
            }
            Chrome::Image(image, size) => {
                crate::image::paint(image.clone(), Bounds::new(origin, *size), window);
            }
            Chrome::Panel => paint_panel(
                self.content_bounds(),
                style.code_block_content_background,
                style,
                window,
            ),
            Chrome::Embed(blocks) => {
                let bounds = self.content_bounds();
                let bar = Bounds::new(
                    bounds.origin + point(style.blockquote_border_inset, px(0.0)),
                    size(style.blockquote_border_width, bounds.size.height),
                );
                if let Some(wash) = self.wash {
                    window.paint_quad(fill(bounds, wash));
                }
                window.paint_quad(fill(bar, style.blockquote_border_color));
                // A table or a line of code too wide for the quote ends at it.
                window.with_content_mask(Some(ContentMask { bounds }), |window| {
                    for block in blocks {
                        block.paint(&block.lines, Live::default(), style, window, cx);
                    }
                });
            }
        }

        if let Chrome::Code { strip } = &self.chrome {
            let (fence, content) = live.split();
            paint_text(lines, true, fence, window, cx);
            let mask = ContentMask {
                bounds: self.strip_bounds(strip),
            };
            window.with_content_mask(Some(mask), |window| {
                paint_text(lines, false, content, window, cx);
            });
            if self.max_scroll() > px(0.0) {
                // On the seam between the content and the closing fence.
                let track = self.strip_bounds(strip);
                self.paint_scrollbar(track, track.bottom(), style, window);
            }
            return;
        }

        let band = self.content_bounds();
        let overflows = self.max_scroll() > px(0.0);
        let mask = overflows.then_some(ContentMask { bounds: band });
        window.with_content_mask(mask, |window| {
            if let Chrome::Table { rules } = &self.chrome {
                let left = self.left + self.pad - self.scroll_x;
                let width = self.content_width.max(px(1.0));
                for rule in rules {
                    let rule = self.rect(left, *rule - px(0.5), width, px(1.0));
                    window.paint_quad(fill(rule, style.table_rule_color));
                }
            }
            let index = BlockIndex::new(&self.block);
            for line in lines {
                for chip in run_background_bounds(
                    &line.line,
                    &line.display_to_source,
                    line.origin,
                    line.row_stride,
                    line.row_height,
                    &index,
                    style,
                ) {
                    window.paint_quad(fill(chip, style.inline_code_background));
                }
            }
            let (caret, live) = live.without_caret();
            paint_text(lines, false, live, window, cx);
            paint_emphasis_dots(lines, &self.block, style, window);
            paint_inline_math_overlays(
                &self.inline_math,
                lines,
                style,
                &self.block.kind,
                text_color,
                window,
                cx,
            );
            paint_inline_image_overlays(&self.inline_images, lines, window);
            if let Some(caret) = caret {
                window.paint_quad(caret.quad);
            }
        });
        if overflows {
            self.paint_scrollbar(band, band.bottom() - px(3.0), style, window);
        }
    }

    fn strip_bounds(&self, strip: &Range<Pixels>) -> Bounds<Pixels> {
        self.rect(self.left, strip.start, self.width, strip.end - strip.start)
    }

    fn paint_scrollbar(
        &self,
        band: Bounds<Pixels>,
        top: Pixels,
        style: &MarkdownStyle,
        window: &mut Window,
    ) {
        paint_h_scrollbar_at(
            window,
            style,
            top,
            band.left(),
            band.right(),
            self.content_width,
            self.visible_width(),
            self.scroll_x,
        );
    }
}

/// The blocks of a quoted passage, each below the last, from its top left.
/// It is rendered as a post is, with nothing revealed for a caret.
fn quoted_blocks(
    content: &str,
    style: &MarkdownStyle,
    width: Pixels,
    window: &mut Window,
) -> Vec<BlockLayout> {
    let state = crate::state::EditorState::with_markdown(content);
    let tree = crate::parser::parse(content);
    let mut spec = crate::render::render_readonly(
        &state,
        &tree,
        &crate::embed::EmbedMap::default(),
        crate::render::FrontMatter::Show,
    );
    style.title_alerts(&mut spec.blocks);

    let containers = |i: usize| spec.blocks.get(i).map(|b| b.containers.as_slice());
    let images = BlockImages::default();
    let mut top = px(0.0);
    let mut out = Vec::with_capacity(spec.blocks.len());
    for (i, block) in spec.blocks.iter().enumerate() {
        let among = Surroundings {
            source: content,
            style,
            prev: i.checked_sub(1).and_then(containers),
            next: containers(i + 1),
            cache: None,
            images: &images,
            embed: None,
            quoted: true,
        };
        let mut layout = BlockLayout::new(block, &among, width.max(px(1.0)), window);
        layout.translate(point(px(0.0), top));
        top += layout.height();
        out.push(layout);
    }
    out
}

/// What an embed has drawn, for a test to ask after.
#[derive(Default)]
pub(crate) struct QuotedContent {
    pub(crate) texts: Vec<(SharedString, Point<Pixels>)>,
    pub(crate) code_panels: usize,
    pub(crate) math: usize,
    pub(crate) rules: usize,
    pub(crate) bars: usize,
}

impl BlockLayout {
    pub(super) fn quoted_content(&self) -> Option<QuotedContent> {
        let Chrome::Embed(blocks) = &self.chrome else {
            return None;
        };
        let mut out = QuotedContent::default();
        for block in blocks {
            let lines = block.lines.iter().map(|line| (&line.line, line.origin));
            let markers = block.markers.iter().map(|m| (&m.glyph, m.origin));
            let texts = lines
                .chain(markers)
                .map(|(line, at)| (line.text.clone(), at));
            out.texts.extend(texts.filter(|(text, _)| !text.is_empty()));
            out.bars += block.bars.len();
            out.math += block.inline_math.len();
            match &block.chrome {
                Chrome::Panel => out.code_panels += 1,
                Chrome::Math(_) => out.math += 1,
                Chrome::Rule => out.rules += 1,
                Chrome::Table { rules } => out.rules += rules.len(),
                _ => {}
            }
        }
        Some(out)
    }
}

/// What is drawn over a block that is not in the document: the selection, the
/// host's highlights, the caret.
#[derive(Default)]
pub(super) struct Live {
    /// Under the text, in this order.
    pub(super) washes: Vec<TaggedQuad>,
    pub(super) caret: Option<TaggedQuad>,
}

impl Live {
    /// What belongs to the fence rows, and what to the rest.
    fn split(self) -> (Self, Self) {
        let (fence, content) = self.washes.into_iter().partition(|q| q.is_delimiter);
        let (on_fence, on_content) = match self.caret {
            Some(caret) if caret.is_delimiter => (Some(caret), None),
            caret => (None, caret),
        };
        let fence = Self {
            washes: fence,
            caret: on_fence,
        };
        let content = Self {
            washes: content,
            caret: on_content,
        };
        (fence, content)
    }

    fn without_caret(mut self) -> (Option<TaggedQuad>, Self) {
        (self.caret.take(), self)
    }
}

/// Draw those of `lines` that are fence rows, or those that are not.
fn paint_text(lines: &[LaidOutLine], fences: bool, live: Live, window: &mut Window, cx: &mut App) {
    for wash in live.washes {
        window.paint_quad(wash.quad);
    }
    for line in lines.iter().filter(|line| line.is_delimiter == fences) {
        paint_line(&line.line, line.paint_origin(), line.row_stride, window, cx);
    }
    if let Some(caret) = live.caret {
        window.paint_quad(caret.quad);
    }
}

fn paint_line(
    line: &WrappedLine,
    origin: Point<Pixels>,
    row_stride: Pixels,
    window: &mut Window,
    cx: &mut App,
) {
    let align = gpui::TextAlign::Left;
    let _ = line.paint(origin, row_stride, align, None, window, cx);
}

fn paint_panel(
    bounds: Bounds<Pixels>,
    color: gpui::Hsla,
    style: &MarkdownStyle,
    window: &mut Window,
) {
    window.paint_quad(quad(
        bounds,
        style.code_block_radius,
        color,
        Edges::default(),
        gpui::transparent_black(),
        BorderStyle::default(),
    ));
}

/// The markers of the containers that begin in `block`, each beside its line,
/// in the strip its container indents by. A list's end at its content's edge,
/// so that markers of different widths line up; a quote's is centred on the
/// quote's bar.
fn markers(
    block: &RenderBlock,
    lines: &[LaidOutLine],
    style: &MarkdownStyle,
    window: &mut Window,
) -> Vec<Marker> {
    let mut out = Vec::new();
    for marker in &block.marker_overlays {
        let ranges = lines.iter().map(|line| line.source_range.clone());
        let Some(line) = marker_line(ranges, marker.source_range.start).map(|i| &lines[i]) else {
            continue;
        };
        let (glyph, left) = match block.containers.get(marker.level) {
            None => continue,
            Some(Container::BlockQuote { .. }) => {
                let Some(glyph) = shape_quote_marker(&block.kind, style, window) else {
                    continue;
                };
                let bar = container_x_at_level(&block.containers, marker.level, style, window)
                    + style.blockquote_border_inset;
                let left = bar + (style.blockquote_border_width - glyph.width()) / 2.0;
                (glyph, left)
            }
            Some(Container::ListItem {
                kind,
                cursor_inside,
                ..
            }) => {
                let text = list_marker_display_text(*kind, *cursor_inside);
                let Some(glyph) = shape_marker_text(&text, style, window) else {
                    continue;
                };
                let edge = container_x_at_level(&block.containers, marker.level + 1, style, window);
                let left = edge - glyph.width();
                (glyph, left)
            }
        };
        out.push(Marker {
            glyph,
            origin: point(left, line.origin.y),
            row_height: line.row_height,
        });
    }
    out
}

fn shape_quote_marker(
    kind: &BlockKind,
    style: &MarkdownStyle,
    window: &mut Window,
) -> Option<Arc<WrappedLine>> {
    let runs = [TextRun {
        len: 1,
        font: base_font_for_block(kind, style),
        color: style.delimiter_color,
        background_color: None,
        underline: None,
        strikethrough: None,
    }];
    let font_size = font_size_for_block(kind, style);
    window
        .text_system()
        .shape_text(SharedString::from(">"), font_size, &runs, None, None)
        .ok()?
        .into_iter()
        .next()
        .map(Arc::new)
}

#[cfg(test)]
mod tests {
    use super::super::tests::with_style;
    use super::*;

    #[gpui::test]
    fn a_quoted_alert_has_its_kinds_colour(cx: &mut gpui::TestAppContext) {
        let content = "> [!WARNING]\n> Mind the gap.\n\n> aside";
        with_style(cx, |window, style| {
            let blocks = quoted_blocks(content, style, px(600.0), window);
            let bars: Vec<_> = blocks.iter().flat_map(|b| &b.bars).collect();
            let alert = style.alert_color(crate::syntax::AlertKind::Warning);
            assert_ne!(alert, style.blockquote_border_color);
            let colors: Vec<_> = bars.iter().map(|bar| bar.color).collect();
            assert_eq!(colors, [alert, alert, style.blockquote_border_color]);
            assert!(bars[0].joins_below && bars[1].joins_above && !bars[1].joins_below);
        });
    }

    /// A quote's blocks are as wide and as tall as the same blocks in a
    /// document, but for what a quote leaves out.
    #[gpui::test]
    fn a_quoted_block_is_laid_out_as_the_documents_is(cx: &mut gpui::TestAppContext) {
        let content = "# One\n\nSome *words* and $x^2$.\n\n- a\n  - b\n\n\
                       | a | b |\n| - | - |\n| c | d |\n\n$$\ny\n$$\n\n---";
        with_style(cx, |window, style| {
            let quoted = quoted_blocks(content, style, px(300.0), window);
            let state = crate::state::EditorState::with_markdown(content);
            let spec = crate::render::render_readonly(
                &state,
                &crate::parser::parse(content),
                &crate::embed::EmbedMap::default(),
                crate::render::FrontMatter::Show,
            );
            let (cache, images) = (RefCell::default(), BlockImages::default());
            let containers = |i: usize| spec.blocks.get(i).map(|b| b.containers.as_slice());
            assert_eq!(quoted.len(), spec.blocks.len());
            let mut top = px(0.0);
            for (i, (quoted, block)) in quoted.iter().zip(&spec.blocks).enumerate() {
                let among = Surroundings {
                    source: content,
                    style,
                    prev: i.checked_sub(1).and_then(containers),
                    next: containers(i + 1),
                    cache: Some(&cache),
                    images: &images,
                    embed: None,
                    quoted: false,
                };
                let own = BlockLayout::new(block, &among, px(300.0), window);
                assert_eq!(quoted.origin.y, top, "block {i}");
                assert_eq!(quoted.height(), own.height(), "block {i}");
                let at = |layout: &BlockLayout| -> Vec<_> {
                    let lines = layout.lines.iter().map(|line| line.origin);
                    let markers = layout.markers.iter().map(|marker| marker.origin);
                    lines.chain(markers).map(|o| o - layout.origin).collect()
                };
                let (places, expected) = (at(quoted), at(&own));
                assert_eq!(places.len(), expected.len(), "block {i}");
                for (place, expected) in places.iter().zip(&expected) {
                    let off = *place - *expected;
                    assert!(
                        off.x.abs() < px(0.01) && off.y.abs() < px(0.01),
                        "block {i}"
                    );
                }
                top += own.height();
            }
        });
    }
}
