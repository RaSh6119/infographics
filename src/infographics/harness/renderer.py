"""Render one self-contained HTML page to a full-page PNG, and report whether it failed.

A render failure scores 0 in every metric, so this module decides what counts as one:

    timeout       the page did not finish within the deadline (for example an infinite loop)
    render_error  the browser or page crashed
    js_error      a script threw an uncaught error
    broken_asset  an image failed to load, or the page requested anything outside itself
    blank         nothing visible was drawn
    too_tall      the page is taller than Chromium can capture reliably

The page runs with no network access. Generated code cannot reach the internet, so a page
that depends on a CDN or web font fails here on every machine, instead of passing or failing
according to the network it happened to run on.

Warnings (console errors, content wider than 1080 px) are recorded but do not fail the page.

Usage:
    with Renderer() as renderer:
        result = renderer.render(html, "runs/example/render.png")

With inspect=True (used by the fine-tuning rewards, src/infographics/rewards/), a page that rendered
without failures is also inspected: every visible text node's words, boxes, font size, colour and
clipping are read from the DOM, and two more screenshots are taken with injected styles:

    <name>.notext.png    the same page with text glyphs made transparent
    <name>.textonly.png  only the text, in black on white, with everything else hidden

Comparing the three shows whether each piece of text was actually drawn where it sits, so text that
is hidden, covered by an icon, clipped, or the same colour as its background can't pass as present.
None of this changes the main screenshot.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, ImageChops
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

PAGE_WIDTH = 1080
VIEWPORT_HEIGHT = 800
MAX_PAGE_HEIGHT = 16384  # Chromium's texture limit; captures beyond it are unreliable
DEFAULT_TIMEOUT_S = 30.0
SETTLE_MS = 250  # lets short timers and script-drawn content finish before the capture

# A pixel counts as drawn if it differs from the background by more than the tolerance
# (0-255). A page needs a few drawn pixels, so that compression noise does not count.
BLANK_TOLERANCE = 8
BLANK_MIN_DRAWN_PIXELS = 50

CLOSE_TIMEOUT_S = 5.0
NOTEXT_SUFFIX = ".notext.png"
TEXTONLY_SUFFIX = ".textonly.png"
MAX_DETAIL_CHARS = 300

# The page is served from this address so relative links arrive as requests that can be
# caught and reported. The .invalid domain is reserved and never resolves.
PAGE_URL = "http://infographic.invalid/"

INSPECT_PAGE_JS = """
async (settleMs) => {
  const images = [...document.images];
  for (const image of images) image.loading = "eager";
  await Promise.all(images.map((image) => image.complete ? null : new Promise((done) => {
    image.addEventListener("load", done, { once: true });
    image.addEventListener("error", done, { once: true });
  })));
  await document.fonts.ready;
  await new Promise((done) => setTimeout(done, settleMs));
  await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));

  const root = document.documentElement;
  const body = document.body;
  return {
    brokenImages: images
      .filter((image) => !image.complete || image.naturalWidth === 0)
      .map((image) => image.currentSrc || image.getAttribute("src") || "(no src)"),
    hasContent: Boolean(
      body && (body.innerText.trim() || body.querySelector("svg, img, canvas, video"))
    ),
    width: root.scrollWidth,
    height: root.scrollHeight,
  };
}
"""


# Every rendered text node, with its boxes in page coordinates. SVG font sizes are scaled by the
# element's transform, so a 10-unit font in a viewBox drawn at 3x counts as 30 px.
TEXT_ITEMS_JS = """
() => {
  const SKIP = new Set(["script", "style", "noscript", "template", "title", "desc", "metadata",
    "defs", "clippath", "mask", "pattern", "symbol", "marker", "lineargradient", "radialgradient"]);
  const skipped = (element) => {
    for (let e = element; e; e = e.parentElement) {
      if (SKIP.has(e.tagName.toLowerCase())) return true;
    }
    return false;
  };
  const clippers = (element) => {
    const boxes = [];
    // Starts at the text's own element: a box with overflow: hidden clips its own text.
    for (let e = element; e && e !== document.documentElement; e = e.parentElement) {
      const style = getComputedStyle(e);
      if (style.overflowX !== "visible" || style.overflowY !== "visible") {
        const r = e.getBoundingClientRect();
        boxes.push([r.left, r.top, r.right, r.bottom]);
      }
    }
    return boxes;
  };
  const items = [];
  const root = document.body || document.documentElement;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const text = node.textContent.replace(/\\s+/g, " ").trim();
    const element = node.parentElement;
    if (!text || !element || skipped(element)) continue;
    const isSvg = element instanceof SVGElement;
    const range = document.createRange();
    range.selectNodeContents(node);
    let rects = [...range.getClientRects()].filter((r) => r.width > 0 && r.height > 0);
    if (!rects.length && isSvg) {
      const r = element.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) rects = [r];
    }
    if (!rects.length) continue;  // display: none, or nothing laid out
    const style = getComputedStyle(element);
    let fontPx = parseFloat(style.fontSize) || 0;
    if (isSvg && element.getScreenCTM) {
      const m = element.getScreenCTM();
      if (m) fontPx *= Math.hypot(m.a, m.b);
    }
    const x = window.scrollX, y = window.scrollY;
    const shift = (b) => [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
    items.push({
      text,
      svg: isSvg,
      rects: rects.map((r) => shift([r.left, r.top, r.right, r.bottom])),
      clips: clippers(element).map(shift),
      font_px: Math.round(fontPx * 100) / 100,
      font_weight: parseInt(style.fontWeight, 10) || 400,
      font_family: style.fontFamily,
      color: isSvg ? style.fill : style.color,
    });
  }
  return items;
}
"""

# Hides text glyphs only. `color` is left alone because icons and borders often use currentColor.
HIDE_TEXT_CSS = """
*, *::before, *::after {
  -webkit-text-fill-color: transparent !important;
  -webkit-text-stroke-width: 0 !important;
  text-shadow: none !important;
}
svg text, svg tspan, svg textPath { fill: transparent !important; stroke: transparent !important; }
"""

# Everything but text is hidden; text is black and fully opaque. Visibility, opacity and colour
# don't change layout, so the text sits exactly where it does in the main screenshot.
TEXT_ONLY_CSS = """
html, body { background: #fff !important; }
*, *::before, *::after {
  background: transparent !important;
  border-color: transparent !important;
  outline-color: transparent !important;
  box-shadow: none !important;
  text-shadow: none !important;
  text-decoration-color: transparent !important;
  -webkit-text-fill-color: #000 !important;
  -webkit-text-stroke-width: 0 !important;
  opacity: 1 !important;
  filter: none !important;
  mix-blend-mode: normal !important;
  visibility: visible !important;
}
img, video, canvas, iframe, object, embed { visibility: hidden !important; }
/* "svg *" below doesn't match inside a <use>'s shadow tree, so hide placed symbols whole. */
use { display: none !important; }
svg *:not(text):not(tspan):not(textPath) { visibility: hidden !important; }
/* HTML inside an SVG foreignObject is text too. The :not(#x) adds an id's worth of specificity,
   so this beats the rule above. */
svg foreignObject *:not(#__never__) { visibility: visible !important; }
svg text, svg tspan, svg textPath {
  visibility: visible !important; fill: #000 !important; stroke: none !important;
}
"""


@dataclass
class Failure:
    kind: str
    detail: str = ""


@dataclass
class RenderResult:
    png_path: str | None = None  # also set for a failed page if it could be captured
    width: int | None = None
    height: int | None = None
    elapsed_s: float = 0.0
    failures: list[Failure] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Set only by render(..., inspect=True) on a page without failures: text_items, notext_png,
    # textonly_png. See the module docstring.
    inspection: dict | None = None

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        record = {"ok": self.ok, **asdict(self)}
        if record["inspection"] is None:
            del record["inspection"]  # keeps run records unchanged for ordinary runs
        return record


def _inspection_paths(out_png: Path) -> tuple[Path, Path]:
    stem = out_png.with_suffix("")
    return Path(f"{stem}{NOTEXT_SUFFIX}"), Path(f"{stem}{TEXTONLY_SUFFIX}")


def _shorten(text: str) -> str:
    return text if len(text) <= MAX_DETAIL_CHARS else text[:MAX_DETAIL_CHARS] + "..."


def _is_blank_image(png_path: Path) -> bool:
    with Image.open(png_path) as image:
        rgb = image.convert("RGB")
    _, background = max(rgb.getcolors(maxcolors=rgb.width * rgb.height))
    difference = ImageChops.difference(rgb, Image.new("RGB", rgb.size, background))
    histogram = difference.convert("L").histogram()
    return sum(histogram[BLANK_TOLERANCE + 1 :]) < BLANK_MIN_DRAWN_PIXELS


class Renderer:
    """Keeps one browser open across renders. Each page gets its own isolated context."""

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S):
        self.timeout_s = timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._playwright = None
        self._browser = None

    def __enter__(self) -> "Renderer":
        self._loop = asyncio.new_event_loop()
        self._playwright = self._loop.run_until_complete(async_playwright().start())
        self._browser = self._loop.run_until_complete(self._playwright.chromium.launch())
        return self

    def __exit__(self, *exc_info) -> None:
        self._loop.run_until_complete(self._close_browser())
        self._loop.run_until_complete(self._playwright.stop())
        self._loop.close()

    def render(self, html: str, out_png: str | Path, inspect: bool = False) -> RenderResult:
        return self._loop.run_until_complete(self._render(html, Path(out_png), inspect))

    async def _render(self, html: str, out_png: Path, inspect: bool = False) -> RenderResult:
        start = time.perf_counter()
        result = RenderResult()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        # A failed rerun must not leave an old image behind.
        for path in (out_png, *_inspection_paths(out_png)):
            path.unlink(missing_ok=True)

        if not self._browser.is_connected():
            await self._restart_browser()
        context = await self._browser.new_context(
            viewport={"width": PAGE_WIDTH, "height": VIEWPORT_HEIGHT},
            device_scale_factor=1,
            color_scheme="light",
            reduced_motion="reduce",
            locale="en-US",
            timezone_id="UTC",
            service_workers="block",
            offline=True,
        )
        try:
            await asyncio.wait_for(
                self._capture(context, html, out_png, result, inspect), self.timeout_s
            )
        except asyncio.TimeoutError:
            result.failures.append(Failure("timeout", f"exceeded {self.timeout_s:g} s"))
        except PlaywrightError as error:
            result.failures.append(Failure("render_error", _shorten(str(error))))

        try:
            await asyncio.wait_for(context.close(), CLOSE_TIMEOUT_S)
        except (asyncio.TimeoutError, PlaywrightError):
            await self._restart_browser()  # a hung page can block closing its context

        result.elapsed_s = round(time.perf_counter() - start, 3)
        return result

    async def _capture(
        self, context, html: str, out_png: Path, result: RenderResult, inspect: bool = False
    ) -> None:
        async def handle_request(route) -> None:
            url = route.request.url
            if url == PAGE_URL:
                await route.fulfill(body=html, content_type="text/html; charset=utf-8")
            elif url.startswith(("data:", "blob:")):
                await route.continue_()
            else:
                result.failures.append(Failure("broken_asset", _shorten(url)))
                await route.abort()

        def handle_console(message) -> None:
            # Failed loads are already reported as broken assets.
            if message.type == "error" and not message.text.startswith("Failed to load resource"):
                result.warnings.append(f"console error: {_shorten(message.text)}")

        def handle_page_error(error) -> None:
            result.failures.append(Failure("js_error", _shorten(str(error))))

        await context.route("**/*", handle_request)
        page = await context.new_page()
        page.on("console", handle_console)
        page.on("pageerror", handle_page_error)

        await page.goto(PAGE_URL, wait_until="load")
        info = await page.evaluate(INSPECT_PAGE_JS, SETTLE_MS)

        for src in info["brokenImages"]:
            # Requests the route handler aborted have already been reported.
            detail = _shorten(src)
            if not any(f.kind == "broken_asset" and f.detail == detail for f in result.failures):
                result.failures.append(Failure("broken_asset", detail))
        result.width, result.height = info["width"], info["height"]
        if result.width > PAGE_WIDTH:
            result.warnings.append(f"content is {result.width} px wide, expected {PAGE_WIDTH}")
        if result.height > MAX_PAGE_HEIGHT:
            result.failures.append(
                Failure("too_tall", f"{result.height} px, limit {MAX_PAGE_HEIGHT}")
            )
            return

        await page.screenshot(path=str(out_png), full_page=True, animations="disabled")
        result.png_path = str(out_png)
        if not info["hasContent"]:
            result.failures.append(Failure("blank", "page has no text or graphics"))
        elif _is_blank_image(out_png):
            result.failures.append(Failure("blank", "nothing visible was drawn"))

        if inspect and not result.failures:
            result.inspection = await self._inspect(page, out_png)

    async def _inspect(self, page, out_png: Path) -> dict:
        items = await page.evaluate(TEXT_ITEMS_JS)
        notext_png, textonly_png = _inspection_paths(out_png)
        style = await page.add_style_tag(content=HIDE_TEXT_CSS)
        await page.screenshot(path=str(notext_png), full_page=True, animations="disabled")
        await style.evaluate("node => node.remove()")
        await page.add_style_tag(content=TEXT_ONLY_CSS)
        await page.screenshot(path=str(textonly_png), full_page=True, animations="disabled")
        return {"text_items": items, "notext_png": str(notext_png), "textonly_png": str(textonly_png)}

    async def _close_browser(self) -> None:
        try:
            await asyncio.wait_for(self._browser.close(), CLOSE_TIMEOUT_S)
        except (asyncio.TimeoutError, PlaywrightError):
            pass

    async def _restart_browser(self) -> None:
        await self._close_browser()
        self._browser = await self._playwright.chromium.launch()
