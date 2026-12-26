// The page's own calls (src/web.rs): a reload, and a file of this document's own origin — the
// bundle the shell served. The shell serves nothing else, and the page's policy connects nowhere
// else.

/** Load the document again: the shell serves whichever bundle is now active. */
export function reloadPage() {
  location.reload();
}

/** A bundle file, as text. */
export async function fetchText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return await response.text();
}

/**
 * `onVisible` runs each time the reader comes back to the app: the page becomes visible again
 * (the app returns to the foreground), or the window regains focus after losing it. On an iPad
 * another app can open in a window over this one, the browser after a checkout among them, and
 * the page then never stops being visible: only its focus says the reader went and came back.
 */
export function watchVisibility(onVisible) {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") onVisible();
  });
  let blurred = false;
  window.addEventListener("blur", () => {
    blurred = true;
  });
  window.addEventListener("focus", () => {
    if (blurred) {
      blurred = false;
      onVisible();
    }
  });
}

/** Tells `onChange` whether the reader asks for less motion: now, and whenever it changes. */
export function watchReducedMotion(onChange) {
  const query = matchMedia("(prefers-reduced-motion: reduce)");
  onChange(query.matches);
  query.addEventListener("change", (e) => onChange(e.matches));
}

/**
 * Tells `onChange` the size in px at which the device's text-size setting draws text that is 17px
 * by default: now, when it changes, and when the reader comes back to the app. The app draws on a
 * canvas, which no such setting reaches, so an element out of sight is measured instead. iOS sizes
 * `-apple-system-body` by Dynamic Type; elsewhere that font is no font, the 17px stands, and
 * Android's WebView scales it by the system's font size.
 */
export function watchTextSize(onChange) {
  const sample = document.createElement("span");
  sample.textContent = "M";
  sample.setAttribute("aria-hidden", "true");
  sample.style.cssText =
    "position:fixed;top:0;left:-9999px;visibility:hidden;pointer-events:none;font:17px sans-serif;font:-apple-system-body";
  document.body.append(sample);
  const report = () => onChange(Number.parseFloat(getComputedStyle(sample).fontSize));
  report();
  new ResizeObserver(report).observe(sample);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") report();
  });
}
