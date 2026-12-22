// Loads the app's wasm and starts it on the shell (src/web.rs → start): the
// app draws its own window, boots behind it, and confirms the bundle once it
// has drawn. Only a failure to load or start the wasm is reported here, in the
// device's language: the app's own translations are in the wasm that is missing.
import init, { start } from "./eidola_mobile.js";

const FAILED = {
  en: (detail) => `Eidola couldn’t start. Details: “${detail}”`,
  es: (detail) => `Eidola no pudo iniciarse. Detalles: «${detail}»`,
  fr: (detail) => `Eidola n’a pas pu démarrer. Détails : « ${detail} »`,
  "zh-Hans": (detail) => `Eidola 无法启动。详情：“${detail}”`,
  "zh-Hant": (detail) => `Eidola 無法啟動。詳細資訊：「${detail}」`,
};

/** The first of the device's languages the app speaks, else English. */
function language() {
  for (const tag of navigator.languages ?? []) {
    const locale = new Intl.Locale(tag).maximize();
    const name = locale.language === "zh" ? `zh-${locale.script}` : locale.language;
    if (name in FAILED) return name;
  }
  return "en";
}

try {
  await init();
  start();
} catch (e) {
  const lang = language();
  document.documentElement.lang = lang;
  document.getElementById("status").textContent = FAILED[lang](String(e?.message ?? e));
}
