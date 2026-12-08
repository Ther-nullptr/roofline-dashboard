"use strict";

const languageKey = "thor-report-language";
let language = "zh";
try {
  if (localStorage.getItem(languageKey) === "en") language = "en";
} catch {
  // The file viewer and privacy modes can disable local storage.
}

function tr(zh, en) {
  return language === "en" ? en : zh;
}

function setBilingualText(element, zh, en) {
  element.dataset.zh = zh;
  element.dataset.en = en;
  element.textContent = tr(zh, en);
}

// Update only explicitly translated UI nodes. Input values, report IDs and raw
// configuration are data, and must remain intact when the locale changes.
function translateMarkup(root) {
  for (const el of root.querySelectorAll("[data-en]")) {
    el.dataset.zh ??= el.textContent;
    el.textContent = tr(el.dataset.zh, el.dataset.en);
  }
  for (const el of root.querySelectorAll("[data-en-label]")) {
    el.dataset.zhLabel ??= el.getAttribute("aria-label");
    el.setAttribute("aria-label", tr(el.dataset.zhLabel, el.dataset.enLabel));
  }
}

function applyLanguage() {
  document.documentElement.lang = tr("zh-CN", "en");
  translateMarkup(document);
  for (const button of document.querySelectorAll("[data-language]")) {
    button.setAttribute("aria-pressed", String(button.dataset.language === language));
  }
}

applyLanguage();
document.querySelector(".language-picker").addEventListener("click", event => {
  const button = event.target.closest("[data-language]");
  if (!button || button.dataset.language === language) return;
  language = button.dataset.language;
  try { localStorage.setItem(languageKey, language); } catch { /* Optional storage. */ }
  applyLanguage();
  document.dispatchEvent(new Event("report-language-change"));
});

class ReportError extends Error {
  constructor(zh, en) {
    super(zh);
    this.englishMessage = en;
  }
}
