const TEXT = {
  en: {
    drop: "Drop a photo of a vehicle",
    choose: "or click to choose one, up to 12 MB",
    results: "Plates",
    idle: "Results appear here.",
    working: "Reading the photo…",
    none: "No readable plate found. Try a closer or sharper photo.",
    done: (count, ms) => `${count} ${count === 1 ? "plate" : "plates"} read in ${ms} ms`,
    hidden: "The plates in this photo are now unreadable.",
    hide: "Hide the plates",
    save: "Download",
    again: "Try another photo",
    privacy: "Photos are processed in memory and never saved.",
    api: "API reference",
    confidence: (value) => `${value}% confidence`,
    valid: "matches the country's format",
    invalid: "does not match the country's format",
    tooLarge: "This photo is too large. The limit is 12 MB and 40 megapixels.",
    unsupported: "This file could not be opened. Use a JPEG, PNG or WebP photo.",
    failed: "The server could not be reached. Check that it is running and try again.",
  },
  tr: {
    drop: "Bir araç fotoğrafı bırakın",
    choose: "ya da seçmek için tıklayın, en fazla 12 MB",
    results: "Plakalar",
    idle: "Sonuçlar burada görünür.",
    working: "Fotoğraf okunuyor…",
    none: "Okunabilir plaka bulunamadı. Daha yakın veya net bir fotoğraf deneyin.",
    done: (count, ms) => `${count} plaka ${ms} ms içinde okundu`,
    hidden: "Bu fotoğraftaki plakalar artık okunamaz.",
    hide: "Plakaları gizle",
    save: "İndir",
    again: "Başka fotoğraf dene",
    privacy: "Fotoğraflar bellekte işlenir, hiçbir zaman kaydedilmez.",
    api: "API belgesi",
    confidence: (value) => `%${value} güven`,
    valid: "ülke biçimine uyuyor",
    invalid: "ülke biçimine uymuyor",
    tooLarge: "Bu fotoğraf çok büyük. Sınır 12 MB ve 40 megapiksel.",
    unsupported: "Bu dosya açılamadı. JPEG, PNG veya WebP fotoğraf kullanın.",
    failed: "Sunucuya ulaşılamadı. Çalıştığını kontrol edip yeniden deneyin.",
  },
};

const $ = (id) => document.getElementById(id);
const state = { language: "en", file: null, url: null, result: null, status: ["idle"], request: 0 };

function setStatus(key, ...values) {
  state.status = [key, ...values];
  const text = TEXT[state.language][key];
  $("status").textContent = typeof text === "function" ? text(...values) : text;
  $("status").classList.toggle("error", ["tooLarge", "unsupported", "failed"].includes(key));
}

function setLanguage(language) {
  state.language = language;
  document.documentElement.lang = language;
  for (const node of document.querySelectorAll("[data-t]")) {
    if (node.id !== "status") node.textContent = TEXT[language][node.dataset.t];
  }
  const other = language === "en" ? "tr" : "en";
  $("language").textContent = other === "tr" ? "Türkçe" : "English";
  $("language").lang = other;
  setStatus(...state.status);
  if (state.result) renderPlates();
  try {
    localStorage.setItem("language", language);
  } catch {
    // Storage can be blocked. The choice then lasts until the page is closed.
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function renderPlates() {
  const words = TEXT[state.language];
  const { plates, width, height } = state.result;
  const items = plates
    .filter((plate) => plate.text)
    .map((plate) => {
      const item = element("li");
      const sign = element("div", "plate");
      if (plate.country) sign.append(element("span", "band", plate.country));
      sign.append(element("span", "number", plate.display));
      const notes = [words.confidence(Math.floor(plate.ocr_confidence * 100))];
      if (plate.valid !== null) notes.push(plate.valid ? words.valid : words.invalid);
      item.append(sign, element("p", "", notes.join(", ")));
      return item;
    });
  $("plates").replaceChildren(...items);
  $("marks").replaceChildren(
    ...plates.map((plate) => {
      const mark = element("div", plate.text ? "mark" : "mark unread");
      const [x1, y1, x2, y2] = plate.bbox;
      mark.style.left = `${(x1 / width) * 100}%`;
      mark.style.top = `${(y1 / height) * 100}%`;
      mark.style.width = `${((x2 - x1) / width) * 100}%`;
      mark.style.height = `${((y2 - y1) / height) * 100}%`;
      return mark;
    }),
  );
}

function showPhoto(blob) {
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = URL.createObjectURL(blob);
  $("photo").src = state.url;
}

async function send(path) {
  const body = new FormData();
  body.append("image", state.file);
  const response = await fetch(path, { method: "POST", body });
  if (response.ok) return response;
  const error = new Error(response.statusText);
  error.key = { 413: "tooLarge", 415: "unsupported" }[response.status] ?? "failed";
  throw error;
}

async function read(file) {
  const request = ++state.request;
  state.file = file;
  state.result = null;
  $("plates").replaceChildren();
  $("marks").replaceChildren();
  $("actions").hidden = true;
  $("hide").hidden = false;
  $("save").hidden = true;
  showPhoto(file);
  $("drop").hidden = true;
  $("view").hidden = false;
  setStatus("working");
  try {
    const result = await (await send("/v1/recognize")).json();
    if (request !== state.request) return;
    state.result = result;
    renderPlates();
    const count = result.plates.filter((plate) => plate.text).length;
    if (count) setStatus("done", count, Math.round(result.elapsed_ms));
    else setStatus("none");
    $("hide").hidden = result.plates.length === 0;
    $("actions").hidden = false;
  } catch (error) {
    if (request !== state.request) return;
    reset();
    setStatus(error.key ?? "failed");
  }
}

async function hidePlates() {
  const request = state.request;
  $("hide").disabled = true;
  try {
    const blob = await (await send("/v1/anonymize")).blob();
    if (request !== state.request) return;
    showPhoto(blob);
    $("save").href = state.url;
    $("save").hidden = false;
    $("hide").hidden = true;
    $("marks").replaceChildren();
    $("plates").replaceChildren();
    state.result = null;
    setStatus("hidden");
  } catch (error) {
    if (request === state.request) setStatus(error.key ?? "failed");
  } finally {
    $("hide").disabled = false;
  }
}

function reset() {
  state.request += 1;
  state.file = null;
  state.result = null;
  $("file").value = "";
  $("view").hidden = true;
  $("drop").hidden = false;
  $("actions").hidden = true;
  $("plates").replaceChildren();
  $("marks").replaceChildren();
  setStatus("idle");
}

$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) read(file);
});
$("hide").addEventListener("click", hidePlates);
$("again").addEventListener("click", reset);
$("language").addEventListener("click", () => setLanguage(state.language === "en" ? "tr" : "en"));

for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    const file = type === "drop" ? event.dataTransfer.files[0] : null;
    if (file) read(file);
  });
}
document.addEventListener("paste", (event) => {
  const file = [...event.clipboardData.files].find((item) => item.type.startsWith("image/"));
  if (file) read(file);
});

let saved = null;
try {
  saved = localStorage.getItem("language");
} catch {
  // Fall through to the browser language.
}
setLanguage(saved ?? (navigator.language.startsWith("tr") ? "tr" : "en"));
