"use strict";

// The file works under file://. Code highlighting and Markdown rendering happen
// at build time. Only the currently visible file or function enters the DOM.
const data = JSON.parse(document.querySelector("#data").textContent);
const { files, guides, tours } = data;
const { baseName, fileURL, tourURL, guideURL, resolvePage, findMatches } = createIndex(data);
const byId = (id) => document.getElementById(id);
const escapeText = (value) => String(value).replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const label = (n) => String(n).padStart(2, "0");
const main = byId("main");
const lesson = byId("lesson");
const source = byId("source");
const outline = byId("outline");
const palette = byId("palette");
const query = byId("query");
let page;
let tab = "tour";
let expanded = 0;
let fullFile = false;
let copyText = "";
let resultIndex = 0;

function link(href, title, selected = false) {
  const current = selected ? ' class="active" aria-current="page"' : "";
  return `<a href="${escapeText(href)}"${current}>${escapeText(title)}</a>`;
}

function tourMenu() {
  return tours.map((tour, index) => {
    const open = index === expanded;
    const button = `<button class="fold" data-tour="${index}" aria-expanded="${open}">${escapeText(tour.title)}</button>`;
    if (!open) return button;
    const stops = tour.stops.map((stop, number) => {
      const active = page.tour === index && page.step === number;
      const attrs = active ? ' class="active" aria-current="page"' : "";
      return `<a href="${tourURL(index, number)}"${attrs}>
        <span class="step">${label(number + 1)}</span>
        <span>${escapeText(stop.title)}</span></a>`;
    });
    return button + '<div class="toc">' + stops.join("") + "</div>";
  }).join("");
}

function filesMenu() {
  const groups = new Map();
  for (const name of Object.keys(files)) {
    const folder = name.includes("/") ? name.slice(0, name.lastIndexOf("/")) : "build";
    if (!groups.has(folder)) groups.set(folder, []);
    groups.get(folder).push(name);
  }
  return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([folder, paths]) => {
    const items = paths.map((path) => link(fileURL(path), baseName(path), path === page.path));
    return `<div class="group">${escapeText(folder)}</div>` + items.join("");
  }).join("");
}

function showTab(next, reveal = true) {
  tab = next;
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.classList.toggle("active", button.dataset.tab === tab);
    button.setAttribute("aria-pressed", String(button.dataset.tab === tab));
  }
  const menu = byId("chapters");
  if (tab === "tour") menu.innerHTML = tourMenu();
  if (tab === "file") menu.innerHTML = filesMenu();
  if (tab === "guide") {
    menu.innerHTML = Object.entries(guides).map(([path, entry]) =>
      link(guideURL(path), entry.title, page.path === path)).join("");
  }
  if (reveal) menu.querySelector("a.active")?.scrollIntoView({ block: "nearest" });
}

function showGuide() {
  source.hidden = true;
  byId("actions").hidden = true;
  lesson.innerHTML = `<article>${guides[page.path].html}</article>`;
  // Headings can be reached directly from the Markdown guides.
  const headings = [...lesson.querySelectorAll("h2, h3")];
  outline.innerHTML = "<h2>On this page</h2>";
  for (const heading of headings) {
    const item = document.createElement("a");
    const slug = heading.textContent.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    item.href = guideURL(page.path, slug);
    if (page.section && page.section === slug) heading.scrollIntoView({ block: "start" });
    item.className = "chapter";
    item.textContent = heading.textContent;
    item.onclick = (event) => {
      event.preventDefault();
      heading.scrollIntoView({ block: "start" });
    };
    outline.append(item);
  }
  byId("other").innerHTML = link(tourURL(0, 0), "Start the training walkthrough →");
}

function showIntroduction(entry) {
  if (page.type === "tour") {
    const tour = tours[page.tour];
    const stop = tour.stops[page.step];
    lesson.innerHTML = `
      <div class="kicker">${escapeText(tour.title)} &nbsp; / &nbsp; ${label(page.step+1)} of ${label(tour.stops.length)}</div>
      <h1>${escapeText(stop.title)}</h1>
      <p>${escapeText(stop.note)}</p>
      <div class="learn">${link(guideURL(tour.guide), "Read the guide ↗")}</div>`;

    const previous = page.step > 0
      ? link(tourURL(page.tour, page.step-1), "← Previous")
      : "<span></span>";
    const nextStop = tour.stops[page.step+1];
    const next = nextStop
      ? link(tourURL(page.tour, page.step+1), nextStop.title + " →")
      : link(guideURL(tour.guide), "Continue to the guide →");
    byId("other").innerHTML = `<div class="next">${previous}${next}</div>`;
    return;
  }
  const heading = page.symbol?.[0] || baseName(page.path);
  const summary = page.symbol?.[3] || entry.intro;
  lesson.innerHTML = `<div class="kicker">${entry.language}</div>
    <h1>${escapeText(heading)}</h1>${summary ? "<p>" + escapeText(summary) + "</p>" : ""}`;
  byId("other").innerHTML = "";
}

function showCode() {
  const entry = files[page.path];
  const focus = page.symbol;
  const cropped = focus && !fullFile;
  const first = cropped ? focus[1] : 1;
  const last = cropped ? focus[2] : entry.lines.length;
  source.hidden = false;
  byId("actions").hidden = false;
  byId("toggle").hidden = !focus;
  byId("toggle").textContent = cropped ? "Full file" : "Focus function";
  byId("copy").textContent = "Copy code";
  showIntroduction(entry);

  const rows = entry.lines.slice(first-1, last).map((line, index) => {
    const number = first + index;
    const chosen = fullFile && focus && number >= focus[1] && number <= focus[2];
    return `<div id="line-${number}" class="row${chosen ? " chosen" : ""}"><span class="numb">${number}</span><code>${line}</code></div>`;
  }).join("");
  const caption = focus ? focus[0] : baseName(page.path);
  source.innerHTML = `
    <div class="file-info"><strong>${escapeText(caption)}</strong>
      <span>${entry.language} &nbsp; · &nbsp; Lines ${first}–${last}</span>
    </div>
    <div id="code" tabindex="0" aria-label="Source code"><div class="lines">${rows}</div></div>`;
  copyText = [...source.querySelectorAll(".row code")].map((row) => row.textContent).join("\n") + "\n";

  outline.innerHTML = "<h2>In this file</h2>" + link(fileURL(page.path), baseName(page.path), !focus)
    + entry.symbols.map((symbol) => link(fileURL(page.path, symbol[1]), symbol[0], symbol === focus)).join("");
  outline.querySelector("a.active")?.scrollIntoView({ block: "nearest" });
  if (fullFile && focus) byId("line-" + focus[1]).scrollIntoView({ block: "start" });
}

function navigate() {
  page = resolvePage(location.hash);
  if (page.type === "tour") expanded = page.tour;
  fullFile = false;
  byId("nav").classList.remove("open");
  main.scrollTop = 0;
  const path = page.path.split("/");
  const name = path.pop();
  byId("breadcrumb").innerHTML = (path.length ? escapeText(path.join(" / ")) + " / " : "")
    + "<b>" + escapeText(name) + "</b>";
  document.title = (page.symbol?.[0] || name) + " · Read Warp";
  showTab(page.type);
  if (page.type === "guide") showGuide();
  else showCode();
}

function updateResults() {
  const term = query.value.trim().toLowerCase();
  const matches = findMatches(term);
  byId("hits").innerHTML = matches.map((item) =>
    `<a href="${escapeText(item.href)}">${escapeText(item.title)}<small>${escapeText(item.path)}</small></a>`
  ).join("") || "<p>No matching file or function.</p>";
  selectResult(0);
}

function selectResult(index) {
  const hits = byId("hits").querySelectorAll("a");
  resultIndex = Math.max(0, Math.min(hits.length-1, index));
  hits.forEach((hit, i) => hit.classList.toggle("current", i === resultIndex));
  hits[resultIndex]?.scrollIntoView({ block: "nearest" });
}

function openSearch() {
  if (!palette.open) palette.showModal();
  query.value = "";
  updateResults();
  query.focus();
}

byId("search").onclick = openSearch;
byId("cancel").onclick = () => palette.close();
byId("hits").onclick = (event) => {
  if (event.target.closest("a")) palette.close();
};
query.oninput = updateResults;
query.onkeydown = (event) => {
  if (event.key === "Enter") byId("hits").querySelector("a.current")?.click();
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    selectResult(resultIndex + (event.key === "ArrowDown" ? 1 : -1));
  }
};
byId("toggle").onclick = () => {
  fullFile = !fullFile;
  main.scrollTop = 0;
  showCode();
};
byId("copy").onclick = async () => {
  const button = byId("copy");
  try {
    await navigator.clipboard.writeText(copyText);
    button.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(byId("code"));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = "Press Ctrl+C";
  }
  setTimeout(() => { button.textContent = "Copy code"; }, 2000);
};
byId("nav").onclick = (event) => {
  const control = event.target.closest("button");
  if (control?.dataset.tab) showTab(control.dataset.tab);
  if (control?.dataset.tour !== undefined) {
    const selected = Number(control.dataset.tour);
    expanded = expanded === selected ? -1 : selected;
    showTab("tour", false);
  }
  if (event.target.closest("a")) byId("nav").classList.remove("open");
};
byId("menu").onclick = () => byId("nav").classList.toggle("open");
document.addEventListener("keydown", (event) => {
  if (((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k")
      || (!palette.open && event.key === "/")) {
    event.preventDefault();
    openSearch();
  } else if (!palette.open && event.key === "Escape") {
    byId("nav").classList.remove("open");
  }
});
const symbolCount = Object.values(files).reduce((sum, file) => sum + file.symbols.length, 0);
byId("inventory").textContent = `${Object.keys(files).length} files   ·   ${symbolCount} symbols   ·   Offline`;
window.addEventListener("hashchange", navigate);
navigate();
