"use strict";

// The code index has no browser dependencies. The same functions validate every
// generated lesson, file and symbol before an offline guide can be marked current.
function createIndex({ files, guides, tours }) {
  const baseName = (path) => path.split("/").pop();
  const fileURL = (path, line = 0) => "#file/" + path + (line ? "@" + line : "");
  const tourURL = (tour, index) => "#tour/" + tour + "/" + index;
  const guideURL = (path, section = "") => "#guide/" + path + (section ? "@" + section : "");

  // Validate all fragments against the local index before constructing links.
  function resolvePage(hash) {
    const route = hash.slice(1);
    const [, type, value] = /^(file|guide|tour)\/(.+)$/.exec(route) || [];
    if (type === "guide") {
      const [path, section = ""] = value.split("@");
      if (Object.hasOwn(guides, path)) return { type, path, section };
    }
    if (type === "file") {
      const [path, first] = value.split("@");
      if (Object.hasOwn(files, path)) {
        const symbol = files[path].symbols.find((item) => item[1] === Number(first));
        return { type, path, symbol };
      }
    }
    const [, tourText, stepText] = /^tour\/(\d+)\/(\d+)$/.exec(route) || [];
    const tour = Number(tourText) || 0;
    const step = Number(stepText) || 0;
    if (!tours[tour]?.stops[step]) return tourPage(0, 0);
    return tourPage(tour, step);
  }

  function tourPage(tour, step) {
    const stop = tours[tour].stops[step];
    const symbol = files[stop.file].symbols.find((item) => item[0] === stop.symbol);
    return { type: "tour", path: stop.file, symbol, tour, step };
  }

  const choices = [];
  for (const [path, entry] of Object.entries(files)) {
    choices.push({ title: baseName(path), path, href: fileURL(path) });
    for (const [title, line] of entry.symbols) {
      choices.push({ title, path, href: fileURL(path, line) });
    }
  }
  for (const [path, guide] of Object.entries(guides)) {
    choices.push({ title: guide.title, path, href: guideURL(path) });
  }

  function findMatches(term) {
    const rank = (item) => {
      const name = item.title.toLowerCase();
      if (name === term) return 0;
      if (name.startsWith(term)) return 1;
      if (name.includes(term)) return 2;
      return 3;
    };
    return choices.filter((item) => (item.title + " " + item.path).toLowerCase().includes(term))
      .sort((left, right) => rank(left) - rank(right)).slice(0, 60);
  }

  return { baseName, fileURL, tourURL, guideURL, resolvePage, findMatches };
}

if (typeof module !== "undefined" && module.exports) module.exports = createIndex;
