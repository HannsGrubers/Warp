"use strict";

// Unit tests for the source index, independent of the HTML and the browser.
const assert = require("node:assert/strict");
const data = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const createIndex = require("./routes");
const index = createIndex(data);

for (const [path, file] of Object.entries(data.files)) {
  const route = index.resolvePage(index.fileURL(path));
  assert.equal(route.type, "file");
  assert.equal(route.path, path);
  for (const [name, start, end] of file.symbols) {
    const target = index.resolvePage(index.fileURL(path, start));
    assert.equal(target.symbol[0], name, path);
    assert.ok(start >= 1 && start <= end && end <= file.count);
  }
}

for (const path of Object.keys(data.guides)) {
  const route = index.resolvePage(index.guideURL(path));
  assert.equal(route.type, "guide");
  assert.equal(route.path, path);
}

const section = index.resolvePage(index.guideURL("docs/Warpspeed.md", "auto-splat"));
assert.equal(section.section, "auto-splat");
assert.equal(section.path, "docs/Warpspeed.md");

data.tours.forEach((tour, tourIndex) => {
  tour.stops.forEach((stop, step) => {
    const route = index.resolvePage(index.tourURL(tourIndex, step));
    assert.equal(route.path, stop.file);
    assert.equal(route.symbol[0], stop.symbol);
  });
});

for (const fragment of ["", "#tour/99/7", "#file/__proto__", "#guide/wrong"]) {
  const fallback = index.resolvePage(fragment);
  assert.equal(fallback.symbol[0], "Learner.update");
}
for (const name of ["Learner.update", "Model.step", "depthCost", "PoseWorker.cs"]) {
  assert.equal(index.findMatches(name.toLowerCase())[0].title, name);
}
assert.equal(index.findMatches("no_such_module/absent").length, 0);
console.log("Verified source, symbol, document, tour, search and fallback routes.");
