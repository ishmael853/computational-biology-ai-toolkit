"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(
    "src/bio_toolkit/web/app.js",
    "utf8"
);

function extractFunction(name, nextFunction) {
    const start = source.indexOf(`function ${name}(`);
    assert.notEqual(start, -1, `${name} must exist`);

    const end = nextFunction
        ? source.indexOf(`function ${nextFunction}(`, start)
        : source.indexOf("\nfunction ", start + 1);

    assert.notEqual(end, -1, `Could not locate end of ${name}`);

    return source.slice(start, end);
}

const functions = [
    extractFunction("escapeHtml"),
    extractFunction("renderGcWindowChart", "renderGenomeComposition"),
    extractFunction("renderGenomeComposition", "renderGenomeAnalysis"),
].join("\n");

const context = vm.createContext({});
vm.runInContext(functions, context);

const renderChart = context.renderGcWindowChart;
const renderComposition = context.renderGenomeComposition;

const chart = renderChart([
    { start: 1, end: 100, length: 100, GC_content: 40 },
    { start: 51, end: 150, length: 100, GC_content: 55 },
    { start: 101, end: 200, length: 100, GC_content: 65 },
]);

assert.match(chart, /<svg/);
assert.match(chart, /polyline/);
assert.match(chart, /40\.00% GC/);
assert.match(chart, /55\.00% GC/);
assert.match(chart, /65\.00% GC/);
assert.match(chart, /Sequence position \(bases\)/);

const emptyChart = renderChart([]);
assert.match(emptyChart, /No valid GC-window values/);

const invalidChart = renderChart([
    { start: 1, end: 100, GC_content: null },
    { start: 101, end: 200, GC_content: "invalid" },
]);
assert.match(invalidChart, /No valid GC-window values/);

const invalidBoundaryChart = renderChart([
    { start: 1, end: null, GC_content: 40 },
    { start: 101, end: "invalid", GC_content: 55 },
    { start: 201, end: 150, GC_content: 65 },
]);
assert.match(invalidBoundaryChart, /No valid GC-window values/);

const composition = renderComposition({
    GC_content: 50,
    AT_content: 50,
    nucleotide_frequencies: {
        A: 25,
        T: 25,
        G: 25,
        C: 25,
    },
});

assert.match(composition, /Base composition/);
assert.match(composition, /Nucleotide frequencies/);
assert.match(composition, /GC content/);
assert.match(composition, /AT content/);
assert.match(composition, /base-a/);
assert.match(composition, /base-t/);
assert.match(composition, /base-g/);
assert.match(composition, /base-c/);
assert.match(composition, /width: 50%/);

const ambiguousComposition = renderComposition({
    GC_content: 25,
    AT_content: 75,
    nucleotide_frequencies: {
        A: 37.5,
        T: 37.5,
        G: 12.5,
        C: 12.5,
    },
});

assert.match(ambiguousComposition, /37\.50%/);
assert.match(ambiguousComposition, /12\.50%/);

const missingComposition = renderComposition({
    GC_content: null,
    AT_content: undefined,
    nucleotide_frequencies: {},
});

assert.match(missingComposition, /N\/A/);

const escapedComposition = context.escapeHtml("<script>alert(1)</script>");
assert.doesNotMatch(escapedComposition, /<script>/);
assert.match(escapedComposition, /&lt;script&gt;/);

process.stdout.write("Genome dashboard rendering tests passed.\n");
