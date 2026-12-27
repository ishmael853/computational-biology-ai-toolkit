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
    extractFunction("renderGenomeComposition", "renderGenomeComparison"),
    extractFunction("renderGenomeComparison", "renderGenomeAlignments"),
    extractFunction("renderGenomeAlignments", "renderGenomeAnalysis"),
].join("\n");

const context = vm.createContext({});
vm.runInContext(functions, context);

const renderChart = context.renderGcWindowChart;
const renderComposition = context.renderGenomeComposition;
const renderComparison = context.renderGenomeComparison;
const renderAlignments = context.renderGenomeAlignments;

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



const comparison = renderComparison({
    sequence_count: 3,
    total_length: 16,
    length_range: { minimum: 4, maximum: 8, mean: 5.33 },
    GC_content: { minimum: 0, maximum: 100, mean: 50 },
    sequences: [
        {
            sequence_id: "genome-a",
            length: 4,
            GC_content: 50,
            GC_content_delta: 0,
            GC_skew: 0,
            AT_skew: 0,
        },
        {
            sequence_id: "genome-b",
            length: 8,
            GC_content: 100,
            GC_content_delta: 50,
            GC_skew: 0.2,
            AT_skew: -0.2,
        },
        {
            sequence_id: "genome-c",
            length: 4,
            GC_content: 0,
            GC_content_delta: -50,
            GC_skew: null,
            AT_skew: null,
        },
    ],
});

assert.match(comparison, /Comparative genome analysis/);
assert.match(comparison, /Genomes compared/);
assert.match(comparison, /Total sequence length/);
assert.match(comparison, /Mean GC content/);
assert.match(comparison, /GC-content comparison/);
assert.match(comparison, /genome-a/);
assert.match(comparison, /genome-b/);
assert.match(comparison, /genome-c/);
assert.match(comparison, /width: 50%/);
assert.match(comparison, /width: 100%/);
assert.match(comparison, /width: 0%/);
assert.match(comparison, /GC delta/);
assert.match(comparison, /N\/A/);

const emptyComparison = renderComparison({ sequences: [] });
assert.match(emptyComparison, /No comparative genome data available/);

const invalidComparison = renderComparison({
    sequences: [
        { sequence_id: "invalid", GC_content: "not-a-number" },
        { sequence_id: "out-of-range", GC_content: 120 },
    ],
});
assert.match(invalidComparison, /No valid GC-content values to chart/);

const escapedComparison = renderComparison({
    sequence_count: 1,
    total_length: 4,
    length_range: { mean: 4 },
    GC_content: { mean: 50, minimum: 50, maximum: 50 },
    sequences: [
        {
            sequence_id: "<script>alert(1)</script>",
            length: 4,
            GC_content: 50,
            GC_content_delta: 0,
            GC_skew: 0,
            AT_skew: 0,
        },
    ],
});
assert.doesNotMatch(escapedComparison, /<script>/);
assert.match(escapedComparison, /&lt;script&gt;/);

const alignments = renderAlignments({
    mode: "global",
    pair_count: 1,
    pairs: [
        {
            sequence1_id: "genome-a",
            sequence2_id: "genome-b",
            aligned_sequence1: "AC-GT",
            aligned_sequence2: "ACTGT",
            percent_identity: 75,
            conserved_position_count: 3,
            variable_position_count: 1,
            gap_position_count: 1,
            conserved_positions: [1, 2, 5],
            variable_positions: [4],
            gap_positions: [3],
        },
    ],
});

assert.match(alignments, /Pairwise sequence alignment/);
assert.match(alignments, /global alignment/);
assert.match(alignments, /1 sequence pairs/);
assert.match(alignments, /75%/);
assert.match(alignments, /Conserved columns/);
assert.match(alignments, /Gap-containing columns/);
assert.match(alignments, /AC-GT/);
assert.match(alignments, /ACTGT/);
assert.match(alignments, /1, 2, 5/);
assert.match(alignments, /Positions are 1-based alignment-column coordinates/);

const emptyAlignments = renderAlignments({
    mode: "global",
    pair_count: 0,
    pairs: [],
});

assert.match(emptyAlignments, /No pairwise alignments available/);

const escapedAlignments = renderAlignments({
    mode: "local",
    pair_count: 1,
    pairs: [
        {
            sequence1_id: "<script>alert(1)</script>",
            sequence2_id: "genome-b",
            aligned_sequence1: "ACGT",
            aligned_sequence2: "ACGT",
            percent_identity: 100,
            conserved_position_count: 4,
            variable_position_count: 0,
            gap_position_count: 0,
            conserved_positions: [1, 2, 3, 4],
            variable_positions: [],
            gap_positions: [],
        },
    ],
});

assert.doesNotMatch(escapedAlignments, /<script>/);
assert.match(escapedAlignments, /&lt;script&gt;/);

process.stdout.write("Genome dashboard rendering tests passed.\n");
