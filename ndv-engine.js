/* NDV genotype engine: runs the exported Linear SVM (6-mer TF-IDF) entirely in the browser.
   Mirrors app.py / the notebook: tf = 1 + ln(count), x = tf * idf, L2-normalised,
   score_c = coef_c . x + intercept_c. */
(function (root) {
  const MAX_SEQUENCES = 500, MIN_LENGTH = 200, TYPICAL = [1500, 1800];
  const GAP_HIGH = 0.8, GAP_MEDIUM = 0.4;   // heuristic confidence thresholds

  function cleanSeq(raw) {
    return raw.replace(/[\s\d\-*.]/g, "").toUpperCase().replace(/U/g, "T");
  }

  function parseInput(text) {
    text = (text || "").trim();
    if (!text) return [];
    if (!text.includes(">")) return [["Sequence 1", text]];
    const records = []; let name = null, buf = [];
    for (let line of text.split(/\r?\n/)) {
      line = line.trim();
      if (line.startsWith(">")) {
        if (name !== null) records.push([name, buf.join("")]);
        name = line.slice(1).trim() || `Sequence ${records.length + 1}`; buf = [];
      } else if (name !== null) buf.push(line);
    }
    if (name !== null) records.push([name, buf.join("")]);
    return records;
  }

  function createEngine(model) {
    const K = model.k, nC = model.classes.length, V = model.vocab.length;
    const index = new Map(model.vocab.map((k, i) => [k, i]));
    const coef = model.coef.map(r => Float64Array.from(r));
    const idf = Float64Array.from(model.idf);

    function scoresFor(seq) {
      const counts = new Map(); let total = 0, known = 0;
      for (let i = 0; i + K <= seq.length; i++) {
        total++;
        const j = index.get(seq.substr(i, K));
        if (j !== undefined) { known++; counts.set(j, (counts.get(j) || 0) + 1); }
      }
      const idx = [], val = []; let norm = 0;
      for (const [j, c] of counts) { const v = (1 + Math.log(c)) * idf[j]; idx.push(j); val.push(v); norm += v * v; }
      norm = Math.sqrt(norm) || 1;
      const s = new Array(nC);
      for (let c = 0; c < nC; c++) {
        let acc = model.intercept[c];
        for (let t = 0; t < idx.length; t++) acc += coef[c][idx[t]] * val[t] / norm;
        s[c] = acc;
      }
      return { scores: s, coverage: total ? known / total : 0 };
    }

    function level(gap, cov) {
      if (cov < 0.5) return "unreliable";
      if (gap >= GAP_HIGH && cov >= 0.8) return "high";
      if (gap >= GAP_MEDIUM) return "medium";
      return "low";
    }

    function predictRecords(records) {
      return records.map(([name, raw]) => {
        const seq = cleanSeq(raw);
        const item = { name, length: seq.length, warnings: [] };
        let nonACGT = 0, acgtn = 0;
        for (const ch of seq) { if (!"ACGT".includes(ch)) nonACGT++; if ("ACGTN".includes(ch)) acgtn++; }
        if (!seq.length) { item.error = "The sequence is empty."; return item; }
        if (acgtn / seq.length < 0.8) {
          item.error = "This looks like an amino-acid (protein) sequence. The model reads the nucleotide sequence of the F gene (A, C, G, T). Paste the DNA/cDNA sequence instead.";
          return item;
        }
        if (seq.length < MIN_LENGTH) {
          item.error = `Only ${seq.length} nucleotides. Paste at least ${MIN_LENGTH}; the full F gene (about 1,662 nt) gives the most reliable result.`;
          return item;
        }
        if (nonACGT / seq.length > 0.05)
          item.warnings.push(`${Math.round(nonACGT / seq.length * 100)}% of bases are ambiguous (N, R, Y ...). Training sequences had at most 5%, so treat this result with care.`);
        if (seq.length < TYPICAL[0] || seq.length > TYPICAL[1])
          item.warnings.push(`Length is ${seq.length} nt; a full F gene is usually 1,500 to 1,800 nt. Partial sequences can still work but are less certain.`);

        const { scores, coverage } = scoresFor(seq);
        const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
        const top = order[0], second = order[1], gap = scores[top] - scores[second];
        const [cls, genotype] = [model.classes[top].split("_")[0], model.classes[top].split("_").slice(1).join("_")];
        if (coverage < 0.5)
          item.warnings.push(`Only ${Math.round(coverage * 100)}% of this sequence's 6-mers occur in the training data. It may not be an NDV F gene, so the genotype call is not reliable.`);
        Object.assign(item, {
          label: model.classes[top], class: cls, genotype,
          second_label: model.classes[second], gap: +gap.toFixed(3),
          coverage: +coverage.toFixed(3), confidence: level(gap, coverage),
          scores: order.map(i => ({ label: model.classes[i], score: +scores[i].toFixed(3) })),
        });
        return item;
      });
    }
    return { predictRecords, nGenotypes: nC, nKmers: V };
  }

  const api = { createEngine, parseInput, cleanSeq, MAX_SEQUENCES };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.NDV = api;
})(typeof window !== "undefined" ? window : globalThis);
