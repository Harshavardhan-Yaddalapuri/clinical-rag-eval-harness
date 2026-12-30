// Turns a protocol's markdown into plain blocks and marks the passages that
// answer a question. Runs on the server; the page only receives the result.

export interface Segment { text: string; bold?: boolean; mark?: number }
export interface Block {
  kind: "h2" | "h3" | "li" | "p";
  depth: number;
  segments: Segment[];
  /** Span numbers (1-based) that land in this block. */
  marks: number[];
}
export interface Passage { n: number; section: string; quote: string; matchable: boolean; located: boolean }

interface Raw { kind: Block["kind"]; depth: number; text: string; bold: [number, number][] }

function parse(md: string): Raw[] {
  const out: Raw[] = [];
  for (const line of md.split("\n")) {
    if (!line.trim() || /^# /.test(line)) continue;
    const h = /^(#{2,6})\s+(.*)$/.exec(line);
    if (h) { out.push({ kind: h[1].length === 2 ? "h2" : "h3", depth: 0, text: h[2], bold: [] }); continue; }
    const li = /^(\s*)(?:[-*]|(\d+\.))\s+(.*)$/.exec(line);
    const depth = li ? Math.min(2, Math.floor(li[1].length / 3)) : 0;
    const body = li ? (li[2] ? li[2] + " " : "") + li[3] : line.trim();
    let text = "";
    const bold: [number, number][] = [];
    body.split("**").forEach((part, i) => {
      if (i % 2) bold.push([text.length, text.length + part.length]);
      text += part;
    });
    out.push({ kind: li ? "li" : "p", depth, text, bold });
  }
  return out;
}

/** Lowercase letters and digits only, with a map back to source offsets. */
function squash(text: string): { s: string; at: number[] } {
  let s = "";
  const at: number[] = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i].toLowerCase();
    if (/[a-z0-9<>%=]/.test(c)) { s += c; at.push(i); }
  }
  return { s, at };
}

const words = (t: string): string[] => t.toLowerCase().match(/[a-z0-9]+/g) ?? [];

/** The key says "Eligibility Criteria > Exclusion"; prefer blocks under that heading. */
function sectionScore(path: string, wanted: string): number {
  const p = words(path);
  return words(wanted).filter((w) => p.includes(w) || p.includes(w + "s")).length;
}

export function markProtocol(
  md: string,
  spans: { section: string; quote: string }[],
  matchable: boolean[],
): { blocks: Block[]; passages: Passage[] } {
  const raw = parse(md);
  let h2 = "", h3 = "", list = "";
  const paths = raw.map((b) => {
    if (b.kind === "h2") { h2 = b.text; h3 = ""; list = ""; }
    if (b.kind === "h3") { h3 = b.text; list = ""; }
    if (/^(inclusion|exclusion) criteria/i.test(b.text)) list = b.text;
    return `${h2} ${h3} ${list}`;
  });
  const ranges: { from: number; to: number; n: number }[][] = raw.map(() => []);

  const passages = spans.map((span, i) => {
    const n = i + 1;
    let located = false;
    for (const part of span.quote.split("...").map((p) => p.trim()).filter(Boolean)) {
      const needle = squash(part).s;
      let best: { b: number; from: number; to: number; score: number } | null = null;
      raw.forEach((block, b) => {
        if (block.kind === "h2" || block.kind === "h3") return;
        const { s, at } = squash(block.text);
        const pos = s.indexOf(needle);
        if (pos < 0 || !needle) return;
        const score = 10 + sectionScore(paths[b], span.section);
        if (!best || score > best.score) best = { b, from: at[pos], to: at[pos + needle.length - 1] + 1, score };
      });
      if (!best) {
        // The key paraphrases: mark the closest whole line instead.
        const want = words(part);
        raw.forEach((block, b) => {
          if (block.kind === "h2" || block.kind === "h3") return;
          const have = new Set(words(block.text));
          const share = want.filter((w) => have.has(w)).length / want.length;
          if (share < 0.7) return;
          const score = share + sectionScore(paths[b], span.section) / 10;
          if (!best || score > best.score) best = { b, from: 0, to: block.text.length, score };
        });
      }
      const hit = best as { b: number; from: number; to: number } | null;
      if (hit) { ranges[hit.b].push({ from: hit.from, to: hit.to, n }); located = true; }
    }
    return { n, section: span.section, quote: span.quote, matchable: matchable[i] ?? true, located };
  });

  const blocks = raw.map((block, b): Block => {
    const cuts = new Set([0, block.text.length]);
    block.bold.forEach(([a, z]) => cuts.add(a).add(z));
    ranges[b].forEach((r) => cuts.add(r.from).add(r.to));
    const edges = [...cuts].sort((x, y) => x - y);
    const segments: Segment[] = [];
    for (let i = 0; i + 1 < edges.length; i++) {
      const [a, z] = [edges[i], edges[i + 1]];
      const mark = ranges[b].find((r) => r.from <= a && r.to >= z)?.n;
      segments.push({ text: block.text.slice(a, z), bold: block.bold.some(([x, y]) => x <= a && y >= z) || undefined, mark });
    }
    return { kind: block.kind, depth: block.depth, segments, marks: [...new Set(ranges[b].map((r) => r.n))] };
  });
  return { blocks, passages };
}
