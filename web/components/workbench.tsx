"use client";
import { useEffect, useRef, useState } from "react";
import type { Block, Passage } from "@/lib/protocol";

export interface Question {
  id: string; trial: string; text: string; why: string; scorable: boolean;
  ranks: number[][]; blocks: Block[]; passages: Passage[];
}
interface Method { id: string; name: string; hit_at_k: number; recall_at_k: number; mrr: number; n_queries: number }
interface Trial { id: string; name: string; area: string; nct: string; url: string; title: string }

function outcome(q: Question, m: number): "found" | "missed" | "unscored" {
  if (q.ranks[m].length > 0) return "found";
  return q.scorable ? "missed" : "unscored";
}

export function Workbench({ k, methods, trials, questions, initial }: {
  k: number; methods: Method[]; trials: Trial[]; questions: Question[]; initial: string;
}) {
  const [id, setId] = useState(initial);
  const [open, setOpen] = useState(false); // phones: list first, then the protocol
  const paper = useRef<HTMLDivElement>(null);
  const q = questions.find((x) => x.id === id)!;
  const trial = trials.find((t) => t.id === q.trial)!;
  const scorable = questions.filter((x) => x.scorable).length;
  const found = methods.map((_, m) => questions.filter((x) => outcome(x, m) === "found").length);
  const best = found.indexOf(Math.max(...found));

  const go = (n: number, smooth = true) => {
    const box = paper.current;
    const el = box?.querySelector<HTMLElement>(`[data-mark="${n}"]`);
    if (!box || !el) return;
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const top = el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - box.clientHeight / 3;
    box.scrollTo({ top, behavior: smooth && !calm ? "smooth" : "auto" });
  };

  useEffect(() => {
    history.replaceState(null, "", `?q=${id}`);
    const first = q.passages.find((p) => p.located);
    if (first) go(first.n, false);
  }, [id, open]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <main className="bench" data-open={open}>
      <section className="questions" aria-label="Questions">
        <div className="finding">
          <h1>{methods[best].name} search found a key passage for {found[best]} of {scorable} questions.</h1>
          <p>
            Each question has known passages in a real trial protocol. A method scores when one of them is in its top {k} results.
            {scorable < questions.length && ` The other ${questions.length - scorable} questions can’t be scored yet, because the answer key doesn’t match the protocol’s wording or headings.`}
          </p>
        </div>
        <table>
          <thead>
            <tr>
              <th scope="col">Question</th>
              {methods.map((m) => (
                <th scope="col" key={m.id} title={`${m.id}. Recall@${k} ${m.recall_at_k.toFixed(2)}, MRR ${m.mrr.toFixed(2)}, over all ${m.n_queries} questions`}>{m.name}</th>
              ))}
            </tr>
          </thead>
          {trials.map((t) => (
            <tbody key={t.id}>
              <tr className="trial"><th scope="rowgroup" colSpan={methods.length + 1}>{t.name}</th></tr>
              {questions.filter((x) => x.trial === t.id).map((x) => (
                <tr key={x.id} data-on={x.id === id}>
                  <th scope="row">
                    <button aria-pressed={x.id === id} onClick={() => { setId(x.id); setOpen(true); }}>{x.text}</button>
                  </th>
                  {methods.map((m, i) => {
                    const o = outcome(x, i);
                    return (
                      <td key={m.id}>
                        <span className={`mark ${o}`}>
                          {o === "found" ? <><span className="sr">Found at rank </span>{Math.min(...x.ranks[i])}</> : <span className="sr">{o === "missed" ? "Missed" : "Can’t be scored"}</span>}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          ))}
          <tfoot>
            <tr>
              <th scope="row">Found, of {scorable} scorable</th>
              {found.map((n, i) => <td key={methods[i].id}>{n}</td>)}
            </tr>
          </tfoot>
        </table>
        <ul className="legend">
          <li><span className="mark found">1</span>Found, with its rank</li>
          <li><span className="mark missed" />Missed</li>
          <li><span className="mark unscored" />Can’t be scored</li>
        </ul>
        <p className="raw"><a href="/api/retrieval">Raw scores (JSON)</a></p>
      </section>

      <section className="protocol" aria-label="Protocol">
        <div className="ask">
          <button className="back" onClick={() => setOpen(false)}>All questions</button>
          <h2>{q.text}</h2>
          <p className="note">{q.why}</p>
          <ol className="passages">
            {q.passages.map((p) => (
              <li key={p.n}>
                <button onClick={() => go(p.n)} disabled={!p.located}>
                  <b>{p.n}</b>{p.section.split(" > ").at(-1)}
                  {!p.matchable && <i>can’t be matched</i>}
                </button>
              </li>
            ))}
          </ol>
        </div>
        <div className="paper" ref={paper} tabIndex={0} aria-label={`${trial.title}, full protocol`}>
          <article key={id}>
            <p className="source">{trial.title} <a href={trial.url} target="_blank" rel="noreferrer">{trial.nct}</a></p>
            {q.blocks.map((b, i) => {
              const Tag = b.kind === "h2" ? "h3" : b.kind === "h3" ? "h4" : "p";
              return (
                <Tag key={i} className={b.kind === "li" ? `li d${b.depth}` : undefined}>
                  {b.segments.map((s, j) => {
                    const body = s.bold ? <strong>{s.text}</strong> : s.text;
                    if (!s.mark) return <span key={j}>{body}</span>;
                    const lead = b.segments[j - 1]?.mark !== s.mark;
                    return <mark key={j} data-mark={lead ? s.mark : undefined}>{lead && <b>{s.mark}</b>}{body}</mark>;
                  })}
                </Tag>
              );
            })}
          </article>
        </div>
      </section>
    </main>
  );
}
