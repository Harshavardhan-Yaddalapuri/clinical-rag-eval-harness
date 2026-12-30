"use client";
import { useEffect, useState } from "react";
import { fmtVal } from "@/lib/format";

export interface Answer { ok: boolean; f1: number; value: string; reason: string }
export interface Row { field: string; about: string; gold: string; answers: (Answer | null)[] }
interface Model { id: string; slug: string; precision: number; recall: number; f1: number }
interface Doc { id: string; name: string; rows: Row[] }
type Live =
  | { state: "idle" }
  | { state: "running" }
  | { state: "error"; message: string }
  | { state: "done"; model: string; doc: string; right: number; total: number; wrong: { field: string; gold: string; got: string }[] };

const label = (field: string) => { const t = field.replace(/_/g, " "); return t[0].toUpperCase() + t.slice(1); };

export function Extraction({ models, docs, initialDoc, initialModel }: {
  models: Model[]; docs: Doc[]; initialDoc: string; initialModel: number;
}) {
  const [docId, setDocId] = useState(initialDoc);
  const [model, setModel] = useState(initialModel);
  const [onlyWrong, setOnlyWrong] = useState(true);
  const [live, setLive] = useState<Live>({ state: "idle" });
  const doc = docs.find((d) => d.id === docId)!;
  const wrong = doc.rows.filter((r) => r.answers.some((a) => a && !a.ok));
  const rows = onlyWrong ? wrong : doc.rows;
  const [field, setField] = useState((wrong.find((r) => r.field !== "doc_id") ?? doc.rows[0]).field);
  const row = rows.find((r) => r.field === field) ?? rows[0] ?? doc.rows[0];
  const answer = row.answers[model];
  const total = docs.reduce((n, d) => n + d.rows.length, 0);
  const right = models.map((_, i) => docs.reduce((n, d) => n + d.rows.filter((r) => r.answers[i]?.ok).length, 0));

  const pick = (f: string, m = model) => {
    setField(f);
    setModel(m);
    // Stacked layout: bring the answers into view, or the tap looks like it did nothing.
    if (matchMedia("(max-width: 960px)").matches) {
      const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      document.getElementById("compare")?.scrollIntoView({ behavior: calm ? "auto" : "smooth" });
    }
  };

  useEffect(() => { history.replaceState(null, "", `?doc=${docId}&model=${models[model].slug}`); }, [docId, model, models]);

  async function run() {
    setLive({ state: "running" });
    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: models[model].id, doc_id: docId }),
      });
      const data = await res.json();
      if (!res.ok || !data.comparison) throw new Error(data.error ?? "The run returned nothing to compare.");
      const all = Object.entries(data.comparison as Record<string, { predicted: unknown; gold: unknown; match: boolean }>);
      const miss = all.filter(([, c]) => !c.match);
      setLive({
        state: "done", model: models[model].id, doc: doc.name, total: all.length, right: all.length - miss.length,
        wrong: miss.map(([f, c]) => ({ field: f, gold: fmtVal(c.gold), got: fmtVal(c.predicted) })),
      });
    } catch (err) {
      setLive({ state: "error", message: err instanceof Error ? err.message : "The run failed." });
    }
  }

  return (
    <main className="extract">
      <section className="fields" aria-label="Fields">
        <div className="finding">
          <h1>{models[0].id} got {right[0]} of {total} fields right, the best of {models.length} models.</h1>
          <p>Each model reads a protocol and fills in 30 fields. The score compares every field with a hand-checked answer.</p>
        </div>
        <div className="controls">
          <div className="seg" role="group" aria-label="Trial">
            {docs.map((d) => <button key={d.id} aria-pressed={d.id === docId} onClick={() => setDocId(d.id)}>{d.name}</button>)}
          </div>
          <label className="check"><input type="checkbox" checked={onlyWrong} onChange={(e) => setOnlyWrong(e.target.checked)} />Only fields with mistakes</label>
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th scope="col">Field</th>
                {models.map((m) => <th scope="col" key={m.id}>{m.id}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.field} data-on={r.field === row.field}>
                  <th scope="row"><button aria-pressed={r.field === row.field} onClick={() => pick(r.field)}>{label(r.field)}</button></th>
                  {r.answers.map((a, i) => (
                    <td key={models[i].id}>
                      <button className="cell" data-on={r.field === row.field && i === model} onClick={() => pick(r.field, i)}
                        aria-label={`${label(r.field)}, ${models[i].id}: ${a ? (a.ok ? "right" : "wrong") : "no result"}`}>
                        {a && <span className={`mark ${a.ok ? "found" : "missed"}`}>{a.ok && <Tick />}</span>}
                      </button>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <th scope="row">Right, of {doc.rows.length}</th>
                {models.map((m, i) => <td key={m.id}>{doc.rows.filter((r) => r.answers[i]?.ok).length}</td>)}
              </tr>
              <tr>
                <th scope="row">F1, all trials</th>
                {models.map((m) => <td key={m.id} title={`Precision ${m.precision.toFixed(3)}, recall ${m.recall.toFixed(3)}`}>{m.f1.toFixed(3)}</td>)}
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      <section id="compare" className="compare" aria-label="Compare answers">
        <div className="ask">
          <h2>{label(row.field)}</h2>
          <p className="note">{row.about}</p>
          <div className="seg" role="group" aria-label="Model">
            {models.map((m, i) => <button key={m.id} aria-pressed={i === model} onClick={() => setModel(i)}>{m.id}</button>)}
          </div>
        </div>
        <div className="pair">
          <div>
            <h3>Hand-checked answer</h3>
            <p className="value">{row.gold}</p>
          </div>
          <div>
            <h3>{models[model].id} {answer && (answer.ok ? "got it right" : answer.f1 > 0 ? `was partly right, F1 ${answer.f1.toFixed(2)}` : "got it wrong")}</h3>
            <p className="value" data-ok={answer?.ok}>{answer?.value ?? "No result"}</p>
            {answer?.reason && <p className="note">Judge: {answer.reason}</p>}
          </div>
        </div>
        <div className="live">
          <div>
            <h3>Run it live</h3>
            <p className="note">Sends {doc.name} to {models[model].id} and compares the reply, exact match only. It can take up to two minutes.</p>
          </div>
          <button className="go" onClick={run} disabled={live.state === "running"}>{live.state === "running" ? "Reading the protocol" : "Run extraction"}</button>
          <div aria-live="polite" className="result">
            {live.state === "error" && <p className="fail">Couldn’t finish the run. {live.message}</p>}
            {live.state === "done" && (
              <>
                <p><strong>{live.right} of {live.total} fields match</strong> for {live.model} on {live.doc}.</p>
                {live.wrong.length > 0 && (
                  <details><summary>See the {live.wrong.length} that differ</summary>
                    <dl>{live.wrong.map((w) => <div key={w.field}><dt>{label(w.field)}</dt><dd>{w.got}</dd><dd className="note">Expected: {w.gold}</dd></div>)}</dl>
                  </details>
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </main>
  );
}

function Tick() {
  return <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M2.5 6.4 5 8.8l4.5-5.4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}
