import { fmtVal } from "@/lib/format";
import { modelSlug, readJson, shortTitle, type Results, type Schema } from "@/lib/data";
import { Extraction, type Row } from "@/components/extraction";

export const dynamic = "force-dynamic";
export const metadata = { title: "Extraction, Clinical RAG evals" };

export default async function ExtractionPage({ searchParams }: { searchParams: Promise<{ doc?: string; model?: string }> }) {
  const { doc, model } = await searchParams;
  const results = readJson<Results>("evals/results.json");
  const schema = readJson<Schema>("shared/schema.json");

  if (!results || !schema || Object.keys(results).length === 0) {
    return (
      <main className="blank">
        <h1>No extraction results yet</h1>
        <p>Run <code>python -m harness.cli eval --all-models</code>, then <code>node web/scripts/sync-snapshot.mjs</code>.</p>
      </main>
    );
  }

  const models = Object.keys(results).sort((a, b) => results[b].aggregates.f1 - results[a].aggregates.f1);
  const docs = schema.documents.map((d) => ({
    id: d.doc_id,
    name: shortTitle(d),
    rows: Object.entries(d.fields).map(([field, cfg]): Row => {
      const per = models.map((m) => results[m].per_document[d.doc_id]?.per_field[field]);
      return {
        field,
        about: cfg.description,
        gold: fmtVal(per.find(Boolean)?.gold),
        answers: per.map((r) => (r ? { ok: r.correct, f1: r.f1, value: fmtVal(r.predicted), reason: r.reason } : null)),
      };
    }),
  }));

  return (
    <Extraction
      models={models.map((m) => ({ id: m, slug: modelSlug(m), ...results[m].aggregates }))}
      docs={docs}
      initialDoc={docs.some((d) => d.id === doc) ? doc! : docs[0].id}
      initialModel={Math.max(0, models.findIndex((m) => modelSlug(m) === model))}
    />
  );
}
