import { readJson, readText, shortTitle, type AnswerKeyCheck, type RetrievalEval, type RetrievalQuery, type Schema } from "@/lib/data";
import { markProtocol } from "@/lib/protocol";
import { Workbench, type Question } from "@/components/workbench";

export const dynamic = "force-dynamic";

const METHODS: Record<string, string> = { bm25: "Keyword", dense: "Meaning", hybrid: "Both" };

export default async function SearchPage({ searchParams }: { searchParams: Promise<{ q?: string }> }) {
  const { q } = await searchParams;
  const retrieval = readJson<RetrievalEval>("evals/retrieval.json");
  const schema = readJson<Schema>("shared/schema.json");
  const key = readJson<AnswerKeyCheck>("evals/answer_key_check.json");

  if (!retrieval || !schema || retrieval.strategies.length === 0) {
    return (
      <main className="blank">
        <h1>No search results yet</h1>
        <p>Run <code>python -m harness.cli retrieval-eval</code>, then <code>node web/scripts/sync-snapshot.mjs</code>.</p>
      </main>
    );
  }

  const trials = schema.documents.map((doc) => ({
    id: doc.doc_id, name: shortTitle(doc), area: doc.disease_area, nct: doc.nct_id, url: doc.source_url, title: doc.title,
  }));
  const questions: Question[] = trials.flatMap((trial) => {
    const md = readText(`data/golden/${trial.id}/source.md`) ?? "";
    return (readJson<RetrievalQuery[]>(`data/golden/${trial.id}/retrieval.json`) ?? []).map((query) => {
      const can = key?.queries[query.id] ?? query.expected_spans.map(() => true);
      return {
        id: query.id,
        trial: trial.id,
        text: query.question,
        why: query.rationale,
        scorable: can.some(Boolean),
        ranks: retrieval.strategies.map((s) => s.per_query.find((p) => p.query_id === query.id)?.matched_ranks ?? []),
        ...markProtocol(md, query.expected_spans, can),
      };
    });
  });

  return (
    <Workbench
      k={retrieval.config.k}
      methods={retrieval.strategies.map((s) => ({ id: s.name, name: METHODS[s.name] ?? s.name, ...s.metrics }))}
      trials={trials}
      questions={questions}
      initial={questions.some((x) => x.id === q) ? q! : questions[0].id}
    />
  );
}
