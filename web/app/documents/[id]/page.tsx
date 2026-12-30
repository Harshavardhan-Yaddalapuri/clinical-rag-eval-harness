import { notFound, redirect } from "next/navigation";
import { modelSlug, readJson, type Results, type Schema } from "@/lib/data";

export const dynamic = "force-dynamic";

/** Old links pointed here for both trials and models. Send each to its new home. */
export default async function DocumentPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const schema = readJson<Schema>("shared/schema.json");
  if (schema?.documents.some((d) => d.doc_id === id)) redirect(`/?q=${id}-r1`);
  const results = readJson<Results>("evals/results.json") ?? {};
  const slug = modelSlug(decodeURIComponent(id));
  if (Object.keys(results).some((m) => modelSlug(m) === slug)) redirect(`/extraction?model=${slug}`);
  notFound();
}
