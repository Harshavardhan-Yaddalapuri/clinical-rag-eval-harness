import fs from "fs";
import path from "path";

/**
 * Resolve the directory that holds the eval/data/schema artifacts.
 * These are committed as a snapshot under web/evals, web/data, web/shared,
 * so they live at process.cwd() in both dev and production (Vercel Root
 * Directory is web/). We keep a parent-dir fallback for the case where the
 * snapshot is absent and the artifacts live at the repo root instead.
 */
export function getRepoRoot(): string {
  const cwd = process.cwd();
  if (fs.existsSync(path.join(cwd, "evals")) || fs.existsSync(path.join(cwd, "shared"))) {
    return cwd;
  }
  if (path.basename(cwd) === "web") {
    return path.resolve(cwd, "..");
  }
  return cwd;
}

export function readJson<T>(relativePath: string): T | null {
  const root = getRepoRoot();
  const full = path.join(root, relativePath);
  try {
    const raw = fs.readFileSync(full, "utf-8");
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

export function readText(relativePath: string): string | null {
  const root = getRepoRoot();
  const full = path.join(root, relativePath);
  try {
    return fs.readFileSync(full, "utf-8");
  } catch {
    return null;
  }
}

export function listDir(relativePath: string): string[] {
  const root = getRepoRoot();
  const full = path.join(root, relativePath);
  try {
    return fs.readdirSync(full).sort();
  } catch {
    return [];
  }
}

// --- Types ---

export interface SummaryEntry {
  precision: number;
  recall: number;
  f1: number;
  n_documents: number;
}

export type Summary = Record<string, SummaryEntry>;

export interface FieldResult {
  correct: boolean;
  precision: number;
  recall: number;
  f1: number;
  reason: string;
  field: string;
  category: string;
  gold: unknown;
  predicted: unknown;
}

export interface DocAggregates {
  precision: number;
  recall: number;
  f1: number;
  n_fields: number;
}

export interface DocResult {
  doc_id: string;
  per_field: Record<string, FieldResult>;
  aggregates: DocAggregates;
}

export interface ModelAggregates {
  precision: number;
  recall: number;
  f1: number;
  n_documents: number;
}

export interface ModelResult {
  model: string;
  per_document: Record<string, DocResult>;
  aggregates: ModelAggregates;
}

export type Results = Record<string, ModelResult>;

export interface RetrievalConfig {
  k: number;
  docs: string[];
}

export interface PerQueryResult {
  hit: boolean;
  recall: number;
  mrr: number;
  matched_ranks: number[];
  n_expected: number;
  n_retrieved: number;
  query_id: string;
  question: string;
  strategy: string;
}

export interface StrategyMetrics {
  hit_at_k: number;
  recall_at_k: number;
  mrr: number;
  n_queries: number;
}

export interface StrategyResult {
  name: string;
  metrics: StrategyMetrics;
  per_doc: Record<string, StrategyMetrics>;
  per_query: PerQueryResult[];
}

export interface RetrievalEval {
  strategies: StrategyResult[];
  config: RetrievalConfig;
}

export interface SchemaDoc {
  doc_id: string;
  nct_id: string;
  title: string;
  disease_area: string;
  source_url: string;
  fields: Record<string, {
    type: string;
    description: string;
    valid_values?: string[];
    tolerance?: { abs: number; pct: number };
    item_type?: string;
    fields?: Record<string, string>;
  }>;
}

export interface Schema {
  version: string;
  description: string;
  documents: SchemaDoc[];
}

export interface RetrievalQuery {
  id: string;
  question: string;
  expected_spans: { section: string; quote: string }[];
  rationale: string;
}

export interface AnswerKeyCheck {
  spans_total: number;
  spans_matchable: number;
  queries_total: number;
  queries_matchable: number;
  queries: Record<string, boolean[]>;
}

/** Short names people recognise, for the three golden trials. */
export function shortTitle(doc: SchemaDoc): string {
  return { actt1: "ACTT-1, remdesivir", area3: "DAPA-CKD, dapagliflozin", onc1: "CheckMate 017, nivolumab" }[doc.doc_id] ?? doc.title;
}

/** Model keys contain ":" or "/", which read badly in a URL. */
export function modelSlug(model: string): string {
  return model.replace(/[:/]/g, "-");
}
