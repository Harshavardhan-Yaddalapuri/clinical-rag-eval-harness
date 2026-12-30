/** Show any extracted value as plain text. */
export function fmtVal(v: unknown): string {
  if (v === null || v === undefined) return "Not given";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (Array.isArray(v)) return v.length === 0 ? "None" : v.map((x) => fmtVal(x)).join("\n\n");
  if (typeof v === "object") return Object.values(v).map(fmtVal).join(", ");
  return String(v);
}
