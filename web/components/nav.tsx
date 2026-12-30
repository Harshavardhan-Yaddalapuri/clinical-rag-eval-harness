"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

export function Nav() {
  const path = usePathname();
  const tab = (href: string, label: string) => (
    <Link href={href} aria-current={path === href ? "page" : undefined}>{label}</Link>
  );
  return (
    <header className="bar">
      <Link href="/" className="name">Clinical RAG evals</Link>
      <nav aria-label="Main">
        {tab("/", "Search")}
        {tab("/extraction", "Extraction")}
      </nav>
      <a className="repo" href="https://github.com/Harshavardhan-Yaddalapuri/clinical-rag-eval-harness">Code on GitHub</a>
    </header>
  );
}
