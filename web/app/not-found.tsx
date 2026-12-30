import Link from "next/link";

export default function NotFound() {
  return (
    <main className="blank">
      <h1>That page isn’t here</h1>
      <p><Link href="/">See the 15 questions</Link></p>
    </main>
  );
}
