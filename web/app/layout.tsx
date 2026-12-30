import type { Metadata } from "next";
import "@fontsource-variable/instrument-sans/wght.css";
import "./globals.css";
import { Nav } from "@/components/nav";

export const metadata: Metadata = {
  title: "Clinical RAG evals",
  description: "Did the search find the answer in the trial? 15 questions, 3 real protocols, 3 search methods.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Nav />
        {children}
      </body>
    </html>
  );
}
