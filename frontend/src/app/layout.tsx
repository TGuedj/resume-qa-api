import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Research Landscape Mapper",
  description: "AI agent that maps an entire ML research field from a single search",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-gray-950 text-gray-100 min-h-screen">{children}</body>
    </html>
  );
}
