import type { Metadata, Viewport } from "next";
import "./globals.css";

const title = "Fashion Imagine: try the look before it becomes yours";
const description =
  "Add a photo of a person and a photo of a garment. An AI model puts the two together in one picture.";

export const metadata: Metadata = {
  metadataBase: new URL("https://fashion.nareshsilla.com"),
  title,
  description,
  alternates: { canonical: "/" },
  openGraph: { title, description, url: "/", siteName: "Fashion Imagine", type: "website" },
  twitter: { card: "summary_large_image" },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3f4f2" },
    { media: "(prefers-color-scheme: dark)", color: "#141312" },
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
