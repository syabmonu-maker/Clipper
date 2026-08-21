import "./globals.css";

export const metadata = {
  title: "AI Clipper",
  description: "Turn long videos into short-form clips",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-zinc-950 text-zinc-100 antialiased">
        {children}
      </body>
    </html>
  );
}
