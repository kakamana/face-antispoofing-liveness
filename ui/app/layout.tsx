import "./globals.css";

export const metadata = {
  title: "Face Anti-Spoofing & Liveness",
  description: "Tell a real face from a print, screen, or mask attack",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
