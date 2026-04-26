"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type CheckResponse = {
  is_live: boolean;
  confidence: number;
  spoofing_type: "none" | "print" | "screen" | "mask";
  type_probabilities: Record<string, number>;
  decision_aid_disclaimer: string;
};

const TYPE_COLOURS: Record<string, string> = {
  none: "bg-emerald-100 text-emerald-800 border-emerald-300",
  print: "bg-amber-100 text-amber-800 border-amber-300",
  screen: "bg-sky-100 text-sky-800 border-sky-300",
  mask: "bg-rose-100 text-rose-800 border-rose-300",
};

export default function Home() {
  const [pred, setPred] = useState<CheckResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [imgPreview, setImgPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = reader.result as string;
      setImgPreview(dataUrl);
      setLoading(true);
      try {
        const res = await fetch(`${API}/check`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_b64: dataUrl }),
        });
        if (!res.ok) throw new Error(`API ${res.status}`);
        setPred(await res.json());
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  }

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">Face Anti-Spoofing & Liveness</h1>
      <p className="opacity-70 mb-6">
        Upload a face crop. The model returns a liveness verdict and, if spoofed,
        the most likely attack type (print / screen / mask).
      </p>

      <label className="inline-block rounded-xl px-4 py-2 bg-black text-white cursor-pointer">
        {loading ? "Scoring..." : "Upload face image"}
        <input
          type="file"
          accept="image/*"
          onChange={onUpload}
          className="hidden"
        />
      </label>

      {error && (
        <p className="mt-4 text-sm text-rose-600">Error: {error}</p>
      )}

      {imgPreview && (
        <div className="mt-6 grid grid-cols-2 gap-6 items-start">
          <div>
            <div className="text-xs uppercase opacity-60 mb-1">Input</div>
            <img
              src={imgPreview}
              alt="uploaded"
              className="rounded-2xl border w-full max-w-xs"
            />
          </div>

          {pred && (
            <div>
              <div className="text-xs uppercase opacity-60 mb-1">Verdict</div>
              <VerdictBadge live={pred.is_live} confidence={pred.confidence} />
              <div className="mt-4">
                <div className="text-xs uppercase opacity-60 mb-1">Spoof type</div>
                <span
                  className={`inline-block rounded-full border px-3 py-1 text-sm font-medium ${TYPE_COLOURS[pred.spoofing_type]}`}
                >
                  {pred.spoofing_type}
                </span>
              </div>
              <div className="mt-4">
                <div className="text-xs uppercase opacity-60 mb-1">Per-type probability</div>
                <ul className="space-y-1 text-sm">
                  {Object.entries(pred.type_probabilities).map(([k, v]) => (
                    <li key={k} className="flex items-center gap-2">
                      <span className="w-16 capitalize">{k}</span>
                      <div className="flex-1 h-2 bg-neutral-200 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-neutral-700"
                          style={{ width: `${(v * 100).toFixed(1)}%` }}
                        />
                      </div>
                      <span className="tabular-nums w-12 text-right">
                        {(v * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      )}

      {pred && (
        <p className="mt-8 text-xs opacity-60 italic">
          {pred.decision_aid_disclaimer}
        </p>
      )}
    </main>
  );
}

function VerdictBadge({ live, confidence }: { live: boolean; confidence: number }) {
  return (
    <div
      className={`rounded-2xl border-2 p-4 ${
        live
          ? "border-emerald-400 bg-emerald-50"
          : "border-rose-400 bg-rose-50"
      }`}
    >
      <div className="text-2xl font-semibold">
        {live ? "LIVE" : "SPOOF"}
      </div>
      <div className="text-sm opacity-70 mt-1">
        confidence {(confidence * 100).toFixed(1)}%
      </div>
    </div>
  );
}
