export async function api(path, opts) {
  const res = await fetch(path, opts && { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify(opts) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

export const fmt = (n, d = 0) => (n == null ? "-" : Number(n).toLocaleString("en-IN", { maximumFractionDigits: d }));
export const pct = (n) => (n == null ? "-" : `${(n * 100).toFixed(1)}%`);
export const cls = (n) => (n == null ? "" : n > 0 ? "pos" : n < 0 ? "neg" : "");
