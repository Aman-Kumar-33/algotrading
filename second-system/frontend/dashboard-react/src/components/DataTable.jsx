import { useMemo, useState } from "react";

// A sortable, pageable table. columns: [{ key, label, render?(row), sort?(row) -> comparable, align?, title? }]
export default function DataTable({ columns, rows, onRowClick, activeKey, rowKey = (r, i) => i, pageSize = 25, initialSort, empty = "nothing to show yet", className = "" }) {
  const [sort, setSort] = useState(initialSort || null);   // { key, dir }
  const [shown, setShown] = useState(pageSize);

  const sorted = useMemo(() => {
    if (!sort) return rows || [];
    const col = columns.find((c) => c.key === sort.key);
    if (!col) return rows || [];
    const val = (r) => (col.sort ? col.sort(r) : r[col.key]);
    return [...(rows || [])].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x == null && y == null) return 0;
      if (x == null) return 1;           // empty cells sink to the bottom whatever the direction
      if (y == null) return -1;
      const c = typeof x === "string" ? x.localeCompare(y) : x - y;
      return sort.dir === "asc" ? c : -c;
    });
  }, [rows, sort, columns]);

  if (!rows || !rows.length) return <p className="hint">{empty}</p>;
  const toggle = (key) => setSort((s) => (s && s.key === key ? { key, dir: s.dir === "desc" ? "asc" : "desc" } : { key, dir: "desc" }));
  return (
    <div className="table-wrap">
      <table className={className}>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} className={`sortable ${c.align === "right" ? "num" : ""}`} title={c.title} onClick={() => toggle(c.key)}>
                {c.label}{sort?.key === c.key ? (sort.dir === "desc" ? " \u25BE" : " \u25B4") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.slice(0, shown).map((r, i) => (
            <tr key={rowKey(r, i)} className={`${onRowClick ? "clickable" : ""} ${activeKey != null && rowKey(r, i) === activeKey ? "active-row" : ""}`}
                onClick={onRowClick ? () => onRowClick(r) : undefined}>
              {columns.map((c) => <td key={c.key} className={c.align === "right" ? "num" : ""}>{c.render ? c.render(r) : r[c.key]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {sorted.length > shown && (
        <button className="ghost" style={{ marginTop: 8 }} onClick={() => setShown((n) => n + pageSize * 2)}>
          show more ({sorted.length - shown} more)
        </button>
      )}
    </div>
  );
}
