import {
  ResponsiveContainer, AreaChart, Area, LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  Cell, ReferenceLine, PieChart, Pie, ComposedChart,
} from "recharts";
import { fmt } from "../api.js";

// Recharts-based charts shared by the Strategy Vault and Stocks pages. One palette, validated against the dark surface: the
// categorical colours are used in this fixed order (one per system) and never cycled; green/red are reserved for profit/loss.
export const COLORS = {
  green: "#2ecc71", red: "#ff5c5c", accent: "#4f8cff", yellow: "#e8b339", purple: "#9085e9", muted: "#7d8694",
  grid: "#22262d", text: "#e8eaed", teal: "#38c5c5", orange: "#f08a3c",
};
export const SYSTEM_COLORS = [COLORS.accent, COLORS.yellow, COLORS.purple, COLORS.teal, COLORS.orange, "#d96fb4"];

const axisProps = { stroke: COLORS.muted, tick: { fill: COLORS.muted, fontSize: 11 }, tickLine: false, axisLine: { stroke: COLORS.grid } };
const tooltipStyle = {
  contentStyle: { background: "#15181d", border: `1px solid ${COLORS.grid}`, borderRadius: 4, fontSize: 12, color: COLORS.text },
  labelStyle: { color: COLORS.muted }, itemStyle: { color: COLORS.text }, cursor: { fill: "#ffffff0d" },
};
const money = (v) => fmt(v, 0);
const compact = (v) => (Math.abs(v) >= 100000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(1)}k` : fmt(v, 0));

export function ChartCard({ title, hint, height = 260, children, empty, wide = false }) {
  return (
    <div className={`chart-card ${wide ? "wide" : ""}`}>
      <div className="chart-card-title">{title}</div>
      {hint && <div className="hint" style={{ margin: "0 0 6px" }}>{hint}</div>}
      <div style={{ width: "100%", height }}>
        {empty ? <div className="log-empty" style={{ paddingTop: height / 2 - 20 }}>{empty}</div> : (
          <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
        )}
      </div>
    </div>
  );
}

const signColor = (v) => (v >= 0 ? COLORS.green : COLORS.red);

// Cumulative P&L after every trade: net (the result), gross (before costs) and the costs eaten so far.
export function EquityChart({ data }) {
  return (
    <ChartCard title="Cumulative P&L after each trade" hint="net = what you keep; gross = before costs; the gap between them is what charges took"
               empty={!data?.length && "no closed trades yet"} wide>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="netfill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={COLORS.accent} stopOpacity={0.35} /><stop offset="100%" stopColor={COLORS.accent} stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke={COLORS.grid} vertical={false} />
        <XAxis dataKey="n" {...axisProps} />
        <YAxis {...axisProps} tickFormatter={compact} width={52} />
        <Tooltip {...tooltipStyle} formatter={(v, name) => [money(v), name]}
                 labelFormatter={(n, p) => `trade ${n}${p?.[0] ? ` - ${p[0].payload.symbol}` : ""}`} />
        <Legend wrapperStyle={{ fontSize: 12, color: COLORS.muted }} />
        <ReferenceLine y={0} stroke={COLORS.muted} strokeDasharray="3 3" />
        <Area type="monotone" dataKey="net" name="net P&L" stroke={COLORS.accent} strokeWidth={2} fill="url(#netfill)" dot={false} />
        <Line type="monotone" dataKey="gross" name="gross P&L" stroke={COLORS.yellow} strokeWidth={1.5} dot={false} />
        <Line type="monotone" dataKey="costs" name="costs paid" stroke={COLORS.red} strokeWidth={1.5} strokeDasharray="4 3" dot={false} />
      </ComposedChart>
    </ChartCard>
  );
}

export function DrawdownChart({ data }) {
  return (
    <ChartCard title="Drawdown" hint="how far below its best point the net P&L is, after each trade" empty={!data?.length && "no closed trades yet"}>
      <AreaChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid stroke={COLORS.grid} vertical={false} />
        <XAxis dataKey="n" {...axisProps} />
        <YAxis {...axisProps} tickFormatter={compact} width={52} />
        <Tooltip {...tooltipStyle} formatter={(v) => [money(v), "drawdown"]} labelFormatter={(n) => `trade ${n}`} />
        <Area type="monotone" dataKey="drawdown" stroke={COLORS.red} fill={COLORS.red} fillOpacity={0.25} dot={false} />
      </AreaChart>
    </ChartCard>
  );
}

// Signed bars (green up / red down) for any {label, value} series.
export function PnlBars({ title, hint, data, xKey, yKey = "net", height = 240, tickEvery, wide = false, formatX, valueName = "net P&L", layout = "horizontal" }) {
  const vertical = layout === "vertical";
  return (
    <ChartCard title={title} hint={hint} height={height} empty={!data?.length && "nothing to show yet"} wide={wide}>
      <BarChart data={data} layout={layout} margin={{ top: 8, right: 12, left: vertical ? 24 : 0, bottom: 0 }}>
        <CartesianGrid stroke={COLORS.grid} vertical={vertical} horizontal={!vertical} />
        {vertical ? (
          <>
            <XAxis type="number" {...axisProps} tickFormatter={compact} />
            <YAxis type="category" dataKey={xKey} {...axisProps} width={150} interval={0} tickFormatter={(v) => (String(v).length > 22 ? `${String(v).slice(0, 21)}…` : v)} />
          </>
        ) : (
          <>
            <XAxis dataKey={xKey} {...axisProps} interval={tickEvery ?? "preserveStartEnd"} tickFormatter={formatX} />
            <YAxis {...axisProps} tickFormatter={compact} width={52} />
          </>
        )}
        <Tooltip {...tooltipStyle} formatter={(v) => [money(v), valueName]} />
        <ReferenceLine {...(vertical ? { x: 0 } : { y: 0 })} stroke={COLORS.muted} />
        <Bar dataKey={yKey} radius={vertical ? [0, 3, 3, 0] : [3, 3, 0, 0]} maxBarSize={36}>
          {(data || []).map((d, i) => <Cell key={i} fill={signColor(d[yKey])} />)}
        </Bar>
      </BarChart>
    </ChartCard>
  );
}

// Distribution of each trade's result as a % of the money put in.
export function ReturnHistogram({ data }) {
  return (
    <ChartCard title="Distribution of trade returns" hint="each bar counts the trades whose result (after costs) fell in that % of the money invested"
               empty={!data?.length && "no closed trades yet"}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barCategoryGap={1}>
        <CartesianGrid stroke={COLORS.grid} vertical={false} />
        <XAxis dataKey="label" {...axisProps} interval="preserveStartEnd" tickFormatter={(v) => `${v}%`} />
        <YAxis {...axisProps} allowDecimals={false} width={36} />
        <Tooltip {...tooltipStyle} formatter={(v) => [v, "trades"]} labelFormatter={(l, p) => (p?.[0] ? `${p[0].payload.from}% to ${p[0].payload.to}%` : l)} />
        <Bar dataKey="count" radius={[2, 2, 0, 0]}>
          {(data || []).map((d, i) => <Cell key={i} fill={d.to <= 0 ? COLORS.red : d.from >= 0 ? COLORS.green : COLORS.yellow} />)}
        </Bar>
      </BarChart>
    </ChartCard>
  );
}

export function Donut({ title, hint, data, height = 240 }) {
  const total = (data || []).reduce((a, d) => a + d.value, 0);
  return (
    <ChartCard title={title} hint={hint} height={height} empty={!total && "nothing to show yet"}>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius="55%" outerRadius="80%" paddingAngle={2} stroke="#101216" strokeWidth={2}>
          {(data || []).map((d, i) => <Cell key={i} fill={d.color} />)}
        </Pie>
        <Tooltip {...tooltipStyle} formatter={(v, n) => [`${v} (${total ? ((100 * v) / total).toFixed(0) : 0}%)`, n]} />
        <Legend wrapperStyle={{ fontSize: 12, color: COLORS.muted }} />
      </PieChart>
    </ChartCard>
  );
}

// One line per system on a shared trade-number axis (the stock page).
export function MultiLine({ title, hint, rows, lines, xKey = "n", height = 260 }) {
  return (
    <ChartCard title={title} hint={hint} height={height} empty={!rows?.length && "no closed trades yet"} wide>
      <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid stroke={COLORS.grid} vertical={false} />
        <XAxis dataKey={xKey} {...axisProps} />
        <YAxis {...axisProps} tickFormatter={compact} width={52} />
        <Tooltip {...tooltipStyle} formatter={(v, n) => [money(v), n]} />
        <Legend wrapperStyle={{ fontSize: 12, color: COLORS.muted }} />
        <ReferenceLine y={0} stroke={COLORS.muted} strokeDasharray="3 3" />
        {lines.map((l, i) => (
          <Line key={l.key} type="stepAfter" dataKey={l.key} name={l.name} stroke={SYSTEM_COLORS[i % SYSTEM_COLORS.length]}
                strokeWidth={2} dot={false} connectNulls />
        ))}
      </LineChart>
    </ChartCard>
  );
}

// A tiny inline trend for the vault table rows.
export function Sparkline({ values, width = 90, height = 26 }) {
  if (!values || values.length < 2) return <span className="hint">-</span>;
  const min = Math.min(...values, 0), max = Math.max(...values, 0);
  const span = max - min || 1;
  const x = (i) => (i / (values.length - 1)) * (width - 2) + 1;
  const y = (v) => height - 2 - ((v - min) / span) * (height - 4);
  const d = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const last = values[values.length - 1];
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="recent cumulative net P&L">
      <line x1="0" x2={width} y1={y(0)} y2={y(0)} stroke={COLORS.grid} strokeWidth="1" />
      <path d={d} fill="none" stroke={signColor(last)} strokeWidth="1.6" />
    </svg>
  );
}
