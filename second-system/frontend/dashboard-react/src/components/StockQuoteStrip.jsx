import { fmt, cls } from "../api.js";

// Everything here is derived client-side from candles the modal already has (or a small extra /api/candles
// call for the daily series) - no backend change. Doesn't touch the chart itself or any Overview/History table.

function dateOf(ts) {
  return ts ? ts.slice(0, 10) : "";
}

function todaysStats(candles) {
  if (!candles || candles.length === 0) return null;
  const today = dateOf(candles[candles.length - 1].ts);
  const todays = candles.filter((c) => dateOf(c.ts) === today);
  const prior = candles.filter((c) => dateOf(c.ts) !== today);
  if (todays.length === 0) return null;
  const open = todays[0].open;
  const high = Math.max(...todays.map((c) => c.high));
  const low = Math.min(...todays.map((c) => c.low));
  const ltp = todays[todays.length - 1].close;
  const volume = todays.reduce((s, c) => s + (c.volume || 0), 0);
  const prevClose = prior.length ? prior[prior.length - 1].close : null;
  return { open, high, low, ltp, volume, prevClose, date: today };
}

function rangeStats(dailyCandles) {
  if (!dailyCandles || dailyCandles.length === 0) return null;
  const closes = dailyCandles.map((c) => c.close);
  const highs = dailyCandles.map((c) => c.high);
  const lows = dailyCandles.map((c) => c.low);
  const vols = dailyCandles.map((c) => c.volume || 0);
  const last20Vol = vols.slice(-20);
  return {
    high: Math.max(...highs), low: Math.min(...lows), days: dailyCandles.length,
    avgVolume: last20Vol.length ? last20Vol.reduce((a, b) => a + b, 0) / last20Vol.length : null,
  };
}

export default function StockQuoteStrip({ candles, dailyCandles }) {
  const today = todaysStats(candles);
  const range = rangeStats(dailyCandles);
  if (!today) return null;
  const change = today.prevClose != null ? today.ltp - today.prevClose : null;
  const changePct = change != null && today.prevClose ? (100 * change) / today.prevClose : null;
  const volRatio = range?.avgVolume ? today.volume / range.avgVolume : null;

  return (
    <div className="quote-strip">
      <div className="quote-cell">
        <span className="quote-label">LTP</span>
        <span className={`quote-value ${cls(change)}`}>{fmt(today.ltp, 2)}</span>
        {change != null && (
          <span className={`quote-sub ${cls(change)}`}>{change >= 0 ? "+" : ""}{fmt(change, 2)} ({changePct >= 0 ? "+" : ""}{changePct.toFixed(2)}%)</span>
        )}
      </div>
      <div className="quote-cell"><span className="quote-label">Open</span><span className="quote-value">{fmt(today.open, 2)}</span></div>
      <div className="quote-cell"><span className="quote-label">Day High</span><span className="quote-value">{fmt(today.high, 2)}</span></div>
      <div className="quote-cell"><span className="quote-label">Day Low</span><span className="quote-value">{fmt(today.low, 2)}</span></div>
      <div className="quote-cell"><span className="quote-label">Prev Close</span><span className="quote-value">{fmt(today.prevClose, 2)}</span></div>
      <div className="quote-cell">
        <span className="quote-label">Volume</span>
        <span className="quote-value">{fmt(today.volume)}</span>
        {volRatio != null && (
          <span className={`quote-sub ${volRatio >= 1 ? "pos" : ""}`}>{volRatio.toFixed(2)}x {range.days}d avg</span>
        )}
      </div>
      {range && (
        <>
          <div className="quote-cell"><span className="quote-label">{range.days}d High</span><span className="quote-value">{fmt(range.high, 2)}</span></div>
          <div className="quote-cell"><span className="quote-label">{range.days}d Low</span><span className="quote-value">{fmt(range.low, 2)}</span></div>
        </>
      )}
    </div>
  );
}
