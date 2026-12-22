// Vercel Node serverless. Proxy same-origin a Bitstamp: solo velas diarias CERRADAS, datos reales.
export default async function handler(req, res) {
  try {
    const out = [];
    let end = Math.floor(Date.now() / 1000);
    for (let p = 0; p < 8; p++) {
      const url = `https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=86400&limit=1000&exclude_current_candle=true&end=${end}`;
      const r = await fetch(url, { headers: { "User-Agent": "kalman-lab/1.0" } });
      if (!r.ok) throw new Error("Bitstamp HTTP " + r.status);
      const j = await r.json();
      const rows = (j.data && j.data.ohlc) || [];
      if (!rows.length) break;
      for (const x of rows)
        out.push({ t: +x.timestamp * 1000, o: +x.open, h: +x.high, l: +x.low, c: +x.close });
      end = +rows[0].timestamp - 1;
      if (rows.length < 1000) break;
    }
    out.sort((a, b) => a.t - b.t);
    const seen = new Set();
    const candles = out.filter((x) => !seen.has(x.t) && seen.add(x.t));
    if (candles.length < 60) throw new Error("Respuesta insuficiente de Bitstamp");
    res.setHeader("Cache-Control", "s-maxage=3600, stale-while-revalidate=600");
    res.setHeader("Content-Type", "application/json");
    res.status(200).json({
      source: "bitstamp", pair: "BTC/USD", step: 86400, closed_only: true,
      count: candles.length, last_close: new Date(candles[candles.length - 1].t).toISOString().slice(0, 10),
      candles,
    });
  } catch (e) {
    res.setHeader("Cache-Control", "no-store");
    res.status(502).json({ error: String(e && e.message ? e.message : e), source: "bitstamp" });
  }
}