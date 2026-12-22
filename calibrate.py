"""Datos reales (Bitstamp) + calibración MLE sobre innovaciones + diagnósticos. Sin datos sintéticos."""
import numpy as np, pandas as pd, requests, datetime as dt
from scipy.optimize import minimize
from scipy.stats import chi2

def fetch_bitstamp(pages: int = 8) -> pd.DataFrame:
    """Solo velas diarias cerradas (exclude_current_candle=true). Lanza excepción si no hay datos reales."""
    out, end = [], int(dt.datetime.now(dt.timezone.utc).timestamp())
    for _ in range(pages):
        r = requests.get("https://www.bitstamp.net/api/v2/ohlc/btcusd/",
                         params=dict(step=86400, limit=1000, exclude_current_candle="true", end=end),
                         headers={"User-Agent": "kalman-lab/1.0"}, timeout=25)
        r.raise_for_status(); rows = r.json()["data"]["ohlc"]
        if not rows: break
        out += [dict(t=int(x["timestamp"]), o=float(x["open"]), h=float(x["high"]), l=float(x["low"]), c=float(x["close"])) for x in rows]
        end = int(rows[0]["timestamp"]) - 1
        if len(rows) < 1000: break
    if len(out) < 60: raise RuntimeError("Bitstamp no devolvió suficientes velas cerradas reales")
    df = pd.DataFrame(out).drop_duplicates("t").sort_values("t")
    df["date"] = pd.to_datetime(df.t, unit="s", utc=True).dt.tz_localize(None)
    return df.set_index("date")[["o", "h", "l", "c"]]

def wilder_atr(df, n=14):
    pc = df.c.shift(1)
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def rel_atr(df):
    return (wilder_atr(df) / df.c).fillna(0.02).clip(lower=1e-4).values

def kalman_innov(z, rel, ql, qs, r):
    n = len(z); m0, m1 = z[0], 0.0; p00, p01, p10, p11 = 1., 0., 0., 1.
    Ql, Qs = ql * ql, qs * qs
    lvl = np.empty(n); slp = np.empty(n); band = np.empty(n); slpsd = np.empty(n); nu = np.empty(n); S = np.empty(n); logL = 0.0
    for i in range(n):
        if i > 0:
            a, b = m0 + m1, m1
            q00, q01, q10, q11 = p00 + p01 + p10 + p11 + Ql, p01 + p11, p10 + p11, p11 + Qs
            m0, m1, p00, p01, p10, p11 = a, b, q00, q01, q10, q11
        R = max((r * rel[i]) ** 2, 1e-8); Sv = p00 + R; inn = z[i] - m0
        nu[i], S[i] = inn, Sv; logL += -0.5 * (np.log(2 * np.pi * Sv) + inn * inn / Sv)
        K0, K1 = p00 / Sv, p10 / Sv; m0 += K0 * inn; m1 += K1 * inn
        a00, a01, a10, a11 = p00 - K0 * p00, p01 - K0 * p01, p10 - K1 * p00, p11 - K1 * p01
        p00, p11 = a00, a11; p01 = p10 = (a01 + a10) / 2
        lvl[i], slp[i] = m0, m1; band[i] = 2 * np.sqrt(max(p00, 0)); slpsd[i] = np.sqrt(max(p11, 1e-12))
    return dict(logL=logL, nu=nu, S=S, lvl=lvl, slp=slp, band=band, slpsd=slpsd)

def mle_calibrate(z, rel, n_starts=5):
    def negll(lp):
        ql, qs, r = np.exp(lp)
        if not (1e-4 < ql < .05 and 1e-5 < qs < .01 and .2 < r < 5): return 1e12
        return -kalman_innov(z, rel, ql, qs, r)["logL"]
    starts = [(.006, .0006, 1), (.01, .001, 1.5), (.003, .0003, .8), (.015, .002, 2), (.008, .0008, 1.2)][:n_starts]
    best = None
    for s in starts:
        res = minimize(negll, np.log(s), method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-5, fatol=1e-6))
        if best is None or res.fun < best.fun: best = res
    ql, qs, r = np.exp(best.x)
    return dict(ql=float(ql), qs=float(qs), r=float(r), logL=float(-best.fun))

def diagnostics(k, burn=20):
    e = k["nu"][burn:] / np.sqrt(k["S"][burn:]); m = len(e)
    nis = float(np.mean(e ** 2)); cov = float(np.mean(np.abs(k["nu"][burn:]) <= 2 * np.sqrt(k["S"][burn:])) * 100)
    ec = e - e.mean(); vr = float(ec @ ec); acf1 = float((ec[1:] @ ec[:-1]) / vr) if vr else 0.
    H = 10; Q = 0.
    for l in range(1, H + 1):
        rho = float((ec[l:] @ ec[:-l]) / vr) if vr else 0.; Q += rho * rho / (m - l)
    Q *= m * (m + 2)
    return dict(nis=nis, coverage=cov, acf1=acf1, lbQ=float(Q), lbP=float(chi2.sf(Q, H)), n=m)

def em_baseline(z):
    from pykalman import KalmanFilter
    kf = KalmanFilter(transition_matrices=[[1, 1], [0, 1]], observation_matrices=[[1, 0]],
                      initial_state_mean=[z[0], 0], em_vars=["transition_covariance", "observation_covariance"]).em(z, n_iter=60)
    return dict(Q=kf.transition_covariance.tolist(), R=float(kf.observation_covariance[0, 0]))