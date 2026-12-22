# Kalman Trend-Persistence Lab · BTC/USD (Bitstamp, diario)

Detecta tendencias fuertes y mide su persistencia condicional con un Kalman de tendencia local
lineal en log-precio, estado [nivel, pendiente], R=(r·ATR/close)². Calibración del filtro por MLE
sobre innovaciones; capa de decisión por persistencia con validación walk-forward.

## Garantía de datos
- **Todos los datos son reales**: velas diarias **cerradas** de BTC/USD desde la API pública de
  Bitstamp (`/api/v2/ohlc/btcusd/?step=86400&exclude_current_candle=true`). Sin login ni API key.
- **Nada sintético.** No hay generador demo ni fallback inventado. Si no hay datos reales, la app
  muestra un estado de error con reintento (estático) o `st.error` + stop (Streamlit).
- La vela del día **en curso se excluye** (aún no está cerrada); se usa hasta la última vela cerrada.

## Despliegue
- **Vercel (recomendado para el estático):** repo con `index.html` en raíz + `api/ohlc.js`.
  El frontend llama a `/api/ohlc` (proxy serverless same-origin → Bitstamp), lo que garantiza
  datos reales sin depender del CORS del navegador. Framework preset: *Other*, sin build.
- **Streamlit Community Cloud:** main file `app.py` (usa `requirements.txt`). Descarga server-side
  con `requests` (sin CORS). Botón *Recargar Bitstamp* invalida la caché.
- **GitHub Pages (solo estático):** `index.html` intenta `/api/ohlc` (no existe en Pages) y luego
  Bitstamp directo; si el navegador bloquea por CORS, muestra el estado de error honesto.
  Para datos reales garantizados usa Vercel o Streamlit.

## Local
- Estático con proxy: `vercel dev` (sirve `index.html` + `/api/ohlc`).
- Streamlit: `pip install -r requirements.txt && streamlit run app.py`.

## Calibración
- *Calibrar MLE*: optimiza (q_nivel, q_pendiente, r) maximizando la log-verosimilitud de las
  innovaciones (multi-start Nelder-Mead con límites). Diagnósticos: NIS≈1, cobertura ±2σ≈95%,
  Ljung-Box p>0.05, ACF(1)≈0. No usa el PnL.
- *Validar walk-forward*: MLE en el 70% inicial, decisión evaluada en el 30% final; compara
  in-sample vs OOS (fallo temprano, persistencia condicional, give-back) para exponer overfit.
- `pykalman.em()` disponible como cross-check de covarianzas constantes (`calibrate.em_baseline`).

La app no opera en mercado. Muestra ~4 ciclos: exploración, no garantía estadística.