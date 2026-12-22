#!/usr/bin/env python3
"""
Portfolio Performance & Benchmark Analysis
------------------------------------------
Calcola TWRR, MWRR (XIRR), CAGR, volatilità e Sharpe mensile del portafoglio
e li confronta con SPY (total return) in EUR, coperto dal rischio di cambio.

Uso:
    pip install pandas numpy scipy yfinance matplotlib openpyxl

  MODO SEMPLICE (consigliato): compila la lista POSITIONS qui sotto con ticker, data e
  prezzo di ingresso e quantità, poi esegui:
    python portfolio_analysis.py

  MODO AVANZATO: file di operazioni completo (versamenti, prelievi, vendite parziali, ...):
    python portfolio_analysis.py transactions.csv

Formato transactions.csv (o .xlsx), una riga per evento:
    date,type,ticker,quantity,price,fees,currency,amount
  type: BUY, SELL, DIVIDEND, DEPOSIT, WITHDRAWAL, FEE
  - BUY/SELL: quantity (sempre positiva), price (valuta del titolo), fees (stessa valuta)
  - DIVIDEND: ticker, amount (valuta del titolo)
  - DEPOSIT/WITHDRAWAL/FEE: amount in EUR (currency = EUR)
  - currency: valuta dell'operazione (EUR, USD, ...). Valuta base del portafoglio: EUR.

Convenzioni:
  - Il portafoglio = titoli valorizzati a fine giornata + cassa (in EUR).
  - Flussi esterni = solo DEPOSIT e WITHDRAWAL. Acquisti, vendite, dividendi e
    commissioni sono interni al portafoglio (dividendi e costi incidono sul rendimento).
  - Flusso assunto a inizio giornata: r_t = V_t / (V_{t-1} + F_t) - 1.
  - Operazioni in giorni non lavorativi sono spostate al primo giorno lavorativo successivo.
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq

VALID_TYPES = {"BUY", "SELL", "DIVIDEND", "DEPOSIT", "WITHDRAWAL", "FEE"}
BASE_CCY = "EUR"
TRADING_DAYS = 252

# ==========================================================================
# >>> INSERISCI QUI LE TUE POSIZIONI <<<
# Per ogni posizione:
#   "ticker"    formato Yahoo Finance (UNH, BRK-B, ENI.MI, SAP.DE ...)
#   "date"      data di ingresso, formato AAAA-MM-GG
#   "price"     prezzo a cui sei entrato (nella valuta del titolo)
#   "quantity"  numero di azioni
# Opzionali:
#   "currency"  valuta del titolo (se omessa viene rilevata da Yahoo Finance)
#   "fees"      commissioni pagate (stessa valuta del titolo)
#   "exit_date", "exit_price"  se la posizione è stata chiusa
# Ogni ingresso è trattato come capitale nuovo versato in quella data.
# I dividendi vengono scaricati da Yahoo Finance e accreditati (se AUTO_DIVIDENDS = True).
# ==========================================================================
POSITIONS = [
    # {"ticker": "UNH",   "date": "2024-03-10", "price": 490.0, "quantity": 15},
    # {"ticker": "BRK-B", "date": "2024-06-03", "price": 400.0, "quantity": 10, "fees": 2.0},
    # {"ticker": "AAPL",  "date": "2023-01-18", "price": 135.0, "quantity": 20,
    #  "exit_date": "2024-05-02", "exit_price": 170.0},
]
AUTO_DIVIDENDS = True

RISK_FREE = 0.02   # tasso privo di rischio annuo (per Sharpe, Sortino, alpha)
EUR_RATE = 0.02    # tasso a breve EUR annuo (per la copertura del benchmark)
USD_RATE = 0.04    # tasso a breve USD annuo (per la copertura del benchmark)


# --------------------------------------------------------------------------
# 1. Importazione operazioni
# --------------------------------------------------------------------------
def load_transactions(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    for col in ("date", "type"):
        if col not in df:
            raise ValueError(f"Colonna obbligatoria mancante: {col}")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["type"] = df["type"].astype(str).str.upper().str.strip()

    bad = set(df["type"]) - VALID_TYPES
    if bad:
        raise ValueError(f"Tipi operazione non validi: {bad}")

    for col in ("quantity", "price", "fees", "amount"):
        if col not in df:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "ticker" not in df:
        df["ticker"] = ""
    df["ticker"] = df["ticker"].fillna("").astype(str).str.strip()
    if "currency" not in df:
        df["currency"] = BASE_CCY
    df["currency"] = df["currency"].fillna(BASE_CCY).astype(str).str.upper().str.strip()

    return df.sort_values("date").reset_index(drop=True)


def detect_currency(ticker: str) -> str:
    try:
        c = yf.Ticker(ticker).fast_info["currency"]
        if c:
            return str(c).upper()
    except Exception:
        pass
    print(f'ATTENZIONE: valuta di {ticker} non rilevata, assumo USD. '
          f'Specificala con "currency".', file=sys.stderr)
    return "USD"


def fetch_dividends(ticker: str) -> pd.Series:
    try:
        d = yf.Ticker(ticker).dividends
        if d is None or len(d) == 0:
            return pd.Series(dtype=float)
        d = d.copy()
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        return d
    except Exception as e:
        print(f"ATTENZIONE: dividendi di {ticker} non scaricati ({e}).", file=sys.stderr)
        return pd.Series(dtype=float)


def positions_to_transactions(positions: list) -> pd.DataFrame:
    """Converte la lista POSITIONS in operazioni: versamento + acquisto (+ vendita, + dividendi)."""
    rows = []
    for i, p in enumerate(positions, 1):
        missing = {"ticker", "date", "price", "quantity"} - set(p)
        if missing:
            raise ValueError(f"Posizione #{i}: campi mancanti {sorted(missing)}")
        t = str(p["ticker"]).strip()
        ccy = str(p.get("currency") or detect_currency(t)).upper()
        qty, price = float(p["quantity"]), float(p["price"])
        fees = float(p.get("fees", 0.0))
        entry = pd.Timestamp(p["date"]).normalize()
        exit_d = pd.Timestamp(p["exit_date"]).normalize() if p.get("exit_date") else None
        if exit_d is not None and "exit_price" not in p:
            raise ValueError(f"Posizione #{i} ({t}): manca exit_price")

        rows.append((entry, "DEPOSIT", "", 0.0, 0.0, 0.0, ccy, qty * price + fees))
        rows.append((entry, "BUY", t, qty, price, fees, ccy, 0.0))
        if exit_d is not None:
            rows.append((exit_d, "SELL", t, qty, float(p["exit_price"]), 0.0, ccy, 0.0))

        if AUTO_DIVIDENDS:
            divs = fetch_dividends(t)
            for dd, per_share in divs.items():
                if dd > entry and (exit_d is None or dd < exit_d) and dd <= pd.Timestamp.today():
                    rows.append((dd, "DIVIDEND", t, 0.0, 0.0, 0.0, ccy, float(per_share) * qty))

    df = pd.DataFrame(rows, columns=["date", "type", "ticker", "quantity", "price",
                                     "fees", "currency", "amount"])
    return df.sort_values("date", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Dati di mercato
# --------------------------------------------------------------------------
def fetch_series(ticker: str, start, end, adjusted: bool) -> pd.Series:
    """Prezzi giornalieri. adjusted=True -> total return (dividendi reinvestiti)."""
    h = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=adjusted)
    if h.empty:
        raise RuntimeError(f"Nessun dato scaricato per {ticker}")
    s = h["Close"].copy()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def build_market_data(tx: pd.DataFrame, idx: pd.DatetimeIndex):
    """Ritorna prezzi (valuta locale) e cambi verso EUR (1 unità di valuta = x EUR)."""
    pad_start = idx[0] - timedelta(days=10)
    end = idx[-1] + timedelta(days=1)

    ccy_of = tx[tx["ticker"] != ""].groupby("ticker")["currency"].last().to_dict()
    px = pd.DataFrame(index=idx)
    for t in sorted(ccy_of):
        s = fetch_series(t, pad_start, end, adjusted=False)
        px[t] = s.reindex(idx, method="ffill")
        if px[t].isna().all():
            raise RuntimeError(f"Prezzi non disponibili per {t}")
    px = px.ffill().fillna(0.0)

    fx = pd.DataFrame(index=idx)
    fx[BASE_CCY] = 1.0
    for c in sorted(set(tx["currency"]) | set(ccy_of.values()) - {BASE_CCY}):
        if c == BASE_CCY:
            continue
        eurc = fetch_series(f"EUR{c}=X", pad_start, end, adjusted=False)  # c per 1 EUR
        fx[c] = 1.0 / eurc.reindex(idx, method="ffill")
    fx = fx.ffill().bfill()
    return px, fx, ccy_of


# --------------------------------------------------------------------------
# 3. Registro contabile: quantità, cassa, flussi esterni, valore
# --------------------------------------------------------------------------
def build_portfolio(tx, idx, px, fx, ccy_of):
    tickers = list(px.columns)
    qty = pd.DataFrame(0.0, index=idx, columns=tickers)
    cash = pd.Series(0.0, index=idx)
    flow = pd.Series(0.0, index=idx)

    for r in tx.itertuples():
        d = idx[min(idx.searchsorted(r.date), len(idx) - 1)]
        rate = fx.loc[d, r.currency]
        if r.type == "BUY":
            qty.loc[d, r.ticker] += r.quantity
            cash[d] -= (r.quantity * r.price + r.fees) * rate
        elif r.type == "SELL":
            qty.loc[d, r.ticker] -= r.quantity
            cash[d] += (r.quantity * r.price - r.fees) * rate
        elif r.type == "DIVIDEND":
            cash[d] += r.amount * rate
        elif r.type == "DEPOSIT":
            cash[d] += r.amount * rate
            flow[d] += r.amount * rate
        elif r.type == "WITHDRAWAL":
            cash[d] -= r.amount * rate
            flow[d] -= r.amount * rate
        elif r.type == "FEE":
            cash[d] -= r.amount * rate

    qty = qty.cumsum()
    if (qty < -1e-9).any().any():
        raise ValueError("Vendite superiori alle quantità possedute: controlla le operazioni.")
    cash = cash.cumsum()
    if (cash < -1e-6).any():
        print("ATTENZIONE: cassa negativa in alcune date (mancano versamenti?).", file=sys.stderr)

    fx_t = pd.DataFrame({t: fx[ccy_of[t]] for t in tickers}, index=idx)
    holdings = (qty * px * fx_t).sum(axis=1) if tickers else pd.Series(0.0, index=idx)
    value = holdings + cash

    first = value[value.abs() > 1e-9].index[0]
    return value.loc[first:], flow.loc[first:], cash.loc[first:]


# --------------------------------------------------------------------------
# 4. Rendimenti e indicatori
# --------------------------------------------------------------------------
def twr_daily_returns(value: pd.Series, flow: pd.Series) -> pd.Series:
    prev = value.shift(1).fillna(0.0)
    denom = prev + flow
    r = value / denom - 1.0
    return r.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def monthly_returns(r: pd.Series) -> pd.Series:
    g = (1 + r)
    try:
        m = g.resample("ME").prod() - 1
    except ValueError:  # pandas < 2.2
        m = g.resample("M").prod() - 1
    return m


def xirr(dates, cashflows) -> float:
    d0 = dates[0]
    t = np.array([(d - d0).days / 365.0 for d in dates])
    cf = np.array(cashflows, dtype=float)

    def npv(rate):
        return np.sum(cf / (1 + rate) ** t)

    try:
        return brentq(npv, -0.99, 10.0)
    except ValueError:
        return float("nan")


def mwrr(value: pd.Series, flow: pd.Series) -> float:
    """Dal punto di vista dell'investitore: versamenti negativi, prelievi positivi, valore finale positivo."""
    f = flow[flow != 0]
    dates = list(f.index) + [value.index[-1]]
    cfs = list(-f.values) + [value.iloc[-1]]
    return xirr(dates, cfs)


def drawdown(r: pd.Series) -> pd.Series:
    idx = (1 + r).cumprod()
    idx = pd.concat([pd.Series([1.0], index=[idx.index[0] - pd.Timedelta(days=1)]), idx])
    return (idx / idx.cummax() - 1).iloc[1:]


def indicators(r: pd.Series, rf_annual: float) -> dict:
    cum = (1 + r).prod() - 1
    years = max((r.index[-1] - r.index[0]).days, 1) / 365.25
    cagr = (1 + cum) ** (1 / years) - 1 if cum > -1 else float("nan")

    m = monthly_returns(r)
    rf_m = (1 + rf_annual) ** (1 / 12) - 1
    excess = m - rf_m
    vol_m = m.std(ddof=1)
    sharpe_m = excess.mean() / excess.std(ddof=1) if excess.std(ddof=1) > 0 else float("nan")

    # Sortino: eccesso medio / deviazione al ribasso (target = risk-free mensile)
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    sortino_m = excess.mean() / downside if downside > 0 else float("nan")

    return {
        "TWRR cumulato": cum,
        "CAGR": cagr,
        "Volatilità mensile": vol_m,
        "Volatilità annualizzata": vol_m * np.sqrt(12),
        "Sharpe mensile": sharpe_m,
        "Sharpe annualizzato": sharpe_m * np.sqrt(12),
        "Sortino mensile": sortino_m,
        "Sortino annualizzato": sortino_m * np.sqrt(12),
        "Max drawdown": drawdown(r).min(),
    }


def relative_indicators(r_p: pd.Series, r_b: pd.Series, rf_annual: float) -> dict:
    """Beta, alpha di Jensen, tracking error e information ratio (su rendimenti mensili)."""
    mp, mb = monthly_returns(r_p), monthly_returns(r_b)
    df = pd.concat([mp, mb], axis=1, keys=["p", "b"]).dropna()
    rf_m = (1 + rf_annual) ** (1 / 12) - 1

    var_b = df["b"].var(ddof=1)
    beta = df["p"].cov(df["b"]) / var_b if var_b > 0 else float("nan")
    alpha_m = (df["p"] - rf_m).mean() - beta * (df["b"] - rf_m).mean()

    active = df["p"] - df["b"]
    te_m = active.std(ddof=1)
    ir_m = active.mean() / te_m if te_m > 0 else float("nan")

    return {
        "Beta vs SPY": beta,
        "Alpha di Jensen (annualizzato)": alpha_m * 12,
        "Tracking error (annualizzato)": te_m * np.sqrt(12),
        "Information ratio (annualizzato)": ir_m * np.sqrt(12),
    }


# --------------------------------------------------------------------------
# 5. Benchmark: SPY total return in EUR (hedged e non hedged)
# --------------------------------------------------------------------------
def build_benchmark(idx, eur_rate: float, usd_rate: float):
    pad_start = idx[0] - timedelta(days=10)
    end = idx[-1] + timedelta(days=1)

    spy_usd = fetch_series("SPY", pad_start, end, adjusted=True).reindex(idx, method="ffill")
    eurusd = fetch_series("EURUSD=X", pad_start, end, adjusted=False).reindex(idx, method="ffill")

    r_usd = spy_usd.pct_change().fillna(0.0)

    # EUR-hedged (approssimazione): rendimento in USD + differenziale tassi a breve (EUR - USD).
    # La copertura rolling con forward elimina la variazione di cambio e lascia il carry.
    carry_daily = (eur_rate - usd_rate) / TRADING_DAYS
    r_hedged = r_usd + carry_daily

    # Solo conversione in EUR (NON coperto), per confronto
    r_unhedged = (spy_usd / eurusd).pct_change().fillna(0.0)

    return r_hedged, r_unhedged


# --------------------------------------------------------------------------
# 6. Output: tabella, Excel, grafici
# --------------------------------------------------------------------------
def fmt_table(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy().astype(object)
    for k in out.index:
        for c in out.columns:
            v = summary.loc[k, c]
            if pd.isna(v):
                out.loc[k, c] = "n/d"
            elif any(w in k for w in ("Sharpe", "Sortino", "Beta", "Information")):
                out.loc[k, c] = f"{v:.2f}"
            else:
                out.loc[k, c] = f"{v * 100:.2f}%"
    return out


def make_dashboard(value, flow, r_p, r_h, r_u, summary, out_png):
    cum_p, cum_h, cum_u = [(1 + x).cumprod() - 1 for x in (r_p, r_h, r_u)]
    contrib = flow.cumsum()
    dd_p, dd_h = drawdown(r_p), drawdown(r_h)
    roll = lambda x: x.rolling(63).std() * np.sqrt(TRADING_DAYS)

    ann = lambda x: (1 + x).groupby(x.index.year).prod() - 1
    yearly = pd.DataFrame({"Portafoglio": ann(r_p), "SPY EUR-hedged": ann(r_h)})

    fig, ax = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle("Portfolio Performance Dashboard", fontsize=16, fontweight="bold")

    a = ax[0, 0]
    a.plot(cum_p * 100, label="Portafoglio (TWRR)", lw=2)
    a.plot(cum_h * 100, label="SPY EUR-hedged", lw=1.5)
    a.plot(cum_u * 100, label="SPY EUR non coperto", lw=1, ls="--", alpha=0.7)
    a.set_title("Performance cumulata (%)"); a.legend(); a.grid(alpha=0.3)

    a = ax[0, 1]
    a.plot(value / 1000, label="Valore portafoglio", lw=2)
    a.plot(contrib / 1000, label="Capitale netto versato", lw=1.5, ls="--")
    a.set_title("Evoluzione del capitale (migliaia di EUR)"); a.legend(); a.grid(alpha=0.3)

    a = ax[1, 0]
    a.plot(roll(r_p) * 100, label="Portafoglio")
    a.plot(roll(r_h) * 100, label="SPY EUR-hedged")
    a.set_title("Volatilità annualizzata, finestra 63 gg (%)"); a.legend(); a.grid(alpha=0.3)

    a = ax[1, 1]
    yearly_pct = yearly * 100
    yearly_pct.plot.bar(ax=a)
    a.set_title("TWRR annuo: portafoglio vs benchmark (%)")
    a.set_xlabel(""); a.grid(alpha=0.3, axis="y")

    a = ax[2, 0]
    a.fill_between(dd_p.index, dd_p * 100, 0, alpha=0.4, label="Portafoglio")
    a.plot(dd_h * 100, label="SPY EUR-hedged", lw=1.2, color="tab:orange")
    a.set_title("Drawdown (%)"); a.legend(); a.grid(alpha=0.3)

    a = ax[2, 1]
    a.axis("off")
    tbl = fmt_table(summary)
    t = a.table(cellText=tbl.values, colLabels=list(tbl.columns), rowLabels=list(tbl.index),
                loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
    a.set_title("Indicatori riepilogativi")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=150)
    return fig


def export_excel(path, summary, r_p, r_h, value, flow):
    m = pd.DataFrame({"Portafoglio": monthly_returns(r_p), "SPY EUR-hedged": monthly_returns(r_h)})
    daily = pd.DataFrame({"Valore": value, "Flusso esterno": flow,
                          "Rend. giornaliero ptf": r_p, "Rend. giornaliero SPY hedged": r_h})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Riepilogo")
        m.to_excel(xw, sheet_name="Rendimenti mensili")
        daily.to_excel(xw, sheet_name="Serie giornaliere")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Portfolio performance & benchmark analysis")
    ap.add_argument("transactions", nargs="?", default=None,
                    help="file operazioni (opzionale: senza, usa POSITIONS nel codice)")
    ap.add_argument("--rf", type=float, default=RISK_FREE, help="tasso risk-free annuo")
    ap.add_argument("--eur-rate", type=float, default=EUR_RATE, help="tasso a breve EUR annuo per la copertura")
    ap.add_argument("--usd-rate", type=float, default=USD_RATE, help="tasso a breve USD annuo per la copertura")
    ap.add_argument("--no-show", action="store_true", help="non aprire la finestra dei grafici")
    args = ap.parse_args()

    if args.transactions:
        tx = load_transactions(Path(args.transactions))
    elif POSITIONS:
        tx = positions_to_transactions(POSITIONS)
    elif Path("transactions.csv").exists():
        tx = load_transactions(Path("transactions.csv"))
    else:
        sys.exit("Nessuna posizione trovata: compila la lista POSITIONS nel codice "
                 "oppure passa un file di operazioni.")
    idx = pd.bdate_range(tx["date"].min(), pd.Timestamp(date.today()))

    px, fx, ccy_of = build_market_data(tx, idx)
    value, flow, cash = build_portfolio(tx, idx, px, fx, ccy_of)
    r_p = twr_daily_returns(value, flow)

    r_h, r_u = build_benchmark(value.index, args.eur_rate, args.usd_rate)
    # Intervalli coincidenti: il benchmark parte dallo stesso giorno del portafoglio
    r_h, r_u = r_h.loc[r_p.index], r_u.loc[r_p.index]
    r_h.iloc[0] = 0.0
    r_u.iloc[0] = 0.0

    ind_p = indicators(r_p, args.rf)
    ind_b = indicators(r_h, args.rf)
    summary = pd.DataFrame({"Portafoglio": ind_p, "SPY EUR-hedged": ind_b})
    summary.loc["MWRR (XIRR annualizzato)"] = [mwrr(value, flow), np.nan]
    for name, val in relative_indicators(r_p, r_h, args.rf).items():
        summary.loc[name] = [val, np.nan]

    print("\n=== RIEPILOGO ===")
    print(fmt_table(summary).to_string())
    print(f"\nValore finale: {value.iloc[-1]:,.2f} EUR | Capitale netto versato: {flow.sum():,.2f} EUR")
    print("Nota: il benchmark hedged è un'approssimazione (rendimento USD + differenziale tassi).")

    export_excel("portfolio_report.xlsx", summary, r_p, r_h, value, flow)
    make_dashboard(value, flow, r_p, r_h, r_u, summary, "portfolio_dashboard.png")
    print("Salvati: portfolio_report.xlsx, portfolio_dashboard.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
