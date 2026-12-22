# -*- coding: utf-8 -*-
"""
Modello DCF Completo + Analisi Macroeconomica, Sensitività Estese e Grafici Visivi
Installazione dipendenze:
pip install yfinance pandas_datareader pandas numpy matplotlib seaborn setuptools
"""

import warnings
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", message="Sorting by default")
pd.options.display.width = 220
pd.options.display.max_columns = None
pd.options.display.float_format = "{:,.2f}".format

# ----------------------------------------------------------------------
# 0. CONFIGURAZIONE (Modifica qui per analizzare altre aziende)
# ----------------------------------------------------------------------
TICKER = "AAPL"
T_NORM = 0.165              # [ASSUNZIONE] aliquota fiscale normalizzata
NWC_PCT = -0.005            # [ASSUNZIONE] variazione circolante / ricavi (negativo = assorbe cassa)
CAPEX_TERM_SU_DA = 1.0      # nel terminal value il capex è almeno pari agli ammortamenti
ERP = 0.045                 # [ASSUNZIONE] equity risk premium
KD = 0.045                  # [ASSUNZIONE] costo del debito lordo di imposte
BETA_DEFAULT = 1.2          # usato solo se yfinance non restituisce il beta
MESE_CHIUSURA_FY = "YE-SEP" # "YE-SEP" per Apple (settembre), "YE-DEC" per aziende solari

MACRO_START = "2018-10-01"
MACRO_END = "2026-11-19"

SERIE_FRED = {
    "FEDFUNDS": "Fed funds",
    "DGS10": "Treasury 10y",
    "T10Y2Y": "Spread 10y-2y",
    "CPIAUCSL": "CPI",
    "UNRATE": "Disoccupazione",
    "DTWEXBGS": "Dollaro (broad)",
    "VIXCLS": "VIX",
}

REGIMI = {
    "FY2019": "Pre-Covid",
    "FY2020": "Covid / tassi a zero",
    "FY2021": "Covid / tassi a zero",
    "FY2022": "Shock inflazionistico",
    "FY2023": "Tassi alti / curva invertita",
    "FY2024": "Tassi alti / curva invertita",
    "FY2025": "Normalizzazione",
    "FY2026": "Normalizzazione",
}

# Scenari a 5 anni [ASSUNZIONE: valori di partenza]
SCENARI = {
    "Bear": {"crescita": [0.03, 0.03, 0.03, 0.025, 0.025], "margine_target": 0.30, "g_term": 0.020},
    "Base": {"crescita": [0.07, 0.06, 0.05, 0.05, 0.04],   "margine_target": 0.33, "g_term": 0.025},
    "Bull": {"crescita": [0.10, 0.08, 0.07, 0.06, 0.05],   "margine_target": 0.35, "g_term": 0.030},
}


# ----------------------------------------------------------------------
# 1. BILANCI
# ----------------------------------------------------------------------
def pesca(df, candidati):
    """Prima riga trovata tra i nomi candidati; se manca restituisce NaN e avvisa."""
    for nome in candidati:
        if nome in df.index:
            return df.loc[nome]
    print(f"[ATTENZIONE] nessuna riga trovata tra: {candidati}")
    return pd.Series(np.nan, index=df.columns)


def scarica_bilanci(ticker):
    t = yf.Ticker(ticker)
    return t, t.financials, t.balance_sheet, t.cashflow


def costruisci_base(income, balance, cashflow):
    """Tabella base in milioni (azioni in milioni), dal più vecchio al più recente."""
    voci = {
        "Revenue": pesca(income, ["Total Revenue"]),
        "EBIT": pesca(income, ["Operating Income", "EBIT"]),
        "Pretax": pesca(income, ["Pretax Income"]),
        "Tax": pesca(income, ["Tax Provision"]),
        "Net Income": pesca(income, ["Net Income"]),
        "D&A": pesca(cashflow, ["Depreciation And Amortization",
                                "Depreciation Amortization Depletion"]),
        "Capex": pesca(cashflow, ["Capital Expenditure"]),
        "Delta NWC": pesca(cashflow, ["Change In Working Capital"]),
        "SBC": pesca(cashflow, ["Stock Based Compensation"]),
        "CFO": pesca(cashflow, ["Operating Cash Flow"]),
        "Total Debt": pesca(balance, ["Total Debt"]),
        "Cash+STI": pesca(balance, ["Cash Cash Equivalents And Short Term Investments"]),
        "Inv. lungo termine": pesca(balance, ["Investments And Advances", "Other Investments"]),
        "Azioni (mln)": pesca(balance, ["Ordinary Shares Number", "Share Issued"]),
    }
    df = pd.DataFrame(voci).sort_index()
    df = df.dropna(subset=["Revenue"]) / 1e6
    df.index = pd.to_datetime(df.index)
    return df


# ----------------------------------------------------------------------
# 2-3. INDICATORI E CASSA NETTA
# ----------------------------------------------------------------------
def indicatori(b):
    an = pd.DataFrame(index=b.index)
    an["Crescita ricavi"] = b["Revenue"].pct_change()
    an["Margine EBIT"] = b["EBIT"] / b["Revenue"]
    an["Aliquota fiscale"] = b["Tax"] / b["Pretax"]
    an["D&A / ricavi"] = b["D&A"] / b["Revenue"]
    an["Capex / ricavi"] = -b["Capex"] / b["Revenue"]
    an["ΔNWC / ricavi"] = b["Delta NWC"] / b["Revenue"]
    an["SBC / ricavi"] = b["SBC"] / b["Revenue"]
    return an


def aggiungi_cassa_netta(b):
    b["Liquidita_tot"] = b["Cash+STI"] + b["Inv. lungo termine"]
    b["Cassa_netta"] = b["Liquidita_tot"] - b["Total Debt"]
    return b


# ----------------------------------------------------------------------
# 4. MACRO (FRED)
# ----------------------------------------------------------------------
def scarica_macro(start, end, mese_fy="YE-SEP"):
    macro = web.DataReader(list(SERIE_FRED), "fred", start, end).rename(columns=SERIE_FRED)
    m = macro.resample("ME").mean()
    m["Inflazione CPI (a/a %)"] = m["CPI"].pct_change(12) * 100
    m["Dollaro (a/a %)"] = m["Dollaro (broad)"].pct_change(12) * 100
    fy = m.drop(columns=["CPI", "Dollaro (broad)"]).resample(mese_fy).mean()
    fy = fy[fy.index <= macro.index.max()]
    fy = fy[fy.index <= pd.Timestamp("2026-09-30")]
    fy.index = [f"FY{d.year}" for d in fy.index]
    return macro, m, fy


# ----------------------------------------------------------------------
# 5. FCFF STORICO
# ----------------------------------------------------------------------
def fcff_storico(b, t_norm):
    f = pd.DataFrame(index=b.index)
    f["Ricavi"] = b["Revenue"]
    f["EBIT"] = b["EBIT"]
    f["NOPAT"] = b["EBIT"] * (1 - t_norm)
    f["D&A"] = b["D&A"]
    f["Capex"] = b["Capex"]
    f["ΔNWC"] = b["Delta NWC"]
    f["FCFF (SBC come costo)"] = f["NOPAT"] + f["D&A"] + f["Capex"] + f["ΔNWC"]
    f["FCFF (SBC ri-sommata)"] = f["FCFF (SBC come costo)"] + b["SBC"]
    f["FCFF / ricavi %"] = f["FCFF (SBC come costo)"] / f["Ricavi"] * 100
    return f


# ----------------------------------------------------------------------
# 6. SEGMENTI
# ----------------------------------------------------------------------
def tabelle_segmenti(anni):
    prodotti = pd.DataFrame(
        {k: [np.nan] * len(anni) for k in
         ["iPhone", "Mac", "iPad", "Wearables, Home and Accessories", "Services"]},
        index=anni)
    aree = pd.DataFrame(
        {k: [np.nan] * len(anni) for k in
         ["Americas", "Europe", "Greater China", "Japan", "Rest of Asia Pacific"]},
        index=anni)
    return prodotti, aree


# ----------------------------------------------------------------------
# 7. WACC
# ----------------------------------------------------------------------
def dati_di_mercato(tkr):
    prezzo = np.nan
    beta = BETA_DEFAULT
    try:
        prezzo = float(tkr.history(period="5d")["Close"].dropna().iloc[-1])
    except Exception as e:
        print("[ATTENZIONE] prezzo non disponibile:", e)
    try:
        b_yf = tkr.info.get("beta")
        if b_yf:
            beta = float(b_yf)
    except Exception as e:
        print("[ATTENZIONE] beta non disponibile, uso il default:", e)
    return prezzo, beta


def calcola_wacc(rf, beta, erp, kd, t, mkt_cap, debito):
    ke = rf + beta * erp
    kd_netto = kd * (1 - t)
    v = mkt_cap + debito
    wacc = ke * mkt_cap / v + kd_netto * debito / v
    return wacc, ke


# ----------------------------------------------------------------------
# 8. MOTORE DCF
# ----------------------------------------------------------------------
def proietta(ctx, scen):
    n = len(scen["crescita"])
    margini = np.linspace(ctx["margine0"], scen["margine_target"], n + 1)[1:]
    r = ctx["ricavi0"]
    righe = []
    for i in range(n):
        r = r * (1 + scen["crescita"][i])
        ebit = r * margini[i]
        nopat = ebit * (1 - ctx["t"])
        da = r * ctx["da_pct"]
        capex = -r * ctx["capex_pct"]
        dnwc = r * ctx["nwc_pct"]
        righe.append({
            "Ricavi": r, "Crescita": scen["crescita"][i], "Margine EBIT": margini[i],
            "EBIT": ebit, "NOPAT": nopat, "D&A": da, "Capex": capex, "ΔNWC": dnwc,
            "FCFF": nopat + da + capex + dnwc,
        })
    return pd.DataFrame(righe, index=[f"Anno {i + 1}" for i in range(n)])


def valuta(ctx, scen, wacc, g=None):
    g = scen["g_term"] if g is None else g
    if wacc <= g:
        return {"per_azione": np.nan}
    p = proietta(ctx, scen)
    n = len(p)
    sconti = (1 + wacc) ** -np.arange(1, n + 1)
    pv_fcff = float((p["FCFF"].values * sconti).sum())
    ult = p.iloc[-1]
    r_t = ult["Ricavi"] * (1 + g)
    nopat_t = r_t * ult["Margine EBIT"] * (1 - ctx["t"])
    da_t = r_t * ctx["da_pct"]
    capex_t = -da_t * CAPEX_TERM_SU_DA
    dnwc_t = r_t * ctx["nwc_pct"]
    fcff_t = nopat_t + da_t + capex_t + dnwc_t
    tv = fcff_t / (wacc - g)
    pv_tv = tv * sconti[-1]
    ev = pv_fcff + pv_tv
    equity = ev + ctx["cassa_netta"]
    return {
        "per_azione": equity / ctx["azioni"], "EV": ev, "Equity": equity,
        "PV FCFF": pv_fcff, "PV TV": pv_tv, "TV % EV": pv_tv / ev, "proiezione": p,
    }


# ----------------------------------------------------------------------
# 9. MATRICI DI SENSITIVITÀ ESTESE (7x7)
# ----------------------------------------------------------------------
def matrice_wacc_g_estesa(ctx, scen, waccs, gs):
    m = pd.DataFrame(index=[f"{w:.2%}" for w in waccs], columns=[f"{g:.2%}" for g in gs], dtype=float)
    for w in waccs:
        for g in gs:
            m.loc[f"{w:.2%}", f"{g:.2%}"] = valuta(ctx, scen, w, g)["per_azione"]
    m.index.name = r"WACC \ g"
    return m


def matrice_crescita_margine(ctx, scen, wacc, delta_crescita, margini):
    m = pd.DataFrame(index=[f"{d:+.1%}" for d in delta_crescita],
                     columns=[f"{x:.0%}" for x in margini], dtype=float)
    for d in delta_crescita:
        for x in margini:
            s = {**scen, "crescita": [c + d for c in scen["crescita"]], "margine_target": x}
            m.loc[f"{d:+.1%}", f"{x:.0%}"] = valuta(ctx, s, wacc)["per_azione"]
    m.index.name = r"Δ crescita annua \ margine EBIT finale"
    return m


# ----------------------------------------------------------------------
# 10. ESTENSIONI QUANTITATIVE: CORRELAZIONI MACRO, TASSI E WACC
# ----------------------------------------------------------------------
def analisi_macro_e_tassi(ticker, macro_mensile, start, end):
    """Calcola la correlazione tra rendimenti del titolo, variabili macro e regimi."""
    storico = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(storico.columns, pd.MultiIndex):
        prezzi = storico["Close"][ticker]
    else:
        prezzi = storico["Close"]

    prezzi_m = prezzi.resample("ME").last()
    rendimenti_m = prezzi_m.pct_change() * 100
    rendimenti_m.name = f"Rend. {ticker} (%)"

    df_analisi = macro_mensile.join(rendimenti_m, how="inner").dropna()

    anni_fy = [f"FY{d.year + 1}" if d.month >= 10 else f"FY{d.year}" for d in df_analisi.index]
    df_analisi["Regime"] = [REGIMI.get(fy, "Altro") for fy in anni_fy]

    # 1. Correlazione globale
    corr_globale = df_analisi.drop(columns=["Regime"]).corr()[f"Rend. {ticker} (%)"].drop(f"Rend. {ticker} (%)")

    # 2. Correlazione per singolo regime
    corr_regimi = {}
    for reg, gruppo in df_analisi.groupby("Regime"):
        if len(gruppo) >= 4:
            corr_regimi[reg] = gruppo.drop(columns=["Regime"]).corr()[f"Rend. {ticker} (%)"].drop(f"Rend. {ticker} (%)")
    df_corr_regimi = pd.DataFrame(corr_regimi)

    # 3. Rolling correlation 12 mesi con Treasury 10y e Fed Funds
    df_analisi["Corr_Roll_10Y"] = df_analisi[f"Rend. {ticker} (%)"].rolling(12).corr(df_analisi["Treasury 10y"])
    df_analisi["Corr_Roll_Fed"] = df_analisi[f"Rend. {ticker} (%)"].rolling(12).corr(df_analisi["Fed funds"])

    return df_analisi, corr_globale, df_corr_regimi


def simulazione_wacc_tassi(ctx, scen, beta, erp, kd, t_norm, mkt_cap, debito, fy_macro):
    """Simula l'evoluzione del WACC e del prezzo per azione al variare dei tassi Risk-Free."""
    livelli_rf = np.linspace(0.01, 0.07, 13)
    righe_sim = []
    for rf_sim in livelli_rf:
        w_sim, ke_sim = calcola_wacc(rf_sim, beta, erp, kd, t_norm, mkt_cap, debito)
        val_sim = valuta(ctx, scen, w_sim)["per_azione"]
        righe_sim.append({
            "Tasso Risk-Free (10Y)": f"{rf_sim:.2%}",
            "rf_num": rf_sim * 100,
            "Costo Equity (Ke)": f"{ke_sim:.2%}",
            "ke_num": ke_sim * 100,
            "WACC": f"{w_sim:.2%}",
            "wacc_num": w_sim * 100,
            "Valore per Azione ($)": val_sim
        })
    df_sim_tassi = pd.DataFrame(righe_sim)

    righe_storiche = []
    for fy_label, row in fy_macro.iterrows():
        rf_fy = row["Treasury 10y"] / 100
        w_fy, ke_fy = calcola_wacc(rf_fy, beta, erp, kd, t_norm, mkt_cap, debito)
        righe_storiche.append({
            "Anno Fiscale": fy_label,
            "Regime": REGIMI.get(fy_label, "-"),
            "Treasury 10Y (%)": rf_fy * 100,
            "Ke Implicito (%)": ke_fy * 100,
            "WACC Implicito (%)": w_fy * 100
        })
    df_wacc_storico = pd.DataFrame(righe_storiche).set_index("Anno Fiscale")

    return df_sim_tassi, df_wacc_storico


# ----------------------------------------------------------------------
# 11. PANNELLO GRAFICO VISIVO (4 RIQUADRI)
# ----------------------------------------------------------------------
def genera_grafici(ticker, df_analisi, df_corr_regimi, df_sim_tassi, mat_wacc_g, prezzo_attuale):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(f"Analisi Quantitativa & DCF: {ticker} (Prezzo attuale: ${prezzo_attuale:,.2f})",
                 fontsize=15, fontweight="bold", y=0.98)

    # Grafico 1: Heatmap Correlazioni per Regime Macroeconomico
    ax1 = axes[0, 0]
    if not df_corr_regimi.empty:
        sns.heatmap(df_corr_regimi, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                    vmin=-1, vmax=1, ax=ax1, cbar_kws={"label": "Correlazione"})
        ax1.set_title("1. Correlazione Rendimenti vs Variabili Macro per Regime", fontweight="bold")
        ax1.set_xlabel("")
    else:
        ax1.text(0.5, 0.5, "Dati insufficienti per regimi", ha="center", va="center")

    # Grafico 2: Rolling Correlation 12 mesi con Treasury 10Y e Fed Funds
    ax2 = axes[0, 1]
    ax2.plot(df_analisi.index, df_analisi["Corr_Roll_10Y"], label="vs Treasury 10Y", color="#1f77b4", linewidth=2)
    ax2.plot(df_analisi.index, df_analisi["Corr_Roll_Fed"], label="vs Fed Funds", color="#ff7f0e", linestyle="--", linewidth=1.8)
    ax2.axhline(0, color="black", linewidth=1, alpha=0.6)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_title("2. Correlazione Mobile (12 Mesi) Azione vs Tassi", fontweight="bold")
    ax2.set_ylabel("Coefficiente di Correlazione")
    ax2.legend(loc="lower left")

    # Grafico 3: Evoluzione WACC e Prezzo Intrinseco al variare del Risk-Free
    ax3 = axes[1, 0]
    color_wacc = "#d62728"
    color_prezzo = "#2ca02c"

    l1 = ax3.plot(df_sim_tassi["rf_num"], df_sim_tassi["wacc_num"], color=color_wacc,
                  marker="o", linewidth=2, label="WACC (%) - Asse Sx")
    ax3.set_xlabel("Tasso Risk-Free Treasury 10Y (%)")
    ax3.set_ylabel("WACC (%)", color=color_wacc, fontweight="bold")
    ax3.tick_params(axis="y", labelcolor=color_wacc)

    ax3_twin = ax3.twinx()
    l2 = ax3_twin.plot(df_sim_tassi["rf_num"], df_sim_tassi["Valore per Azione ($)"], color=color_prezzo,
                       marker="s", linestyle="-.", linewidth=2, label="Valore Azione ($) - Asse Dx")
    ax3_twin.axhline(prezzo_attuale, color="gray", linestyle=":", linewidth=1.5, label=f"Prezzo Mercato (${prezzo_attuale:.0f})")
    ax3_twin.set_ylabel("Valore Intrinseco ($)", color=color_prezzo, fontweight="bold")
    ax3_twin.tick_params(axis="y", labelcolor=color_prezzo)
    ax3_twin.grid(False)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="upper center")
    ax3.set_title("3. Impatto dei Tassi su WACC e Valore per Azione", fontweight="bold")

    # Grafico 4: Heatmap Matrice di Sensitività WACC x g
    ax4 = axes[1, 1]
    sns.heatmap(mat_wacc_g, annot=True, fmt=".1f", cmap="RdYlGn", center=prezzo_attuale,
                ax=ax4, cbar_kws={"label": "Valore Azione ($)"})
    ax4.set_title(f"4. Matrice DCF: WACC vs Crescita 'g' (Centro = ${prezzo_attuale:.0f})", fontweight="bold")
    ax4.set_xlabel("Crescita Perpetua (g)")
    ax4.set_ylabel("WACC")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"Analisi_DCF_{ticker}.png", dpi=200)
    print(f"\n[OK] Pannello grafico salvato come: Analisi_DCF_{ticker}.png")
    plt.show()


# ----------------------------------------------------------------------
# MAIN (ESECUZIONE COMPLETA)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Avvio analisi DCF e Macroeconomica per {TICKER}...")

    # 1-3. Bilanci e indicatori
    tkr, income, balance, cashflow = scarica_bilanci(TICKER)
    b = aggiungi_cassa_netta(costruisci_base(income, balance, cashflow))
    an = indicatori(b)
    print("\n=== 1. BILANCIO BASE (mln USD) ===")
    print(b.T)
    print("\n=== 2. INDICATORI STORICI (%) ===")
    print((an * 100).round(1).T)

    # 4. Macro
    macro_d, macro_m, fy = scarica_macro(MACRO_START, MACRO_END, MESE_CHIUSURA_FY)
    an_fy = an.copy()
    an_fy.index = [f"FY{d.year}" for d in an_fy.index]
    quadro = fy.join((an_fy[["Crescita ricavi", "Margine EBIT", "Capex / ricavi", "ΔNWC / ricavi"]] * 100),
                     how="left")
    quadro["Regime"] = pd.Series(REGIMI)
    print("\n=== 3. MACRO + AZIENDA PER ANNO FISCALE ===")
    print(quadro.loc["FY2019":].T)

    # 5. FCFF storico
    print("\n=== 4. FCFF STORICO (mln USD) ===")
    print(fcff_storico(b, T_NORM).T)

    # 7. WACC
    prezzo, beta = dati_di_mercato(tkr)
    rf = float(macro_d["Treasury 10y"].dropna().iloc[-1]) / 100
    ultimo = b.iloc[-1]
    mkt_cap = prezzo * ultimo["Azioni (mln)"]
    wacc, ke = calcola_wacc(rf, beta, ERP, KD, T_NORM, mkt_cap, ultimo["Total Debt"])
    print(f"\n=== 5. CALCOLO WACC === rf={rf:.2%} | beta={beta:.2f} | ke={ke:.2%} | "
          f"prezzo={prezzo:,.2f}$ | mkt cap={mkt_cap:,.0f} mln -> WACC={wacc:.2%}")

    # 8. Contesto DCF e Scenari
    ctx = {
        "ricavi0": ultimo["Revenue"],
        "margine0": an["Margine EBIT"].iloc[-1],
        "t": T_NORM,
        "da_pct": an["D&A / ricavi"].tail(3).mean(),
        "capex_pct": an["Capex / ricavi"].tail(3).mean(),
        "nwc_pct": NWC_PCT,
        "cassa_netta": ultimo["Cassa_netta"],
        "azioni": ultimo["Azioni (mln)"],
    }

    print("\n=== 6. VALORE PER AZIONE PER SCENARIO ===")
    for nome, s in SCENARI.items():
        r = valuta(ctx, s, wacc)
        diff_pct = (r['per_azione'] / prezzo - 1) * 100
        print(f"{nome:5s}: {r['per_azione']:8.2f} USD ({diff_pct:+6.1f}% vs mercato) | EV {r['EV']:,.0f} mln | TV/EV {r['TV % EV']:.0%}")
    print(f"Prezzo di mercato attuale: {prezzo:,.2f} USD")

    # 9. Matrici Estese (7x7)
    waccs_estesi = [wacc + d for d in (-0.015, -0.010, -0.005, 0, 0.005, 0.010, 0.015)]
    gs_estesi = [0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040]
    mat_wacc_g = matrice_wacc_g_estesa(ctx, SCENARI["Base"], waccs_estesi, gs_estesi)

    print("\n=== 7. MATRICE ESTESA (7x7): VALORE PER AZIONE (WACC x g) ===")
    print(mat_wacc_g.round(2))

    print("\n=== 8. MATRICE UPSIDE / DOWNSIDE (%) RISPETTO AL PREZZO ATTUALE ===")
    print(((mat_wacc_g / prezzo - 1) * 100).round(1))

    # 10. Analisi Correlazioni Macro & Evoluzione WACC
    df_analisi, corr_globale, df_corr_regimi = analisi_macro_e_tassi(TICKER, macro_m, MACRO_START, MACRO_END)
    print("\n=== 9. CORRELAZIONE GLOBALE RENDIMENTI AZIONE VS MACRO E TASSI ===")
    print(corr_globale.round(3))

    print("\n=== 10. CORRELAZIONE PER REGIME MACROECONOMICO ===")
    print(df_corr_regimi.round(3))

    df_sim_tassi, df_wacc_storico = simulazione_wacc_tassi(
        ctx, SCENARI["Base"], beta, ERP, KD, T_NORM, mkt_cap, ultimo["Total Debt"], fy
    )
    print("\n=== 11. SIMULAZIONE EVOLUZIONE WACC E PREZZO AL VARIARE DEI TASSI ===")
    print(df_sim_tassi[["Tasso Risk-Free (10Y)", "Costo Equity (Ke)", "WACC", "Valore per Azione ($)"]].to_string(index=False))

    print("\n=== 12. EVOLUZIONE STORICA WACC IMPLICITO PER ANNO FISCALE ===")
    print(df_wacc_storico.round(2))

    # 11. Generazione Grafici
    genera_grafici(TICKER, df_analisi, df_corr_regimi, df_sim_tassi, mat_wacc_g, prezzo)
