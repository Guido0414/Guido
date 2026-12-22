# frontiera efficiente con 5 asset e MC simulation , dei vari prtf calcolare i 3 tipi di var

# step 1 librerie 
import pandas as pd
from pandas import DataFrame, Series
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from fredapi import Fred
fred = Fred(api_key='')
import scipy.stats as sst
from scipy.stats import norm

# step 2 dati
Tickers = ['^GSPC', '^STOXX50E', 'CL=F', 'GLD', 'BTC-USD']
dati = yf.download (Tickers, period='10y', auto_adjust=True)['Close']
dati = dati[Tickers]
dati = dati.dropna()
serie = fred.get_series('DGS10', period='10y')
serie = serie.dropna()
rf = serie.mean()/100

# step 3 metriche
returns = dati.pct_change()
ret_m = returns.mean()
ret_log = np.log(dati/dati.shift(1)).dropna()
m_cov = returns.cov()

# step 4 annualizzazione e trasformazione in array
m_cov_Y = np.asarray(m_cov)*252
ret_Y =  np.asarray(ret_m)*252

# step 5 creazione dei n portafogli
num_port = 250000
results = np.zeros((3, num_port))
all_weights = np.zeros((num_port, len(Tickers)))

# step 6 ciclo for
for i in range (num_port) :
    weights = np.random.dirichlet(np.ones(len(Tickers)))
    all_weights [i , :] = weights

    # calcolo metriche del portafoglio
    ret_port = np.sum (weights * ret_Y)
    vol_port = np.sqrt (weights @ m_cov_Y @ weights)
    sharpe_port = (ret_port - rf) / vol_port 

    # inserimento di tali valori in results
    results [0 , i] = ret_port
    results [1, i] = vol_port
    results [2, i] = sharpe_port

# step 7 indici
i_Mx_R = np.argmax(results[0, :])
i_Mn_V = np.argmin(results[1, :])
i_Mx_S = np.argmax(results[2, :])

# Step 8 visualizzazione degli indici
print ('------- Massimo rendimento -------')
for t, w in zip (Tickers, all_weights [i_Mx_R]) :
    print(f"{t}: {w:.2f}")
print (f" Rendimento: {results[0, i_Mx_R]:.4f}, volatilità : {results[1, i_Mx_R]:.4f}, sharpe : {results[2,i_Mx_R]:.4f}")
print (' ')

print ('------- Minima Volatilità -------')
for t, w in zip (Tickers, all_weights [i_Mn_V]) :
    print(f"{t}: {w:.2f}")
print (f" Rendimento: {results[0, i_Mn_V]:.4f}, volatilità : {results[1, i_Mn_V]:.4f}, sharpe : {results[2,i_Mn_V]:.4f}")
print (' ')

print ('------- Massimo Sharpe ratio -------')
for t, w in zip (Tickers, all_weights [i_Mx_S]) :
    print(f"{t}: {w:.2f}")
print (f" Rendimento: {results[0, i_Mx_S]:.4f}, volatilità : {results[1, i_Mx_S]:.4f}, sharpe : {results[2,i_Mx_S]:.4f}")

# 9 visualizzazione portafogli
plt.figure(figsize=(12,8))
plt.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o', s=10, alpha=0.3)
plt.colorbar(label=('sharpe ratio'))
plt.title('Fronteria efficiente (Monte Carlo) - 5 asset')
plt.xlabel ('Volatilità annualizzata')
plt.ylabel ('Rendimento annuale atteso')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.show()

# 10 weights dei portafogli ottimi
pesi_MR = all_weights[i_Mx_R]
pesi_mV = all_weights[i_Mn_V]
pesi_MS = all_weights[i_Mx_S]

#11 calcolo vari VaR :
# storico :
confidence_level = 0.95
ret_pf1 = returns.dot(pesi_MR)
ret_pf2 = returns.dot(pesi_mV)
ret_pf3 = returns.dot(pesi_MS)

# calcolo i vari var
VaR_hist1 = ret_pf1.quantile(1 - confidence_level)
VaR_hist2 = ret_pf2.quantile(1 - confidence_level)
VaR_hist3 = ret_pf3.quantile(1 - confidence_level)

print (f'VaR storico portafogliio Max Rendimento (95%): {float(VaR_hist1):.4%}')
print (' ')

print (f'VaR storico portafogliio Min Volatilità (95%): {float(VaR_hist2):.4%}')
print (' ')

print (f'VaR storico portafogliio Max Sharpe (95%): {float(VaR_hist3):.4%}')
print (' ')

# parametrico
mu1 = ret_pf1.mean()
sigma1 = ret_pf1.std()

mu2 = ret_pf2.mean()
sigma2 = ret_pf2.std()

mu3 = ret_pf3.mean()
sigma3 = ret_pf3.std()

z = norm.ppf(1 - confidence_level)

VaR_para1 = (mu1 + z*sigma1)
VaR_para2 = (mu2 + z*sigma2)
VaR_para3 = (mu3 + z*sigma3)

print(f'VaR parametrico portafogliio Max Rendimento : {float(VaR_para1):.4%}')
print (' ')

print(f'VaR parametrico portafogliio Min Volatilità : {float(VaR_para2):.4%}')
print (' ')

print(f'VaR parametrico portafogliio Max Sharpe : {float(VaR_para3):.4%}')
print (' ')

#CVar
CVaR1 = ret_pf1[ret_pf1<= VaR_hist1].mean()
print (f'CVaR portafogliio Max Rendimento : {float(CVaR1):.4%}')
print (' ')

CVaR2 = ret_pf2[ret_pf2<= VaR_hist2].mean()
print (f'CVaR portafogliio Min Volatilità: {float(CVaR2):.4%}')
print (' ')

CVaR3 = ret_pf3[ret_pf3<= VaR_hist3].mean()
print (f'CVaR portafogliio Max Sharpe : {float(CVaR3):.4%}')
print (' ')

# 12 skew e kurt
skew = returns.skew()
print(skew)
print (' ')

kurt = returns.kurtosis()
print (kurt)
