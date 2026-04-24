# Proyecto_2-
Análisis de series de tiempo Visa y Mastercard para cointegración y posible trading. 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
#importar datos de Yahoo Finance
import yfinance as yf
#Para analizar estacionaridad y cointegración (Engle-Granger) de series
from statsmodels.tsa.stattools import adfuller, coint
#Para modelo OLS (necesario para test)
from statsmodels.regression.linear_model import OLS
#Agregar constanate a regresión
from statsmodels.tools import add_constant
#Para test de cointegración Johansen
from statsmodels.tsa.vector_ar.vecm import coint_johansen

warnings.filterwarnings('ignore')

#Descargar datos de VISA y MASTERCARD
TICKER_Y = 'V'          # Activo "dependiente" (Visa)
TICKER_X = 'MA'         # Activo "independiente" (Mastercard)
START = '2021-01-01' # Inicio del período de análisis
END = '2026-04-15' # Fin del período de análisis

# DESCARGA DE DATOS

def get_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    '''
    Descarga precios ajustados de cierre desde Yahoo Finance.

    Usamos precios AJUSTADOS (auto_adjust=True) para que los splits
    y dividendos no distorsionen el análisis de cointegración.

    Parámetros:
        tickers : lista de símbolos bursátiles, ej. ['V', 'MA']
        start   : fecha inicio en formato 'YYYY-MM-DD'
        end     : fecha fin   en formato 'YYYY-MM-DD'

    Retorna:
        DataFrame con una columna por ticker, índice = fechas de trading
    '''
    print(f'Descargando datos: {tickers}  ({start} → {end})')

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)['Close']
    data = data.dropna() # Eliminamos días con datos faltantes.

    print(f'{len(data)} días de trading descargados')
    return data

# Parámetros de la estrategia
WINDOW = 20    # Ventana de días para calcular media y desviación móvil del spread
ENTRY_Z = 3.0   # Z-score para abrir posición (spread muy alejado de su media)
EXIT_Z = 1.0   # Z-score para cerrar posición (spread regresó a la media)
STOP_Z = 4.0   # Z-score de stop-loss (spread se alejó demasiado, algo raro pasó)
COST = 0.003 # Costo de transacción por operación (0.3%)

#TEST DE RAÍZ UNITARIA (ADF)

def adf_test(series: pd.Series, name: str = "") -> tuple:
    '''
    Augmented Dickey-Fuller (ADF) Test.

    TEORÍA:
    Antes de testear cointegración, debemos confirmar que CADA serie
    individualmente es I(1), es decir, no estacionaria por sí sola.

    El test ADF verifica si existe una "raíz unitaria" en la serie.
    Una serie con raíz unitaria es un random walk: no tiene media
    constante ni varianza constante.

    Hipótesis:
        H0: la serie TIENE raíz unitaria (I(1), no estacionaria)
        H1: la serie NO tiene raíz unitaria (I(0), estacionaria)

    Interpretación del p-valor:
        p > 0.05 → NO rechazamos H0 → serie es I(1) ← ESTO QUEREMOS para Y y X
        p < 0.05 → Rechazamos H0   → serie es I(0) ← ESTO QUEREMOS para el spread

    Referencia: Dickey & Fuller (1979) JASA 74(366):427-431
    '''
    result = adfuller(series, autolag='AIC')  # AIC elige automáticamente los lags
    p = result[1]
    es_estacionaria = p < 0.05

    print(f'\n ADF Test — {name}')
    print(f'Estadístico: {result[0]:.4f}')
    print(f'p-valor: {p:.4f}')
    if es_estacionaria:
        print(f'Resultado: Estacionaria I(0)  (p < 0.05)')
    else:
        print(f'Resultado: No estacionaria I(1)  (p > 0.05)')

    return es_estacionaria

# HEDGE RATIO (β)

def hedge_ratio_ols(y: pd.Series, x: pd.Series) -> tuple:
    '''
    Calcula el hedge ratio (β) estático por OLS.

    TEORÍA:
    El hedge ratio β indica cuántas unidades de X necesitamos vender
    (o comprar) por cada unidad de Y para que el spread sea estacionario.

        spread_t = Y_t - β * X_t - α

    Con OLS estimamos β minimizando la suma de errores al cuadrado.
    Este β es ESTÁTICO: asume que la relación entre Y y X no cambia
    en el tiempo. Para mercados reales, esto puede ser una limitación.

    Cuando el spread sube mucho: Visa está "cara" vs Mastercard
        → vendemos Visa, compramos Mastercard

    Cuando el spread baja mucho: Visa está "barata" vs Mastercard
        → compramos Visa, vendemos Mastercard

    Referencia: Alexander (1999) Phil. Trans. Royal Soc. 357:2039-2058
    '''
    x_const = add_constant(x)                # Agrega columna constante para el intercepto α
    model = OLS(y, x_const).fit()            # Modelo OLS para spread

    beta  = model.params.iloc[1]             # Coeficiente de X (hedge ratio)
    alpha = model.params.iloc[0]             # Intercepto
    spread = y - beta * x - alpha            # Spread: residuo de la regresión

    print(f'\n Hedge Ratio (OLS)')
    print(f' β (hedge ratio): {beta:.4f}  → por cada $1 en {TICKER_Y}, vender ${beta:.4f} en {TICKER_X}')
    print(f' α (intercepto): {alpha:.4f}')
    print(f' R²: {model.rsquared:.4f}')
    return beta, alpha, spread
#  TESTS DE COINTEGRACIÓN

def engle_granger_test(y: pd.Series, x: pd.Series) -> tuple:
    '''
    Test de Cointegración de Engle-Granger (dos pasos).

    TEORÍA:
    Dos series I(1) están cointegradas si existe un β tal que:
        z_t = Y_t - β * X_t   es I(0) (estacionaria)

    El procedimiento de dos pasos es:
        Paso 1: Regresión OLS → Y_t = α + β*X_t + ε_t
        Paso 2: Test ADF sobre los residuos ε_t
                Si ε_t es I(0), entonces Y y X están cointegradas.

    Hipótesis:
        H0: NO hay cointegración (residuos son I(1))
        H1: SÍ hay cointegración (residuos son I(0))

    Queremos rechazar H0.

    LIMITACIÓN: Solo detecta UN vector de cointegración.

    Referencia: Engle & Granger (1987) Econometrica 55(2):251-276
    '''
    score, pvalue, _ = coint(y, x)
    cointegradas = pvalue < 0.05

    print(f'\n Engle-Granger Cointegration Test')
    print(f' p-valor : {pvalue:.4f}')

    if cointegradas:
        print(f' Resultado: Cointegradas (p < 0.05) — hay relación de largo plazo')
    else:
        print(f' Resultado: No cointegradas (p >= 0.05)')

    return cointegradas, pvalue

# PROCESO ORNSTEIN-UHLENBECK — velocidad de regreso

def ornstein_uhlenbeck(spread):
    '''
    Estima qué tan rápido revierte el spread.

    IDEA CENTRAL:
    Si el spread es estacionario, podemos modelarlo como un proceso
    que siempre vuelve hacia su media. Esto se llama proceso
    Ornstein-Uhlenbeck (OU), y su ecuación es:

        Δspread_t = κ * (μ - spread_{t-1}) + ruido

    Donde:
        κ  = velocidad de regreso
        μ  = nivel de largo plazo al que regresa el spread (equilibrio)

    Para estimar κ, hacemos una regresión simple:
        Δspread_t = a + b * spread_{t-1}
        donde b = -κ

    El "half-life" es el tiempo promedio que tarda el spread
    en recorrer la mitad del camino de regreso a su media:
        half-life = ln(2) / κ   (en días)

    Half-life:
        < 5 días  → spread revierte muy rápido, bueno para trading
        5-30 días → razonable, la estrategia es viable
        > 30 días → spread tarda mucho, malo para trading

    Referencia: Avellaneda & Lee (2010) Quantitative Finance 10(7):761-782
    '''
    s = spread.dropna()                # Limpieza spread
    delta = s.diff().dropna()          # Δspread_t = spread_t - spread_{t-1}
    s_lag = s.shift(1).dropna()        # Genera rezago: spread_{t-1}

    # Alineamos por índice (necesario después de rezagar y calcular diferencias para asegurarnos que sí analizamos los períodos correctos)
    idx = delta.index.intersection(s_lag.index)
    delta = delta.loc[idx]
    s_lag = s_lag.loc[idx]

    # Regresión: Δspread = a + b * spread_lag
    # a = κ * μ
    # b = -κ
    modelo = OLS(delta, add_constant(s_lag)).fit()
    b = modelo.params.iloc[1]

    kappa = -b                         # Velocidad de regreso
    half_life = np.log(2) / kappa if kappa > 0 else np.inf

    print(f'\n Proceso Ornstein-Uhlenbeck')
    print(f' κ (velocidad de reversión): {kappa:.6f} por día')
    print(f' Half-life : {half_life:.1f} días')

    if half_life < 5:
        print(f'Regresa muy rápido')
    elif half_life < 30:
        print(f'Half-life razonable, estrategia viable')
    else:
        print(f'Regresa lento, capital queda atrapado mucho tiempo')

    return kappa, half_life
# SEÑALES DE TRADING (Z-score)

def generar_senales(spread, window, entry_z, exit_z, stop_z):
    '''
    Genera señales de compra y venta basadas en el z-score del spread.

    IDEA CENTRAL:
    Si el spread es estacionario, podemos estandarizarlo:
        z_t = (spread_t - media_móvil_t) / std_móvil_t

    El z-score nos dice cuántas desviaciones estándar está el spread
    alejado de su media. Como el spread DEBE regresar a la media
    (por cointegración), un z-score extremo es una señal de trading.

    Usamos medias y std MÓVILES (últimos `window` días) en vez de
    históricas fijas, para adaptarnos a cambios graduales en el spread.

    Lógica de señales (Gatev et al. 2006):

        z < -2  →  Long spread: spread muy bajo, va a subir
                   Acción: COMPRAR Visa, VENDER Mastercard

        z > +2  →  Short spread: spread muy alto, va a bajar
                   Acción: VENDER Visa, COMPRAR Mastercard

        |z| < 0.5 → Spread regresó a la media → CERRAR posición

        |z| > 3  → Stop-loss: algo raro ocurrió → CERRAR posición

    Convención:
        position = +1 → Long spread
        position = -1 → Short spread
        position =  0 → Sin posición

    Referencia: Gatev, Goetzmann & Rouwenhorst (2006) RFS 19(3):797-827
    '''
    media  = spread.rolling(window).mean()
    std    = spread.rolling(window).std()
    zscore = (spread - media) / std

    posicion  = 0
    posiciones = []

    for z in zscore:
        if np.isnan(z):
            posiciones.append(0)
            continue

        # Sin posición: buscamos entrada
        if posicion == 0:
            if z < -entry_z:
                posicion = 1    # Spread bajo → Long
            elif z > entry_z:
                posicion = -1   # Spread alto → Short

        # En Long: buscamos salida
        elif posicion == 1:
            if z > -exit_z or z > stop_z:  #Cerramos posición
                posicion = 0

        # En Short: buscamos salida
        elif posicion == -1:
            if z < exit_z or z > stop_z:
                posicion = 0

        posiciones.append(posicion)

    senales = pd.DataFrame({
        'spread'   : spread,    # variable inicial
        'media'    : media,     # equilibrio
        'std'      : std,       # volatilidad
        'zscore'   : zscore,    # señal
        'banda_sup': media + entry_z * std, # extremos visuales
        'banda_inf': media - entry_z * std, #extremos visuales
        'position' : posiciones # decisión final
    })

    n_long  = (senales['position'] == 1).sum()
    n_short = (senales['position'] == -1).sum()
    print(f'\n Señales generadas')
    print(f' Días en Long: {n_long}  ({100*n_long/len(senales):.1f}%)')
    print(f' Días en Short: {n_short}  ({100*n_short/len(senales):.1f}%)')

    return senales


class Backtester:
    '''
    Clase para backtesting de estrategias de pairs trading.
    '''

    def __init__(self, prices, senales, beta):
        '''
        Parameters
        prices  : pd.DataFrame  — precios históricos (columnas = tickers)
        senales : pd.DataFrame  — debe contener columna 'position' (+1, -1, 0)
        beta    : float         — coeficiente de cobertura del spread
        '''
        self.prices     = prices
        self.senales    = senales
        self.beta       = beta
        self.resultados = None

    # Backtest
    def backtest(self):
        '''
        Simula el desempeño histórico de la estrategia.

        CÓMO FUNCIONA:
        Cada día, si estamos en Long (+1):
            Ganamos si Visa sube más que β * Mastercard
            Perdemos si Visa sube menos que β * Mastercard

        El retorno diario del spread es:
            r_spread = r_Visa - β * r_Mastercard

        Multiplicamos por la posición (+1 o -1) para obtener el PnL.

        SESGO DE ANTICIPACIÓN (look-ahead bias):
        Las señales del día t se ejecutan al día t+1 (shift de 1 día).
        '''
        ret_y = self.prices[TICKER_Y].pct_change()
        ret_x = self.prices[TICKER_X].pct_change()

        retorno_spread = ret_y - self.beta * ret_x

        pos = self.senales['position'].shift(1)

        pnl_bruto = pos * retorno_spread
        cambio    = pos.diff().abs()
        pnl_neto  = pnl_bruto - cambio * COST

        self.resultados = pd.DataFrame({
            'pnl_bruto'  : pnl_bruto,
            'pnl_neto'   : pnl_neto,
            'acum_bruto' : (1 + pnl_bruto.fillna(0)).cumprod(),
            'acum_neto'  : (1 + pnl_neto.fillna(0)).cumprod(),
            'position'   : pos
        })

        return self.resultados

    # Métricas
    def metricas(self, rf = 0.05):
        '''
        Calcula métricas estándar para evaluar la estrategia.
        Requiere haber ejecutado backtest() previamente.
        '''
        if self.resultados is None:
            raise RuntimeError("Ejecuta backtest() antes de llamar a metricas().")

        neto = self.resultados['pnl_neto'].dropna()
        dias = 252

        retorno_total = self.resultados['acum_neto'].iloc[-1] - 1
        retorno_anual = (1 + retorno_total) ** (dias / len(neto)) - 1
        volatilidad   = neto.std() * np.sqrt(dias)
        sharpe        = (retorno_anual - rf) / volatilidad if volatilidad > 0 else 0

        acum     = self.resultados['acum_neto']
        pico     = acum.cummax()
        drawdown = (acum - pico) / pico
        max_dd   = drawdown.min()

        en_pos   = neto[self.resultados['position'].shift(1) != 0]
        win_rate = (en_pos > 0).sum() / len(en_pos) if len(en_pos) > 0 else 0
        n_trades = int((self.resultados['position'].diff().abs() > 0).sum())

        print(f' MÉTRICAS')
        print(f' Retorno Total : {retorno_total:.2%}')
        print(f' Retorno Anualizado : {retorno_anual:.2%}')
        print(f' Volatilidad Anualizada : {volatilidad:.2%}')
        print(f' Sharpe Ratio : {sharpe:.4f}')
        print(f' Max Drawdown : {max_dd:.2%}')
        print(f' Win Rate : {win_rate:.2%}')
        print(f' Número de Trades : {n_trades}')

# GRÁFICOS

def graficar(prices, senales, resultados, ticker_y, ticker_x):
    '''
    4 paneles:
        1. Precios normalizados de ambos activos
        2. Spread y bandas de entrada/salida
        3. Z-score con señales coloreadas
        4. PnL acumulado bruto vs neto
    '''
    fig, axes = plt.subplots(4, 1, figsize=(14, 14))
    fig.suptitle(f'Pairs Trading: {ticker_y} vs {ticker_x}', fontsize=14, fontweight='bold')

    # Panel 1: Precios normalizados
    ax = axes[0]
    norm = prices[[ticker_y, ticker_x]] / prices[[ticker_y, ticker_x]].iloc[0] * 100
    ax.plot(norm[ticker_y], label=ticker_y, color='steelblue', linewidth=1.5)
    ax.plot(norm[ticker_x], label=ticker_x, color='darkorange', linewidth=1.5)
    ax.set_title('Precios Normalizados (Base 100)')
    ax.legend(); ax.grid(alpha=0.3)

    # Panel 2: Spread y bandas
    ax = axes[1]
    ax.plot(senales['spread'], color='purple', alpha=0.8, linewidth=1, label='Spread')
    ax.plot(senales['media'],  color='black',  alpha=0.6, linewidth=1, linestyle='--', label='Media móvil')
    ax.fill_between(senales.index, senales['banda_sup'], senales['banda_inf'],
                    alpha=0.12, color='gray', label=f'Bandas ±{ENTRY_Z}σ')
    ax.set_title('Spread y Bandas de Bollinger')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Panel 3: Z-score con señales
    ax = axes[2]
    ax.plot(senales['zscore'], color='teal', alpha=0.8, linewidth=1, label='Z-score')
    ax.axhline( ENTRY_Z, color='red',   linestyle='--', alpha=0.7, label=f'±{ENTRY_Z} entrada')
    ax.axhline(-ENTRY_Z, color='red',   linestyle='--', alpha=0.7)
    ax.axhline( EXIT_Z,  color='green', linestyle=':',  alpha=0.7, label=f'±{EXIT_Z} salida')
    ax.axhline(-EXIT_Z,  color='green', linestyle=':',  alpha=0.7)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.fill_between(senales.index, senales['zscore'].min(), senales['zscore'].max(),
                    where=(senales['position'] == 1),  color='blue', alpha=0.1, label='Long')
    ax.fill_between(senales.index, senales['zscore'].min(), senales['zscore'].max(),
                    where=(senales['position'] == -1), color='red',  alpha=0.1, label='Short')
    ax.set_title('Z-score y Señales de Trading')
    ax.legend(fontsize=9, ncol=3); ax.grid(alpha=0.3)

    # Panel 4: PnL acumulado
    ax = axes[3]
    ax.plot(resultados['acum_bruto'], color='gray',      alpha=0.6, linewidth=1.2, label='Bruto')
    ax.plot(resultados['acum_neto'],  color='darkgreen', linewidth=2,              label='Neto (con costos)')
    ax.axhline(1, color='black', linewidth=0.5, linestyle='--')
    ax.fill_between(resultados.index, resultados['acum_neto'], 1,
                    where=(resultados['acum_neto'] >= 1), alpha=0.1, color='green')
    ax.fill_between(resultados.index, resultados['acum_neto'], 1,
                    where=(resultados['acum_neto'] < 1),  alpha=0.1, color='red')
    ax.set_title('PnL Acumulado')
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('pairs_trading_V_MA_simple.png', dpi=150, bbox_inches='tight')
    plt.show()
print(f' PARES TRADING — {TICKER_Y} vs {TICKER_X}')
print(f' Período: {START} → {END}')

# 1. Datos
prices = get_data([TICKER_Y, TICKER_X], START, END)

# 2. ADF — ambas series deben ser I(1)
print(f'\nPASO 2: Tests ADF (esperamos p > 0.05 en Y y X).')
es_estac_y = adf_test(prices[TICKER_Y], TICKER_Y)
es_estac_x = adf_test(prices[TICKER_X], TICKER_X)

if es_estac_y or es_estac_x:
    print(f'\n Una o ambas series parecen I(0). Revisar el par.')

# 3. Hedge ratio y spread
print(f'\nPASO 3: Hedge Ratio y Spread')
beta, alpha, spread = hedge_ratio_ols(prices[TICKER_Y], prices[TICKER_X])

# 4. Cointegración
print(f'\n PASO 4: Test de Cointegración ')
cointegradas, pval = engle_granger_test(prices[TICKER_Y], prices[TICKER_X])

if not cointegradas:
    print(f'\n Par no cointegrado. Considera otro período o par.')

# 5. Confirmar que el spread es I(0)
print(f'\nPASO 5: ADF sobre el spread (esperamos p < 0.05)')
adf_test(spread, 'Spread')

# 6. Velocidad de reversión (Ornstein-Uhlenbeck)
print(f'\nPASO 6: Velocidad de Reversión (OU)')
kappa, half_life = ornstein_uhlenbeck(spread)

# 7. Señales
print(f'\nPASO 7: Señales de Trading')
senales = generar_senales(spread, WINDOW, ENTRY_Z, EXIT_Z, STOP_Z)

# 8. Backtest
print(f'\nPASO 8: Backtest')
bt = Backtester(prices=prices, senales=senales, beta=beta)
resultados = bt.backtest()
bt.metricas()

# 9. Gráficos
print(f'\nPASO 10: Gráficos')
graficar(prices, senales, resultados, TICKER_Y, TICKER_X)

print(f'Análisis finalizado.')

#Conclusiones
1. A partir de los resultados obtenidos, se puede decir que sí existe una relación de largo plazo entre los activos analizados. Esto quiere decir que, aunque cada uno tenga movimientos propios en ciertos momentos, en general tienden a comportarse de forma similar con el tiempo. Por eso, en teoría, tiene sentido intentar aplicar una estrategia de pares con ellos.


2. También se observa que el spread entre ambos es estable y tiende a volver a su punto medio. Es decir, cuando uno se separa del otro, esa diferencia no dura para siempre, sino que eventualmente se corrige. Sin embargo, este proceso no es tan rápido como se esperaría, lo que hace que las oportunidades de aprovechar esas correcciones no aparezcan con mucha frecuencia.


3. Por otro lado, la relación entre los activos es bastante fuerte desde el punto de vista estadístico, lo cual respalda el modelo en términos teóricos. Aun así, cuando se mira el desempeño real de la estrategia, los resultados no son buenos, ya que se obtienen rendimientos negativos tanto en el total como en el análisis anual.


4. En cuanto al riesgo, aunque la estrategia no presenta una volatilidad muy alta, sí tiene caídas importantes que no logran compensarse con ganancias. Esto hace que, en términos generales, no sea atractiva, ya que el riesgo que se asume no se ve reflejado en buenos resultados.


5. Finalmente, la estrategia tampoco resulta muy efectiva en la práctica, ya que gana menos veces de las que pierde y además genera pocas operaciones. En conjunto, todo esto muestra que, aunque la idea funciona bien en teoría, en la práctica no logra ser rentable en este caso.
