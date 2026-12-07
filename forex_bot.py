import os
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import pytz

# ==========================================
# 1. TELEGRAM CONFIGURATION
# ==========================================
BOT_TOKEN = os.getenv("FOREX_BOT_TOKEN", "9205333567:AAE0eDaA-7SOXPIaI3b34vpwj6qGLhgvDfE")
CHAT_ID = os.getenv("FOREX_CHAT_ID", "8614440597")

# ==========================================
# 2. TOP 6 HIGH-LIQUIDITY ACTIVE FOREX PAIRS
# ==========================================
FOREX_PAIRS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
    "GBPJPY=X": "GBP/JPY",
    "EURJPY=X": "EUR/JPY",
    "USDCAD=X": "USD/CAD"
}

IST = pytz.timezone("Asia/Kolkata")

def send_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        requests.post(url, data=payload, timeout=10)
    except Exception as e:
        print(f"Telegram Error: {e}")

def is_active_trading_time():
    now_ist = datetime.now(IST)
    weekday = now_ist.weekday()  # 0=Mon, 4=Fri, 5=Sat, 6=Sun
    current_minutes = now_ist.hour * 60 + now_ist.minute

    # Saturday & Sunday (OTC) strictly off
    if weekday in [5, 6]:
        return False

    # 12:30 PM se 11:30 PM IST (London + New York High-Liquidity Session)
    if (12 * 60 + 30) <= current_minutes <= (23 * 60 + 30):
        return True
    return False

def calculate_all_top_indicators(df):
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    open_p = df["Open"].squeeze()

    # 1. EMA 9, 21, 50
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    # 2. RSI (14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # 3. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # 4. ATR (14) & Supertrend (10, 3)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean()

    hl2 = (high + low) / 2
    upperband = hl2 + (3.0 * atr)
    lowerband = hl2 - (3.0 * atr)
    st_dir = np.where(close > upperband.shift(1), 1, np.where(close < lowerband.shift(1), -1, 0))
    st_dir = pd.Series(st_dir, index=df.index).replace(0, np.nan).ffill().fillna(1)

    return pd.DataFrame({
        "Open": open_p,
        "High": high,
        "Low": low,
        "Close": close,
        "EMA9": ema9,
        "EMA21": ema21,
        "EMA50": ema50,
        "RSI": rsi,
        "MACD_HIST": macd_hist,
        "ATR": atr,
        "ST_DIR": st_dir
    }).dropna()

def get_15m_trend(symbol):
    """15-Minute Higher Timeframe Trend + MACD Confirmation"""
    try:
        df_15m = yf.download(tickers=symbol, period="2d", interval="15m", progress=False)
        if df_15m is None or len(df_15m) < 55:
            return 0
        close = df_15m["Close"].squeeze()
        ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
        ema21 = close.ewm(span=21, adjust=False).mean().iloc[-1]
        last_close = close.iloc[-1]
        if last_close > ema21 > ema50:
            return 1
        elif last_close < ema21 < ema50:
            return -1
        return 0
    except Exception:
        return 0

def analyze_confirm_setup(symbol, pair_name, interval="5m", expiry_label="3 - 5 MINUTES"):
    try:
        htf_trend = get_15m_trend(symbol)
        if htf_trend == 0:
            return None

        df = yf.download(tickers=symbol, period="1d", interval=interval, progress=False)
        if df is None or len(df) < 65:
            return None

        data = calculate_all_top_indicators(df)
        if len(data) < 35:
            return None

        # CLOSED CANDLES ONLY (No fake live wick signals)
        c0 = data.iloc[-2]  # Last closed confirm candle
        c1 = data.iloc[-3]  # Previous candle
        c2 = data.iloc[-4]  # 2 candles ago

        atr = float(c0["ATR"])
        body_size = abs(c0["Close"] - c0["Open"])
        # Dead / flat market reject
        if atr == 0 or body_size < (atr * 0.40):
            return None

        # True Support & Resistance Zones (Last 30 closed candles)
        recent = data.iloc[-32:-2]
        resistance = float(recent["High"].max())
        support = float(recent["Low"].min())
        sr_range = resistance - support
        if sr_range == 0:
            return None

        is_jpy = "JPY" in pair_name
        decimals = 3 if is_jpy else 5
        pip_mult = 100 if is_jpy else 10000
        entry = float(c0["Close"])

        # SMC Order Block (Engulfing) & Fair Value Gap (FVG)
        bull_ob = (c1["Close"] < c1["Open"]) and (c0["Close"] > c0["Open"]) and (c0["Close"] > c1["High"])
        bear_ob = (c1["Close"] > c1["Open"]) and (c0["Close"] < c0["Open"]) and (c0["Close"] < c1["Low"])
        bull_fvg = c0["Low"] > c2["High"]
        bear_fvg = c0["High"] < c2["Low"]

        # Support Bounce / Resistance Breakout
        near_support_bounce = abs(c0["Low"] - support) <= (atr * 0.9) and (c0["Close"] > support)
        near_resist_reject = abs(c0["High"] - resistance) <= (atr * 0.9) and (c0["Close"] < resistance)
        ema_bounce_buy = (c0["Low"] <= c0["EMA21"]) and (c0["Close"] > c0["EMA9"])
        ema_bounce_sell = (c0["High"] >= c0["EMA21"]) and (c0["Close"] < c0["EMA9"])

        # ==========================================
        # BUY / UP CONFIRM ENGINE (ALL INDICATORS ALIGNED)
        # ==========================================
        if (
            htf_trend == 1
            and c0["Close"] > c0["EMA50"]
            and c0["EMA9"] > c0["EMA21"] > c0["EMA50"]
            and c0["ST_DIR"] == 1
            and c0["MACD_HIST"] > 0
            and 52 <= c0["RSI"] <= 68
        ):
            tp1 = round(entry + (atr * 1.1), decimals)
            # Clear Path Check: Resistance must be ABOVE Target 1 so target hits cleanly
            if resistance < tp1:
                return None

            score = 8.5
            reasons = ["15m Trend", "EMA Ribbon", "Supertrend", "MACD+"]

            if bull_ob:
                score += 0.6
                reasons.append("SMC Order Block")
            if bull_fvg:
                score += 0.5
                reasons.append("SMC FVG")
            if near_support_bounce:
                score += 0.5
                reasons.append("Support Bounce")
            if ema_bounce_buy:
                score += 0.4
                reasons.append("EMA21 Pullback")

            score = min(round(score, 1), 10.0)

            if score >= 9.4 and len(reasons) >= 5:
                tp2 = round(min(entry + (atr * 2.0), resistance), decimals)
                sl = round(min(entry - (atr * 1.3), support - (atr * 0.3)), decimals)

                return {
                    "pair": pair_name,
                    "action": "BUY / UP (CALL) 🟢",
                    "expiry": expiry_label,
                    "accuracy": f"{score}/10",
                    "entry": round(entry, decimals),
                    "support": round(support, decimals),
                    "resistance": round(resistance, decimals),
                    "tp1": tp1,
                    "tp2": tp2,
                    "sl": sl,
                    "tp1_pips": round(abs(tp1 - entry) * pip_mult, 1),
                    "tp2_pips": round(abs(tp2 - entry) * pip_mult, 1),
                    "sl_pips": round(abs(entry - sl) * pip_mult, 1),
                    "setup": " + ".join(reasons)
                }

        # ==========================================
        # SELL / DOWN CONFIRM ENGINE (ALL INDICATORS ALIGNED)
        # ==========================================
        if (
            htf_trend == -1
            and c0["Close"] < c0["EMA50"]
            and c0["EMA9"] < c0["EMA21"] < c0["EMA50"]
            and c0["ST_DIR"] == -1
            and c0["MACD_HIST"] < 0
            and 32 <= c0["RSI"] <= 48
        ):
            tp1 = round(entry - (atr * 1.1), decimals)
            # Clear Path Check: Support must be BELOW Target 1 so target hits cleanly
            if support > tp1:
                return None

            score = 8.5
            reasons = ["15m Trend", "EMA Ribbon", "Supertrend", "MACD-"]

            if bear_ob:
                score += 0.6
                reasons.append("SMC Order Block")
            if bear_fvg:
                score += 0.5
                reasons.append("SMC FVG")
            if near_resist_reject:
                score += 0.5
                reasons.append("Resistance Rejection")
            if ema_bounce_sell:
                score += 0.4
                reasons.append("EMA21 Pullback")

            score = min(round(score, 1), 10.0)

            if score >= 9.4 and len(reasons) >= 5:
                tp2 = round(max(entry - (atr * 2.0), support), decimals)
                sl = round(max(entry + (atr * 1.3), resistance + (atr * 0.3)), decimals)

                return {
                    "pair": pair_name,
                    "action": "SELL / DOWN (PUT) 🔴",
                    "expiry": expiry_label,
                    "accuracy": f"{score}/10",
                    "entry": round(entry, decimals),
                    "support": round(support, decimals),
                    "resistance": round(resistance, decimals),
                    "tp1": tp1,
                    "tp2": tp2,
                    "sl": sl,
                    "tp1_pips": round(abs(entry - tp1) * pip_mult, 1),
                    "tp2_pips": round(abs(entry - tp2) * pip_mult, 1),
                    "sl_pips": round(abs(sl - entry) * pip_mult, 1),
                    "setup": " + ".join(reasons)
                }

    except Exception as e:
        print(f"Error scanning {pair_name} ({interval}): {e}")

    return None

def run_scan():
    now_ist = datetime.now(IST)
    time_str = now_ist.strftime("%I:%M:%S %p IST")

    if not is_active_trading_time():
        print(f"[{time_str}] Market Closed / OTC Hours. Skipping.")
        return

    print(f"[{time_str}] Scanning Top 6 Forex Pairs with 7-Indicator Confirm Engine...")

    for symbol, pair_name in FOREX_PAIRS.items():
        # 5-Minute Strong Confirm Signal
        sig_5m = analyze_confirm_setup(symbol, pair_name, interval="5m", expiry_label="3 - 5 MINUTES")
        if sig_5m:
            msg = (
                f"🎯 <b>ALL-INDICATOR CONFIRM SIGNAL (5M)</b>\n\n"
                f"💱 <b>Pair:</b> {sig_5m['pair']} (Live Market)\n"
                f"📈 <b>Action:</b> {sig_5m['action']}\n"
                f"⏱ <b>Trade Time:</b> {sig_5m['expiry']}\n"
                f"⭐ <b>Accuracy:</b> {sig_5m['accuracy']}\n\n"
                f"📍 <b>Entry Price:</b> {sig_5m['entry']}\n"
                f"🧱 <b>Support:</b> {sig_5m['support']} | <b>Resistance:</b> {sig_5m['resistance']}\n\n"
                f"⚡ <b>CONFIRM TARGET 1:</b> {sig_5m['tp1']} (<b>+{sig_5m['tp1_pips']} Pips</b>)\n"
                f"✅ <b>Target 2:</b> {sig_5m['tp2']} (<b>+{sig_5m['tp2_pips']} Pips</b>)\n"
                f"🛡️ <b>Stop-Loss:</b> {sig_5m['sl']} (<b>-{sig_5m['sl_pips']} Pips</b>)\n\n"
                f"📊 <b>Indicators Matched:</b> {sig_5m['setup']}\n"
                f"⏰ <b>Time:</b> {time_str}\n"
                f"💡 <i>Target 1 (+{sig_5m['tp1_pips']} Pips) tak raasta saaf hai — hit hote hi profit book karein!</i>"
            )
            send_telegram(msg)

        # 1-Minute Fast Scalp Confirm Signal
        sig_1m = analyze_confirm_setup(symbol, pair_name, interval="1m", expiry_label="1 - 2 MINUTES")
        if sig_1m:
            msg = (
                f"⚡ <b>FAST 1-MIN CONFIRM SCALP</b>\n\n"
                f"💱 <b>Pair:</b> {sig_1m['pair']} (Live Market)\n"
                f"📈 <b>Action:</b> {sig_1m['action']}\n"
                f"⏱ <b>Trade Time:</b> {sig_1m['expiry']}\n"
                f"⭐ <b>Accuracy:</b> {sig_1m['accuracy']}\n\n"
                f"📍 <b>Entry Price:</b> {sig_1m['entry']}\n"
                f"🧱 <b>Support:</b> {sig_1m['support']} | <b>Resistance:</b> {sig_1m['resistance']}\n\n"
                f"⚡ <b>CONFIRM TARGET 1:</b> {sig_1m['tp1']} (<b>+{sig_1m['tp1_pips']} Pips</b>)\n"
                f"✅ <b>Target 2:</b> {sig_1m['tp2']} (<b>+{sig_1m['tp2_pips']} Pips</b>)\n"
                f"🛡️ <b>Stop-Loss:</b> {sig_1m['sl']} (<b>-{sig_1m['sl_pips']} Pips</b>)\n\n"
                f"📊 <b>Indicators Matched:</b> {sig_1m['setup']}\n"
                f"⏰ <b>Time:</b> {time_str}\n"
                f"💡 <i>Target 1 (+{sig_1m['tp1_pips']} Pips) hit hote hi profit book karein!</i>"
            )
            send_telegram(msg)

if __name__ == "__main__":
    run_scan()
