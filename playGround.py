import os
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# ===========================
# Tunable strategy parameters
# ===========================
YEAR_RANGE_DESCRIPTION = "2014–2025"
DEEP_DISCOUNT = 0.15
MA_LONG = 100
MA_SHORT = 50
RSI_PERIOD = 14
RSI_OVERSOLD = 40
RSI_OVERBOUGHT = 75
RSI_BULLISH_LEVEL = 45
HOLD_MAX_BARS = 50

DATA_DIR = "yahooStockData"
PLOTS_DIR = "plots"


# -------------------------
# Indicators / helper utils
# -------------------------
def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)

    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down
    rsi = 100 - (100 / (1 + rs))
    return rsi


def select_serial_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return trades_df.copy()

    df = trades_df.copy()
    df["Buy Date"] = pd.to_datetime(df["Buy Date"])
    df["Sell Date"] = pd.to_datetime(df["Sell Date"])
    df = df.sort_values(["Buy Date", "Sell Date"]).reset_index(drop=True)

    kept = []
    last_sell = None
    for _, row in df.iterrows():
        if last_sell is None or row["Buy Date"] > last_sell:
            kept.append(row)
            last_sell = row["Sell Date"]

    return pd.DataFrame(kept)


def ensure_dirs():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs("output", exist_ok=True)


# -------------------------
# Core backtest per-year
# -------------------------
def stock_strategy(year: int) -> float:
    ensure_dirs()
    results = []

    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")]
    print(f"\n📊 Processing {len(files)} tickers for {year}...")

    for filename in tqdm(files, desc=f"Year {year}", unit="file"):
        path = os.path.join(DATA_DIR, filename)
        ticker = os.path.splitext(filename)[0]

        try:
            df = pd.read_csv(path, skiprows=lambda x: x == 1)
        except Exception as e:
            tqdm.write(f"⚠️ {ticker}: read error -> {e}")
            continue

        col_ok = {"Date", "Close"}.issubset(df.columns)
        if not col_ok:
            tqdm.write(f"⚠️ {ticker}: missing required columns; skipping.")
            continue

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df[df["Close"] > 0].dropna(subset=["Close"])

        df["MA_LONG"] = df["Close"].rolling(MA_LONG, min_periods=MA_LONG).mean()
        df["MA_SHORT"] = df["Close"].rolling(MA_SHORT, min_periods=MA_SHORT).mean()
        df["RSI"] = rsi_wilder(df["Close"], RSI_PERIOD)

        year_df = df[df["Date"].dt.year == year].copy()
        if year_df.empty:
            continue

        holding = False
        buy_price = None
        buy_idx = None
        pct_below = None

        for i in range(1, len(year_df)):
            row = year_df.iloc[i]
            prev = year_df.iloc[i - 1]

            date = row["Date"]
            close = row["Close"]
            maL = row["MA_LONG"]
            maS = row["MA_SHORT"]
            rsi = row["RSI"]
            rsi_prev = prev["RSI"]

            if pd.isna(maL) or pd.isna(maS) or pd.isna(rsi) or pd.isna(rsi_prev):
                continue

            deep_value = (close <= (1 - DEEP_DISCOUNT) * maL) or (prev["MA_SHORT"] < prev["MA_LONG"] and maS > maL)
            ma_short_up = maS > prev["MA_SHORT"]
            swing_rejection = (rsi_prev < RSI_OVERSOLD) and (rsi > rsi_prev) and (rsi > RSI_OVERSOLD)
            bullish_swing = (rsi_prev <= RSI_BULLISH_LEVEL) and (rsi > RSI_BULLISH_LEVEL)

            if (not holding) and ma_short_up and (swing_rejection or bullish_swing):
                if close <= (1 - DEEP_DISCOUNT) * maL:
                    buy_weight = 1.0
                elif close <= (1 - 0.10) * maL:
                    buy_weight = 0.5
                elif close <= (1 - 0.05) * maL:
                    buy_weight = 0.25
                else:
                    continue
                holding = True
                buy_price = close
                buy_idx = i
                pct_below = (1 - close / maL) * 100 * buy_weight

            if holding:
                held_bars = i - buy_idx
                exit_cross = close > maL
                exit_rsi = rsi > RSI_OVERBOUGHT
                exit_time = held_bars > HOLD_MAX_BARS
                exit_eoy = (i == len(year_df) - 1)
                exit_profit = (close / buy_price - 1) > 0.10

                if exit_cross or exit_rsi or exit_time or exit_eoy or exit_profit:
                    sell_price = close
                    pct_gain = (sell_price / buy_price - 1) * 100
                    if pct_gain < -20:
                        pct_gain = -20

                    results.append({
                        "Ticker": ticker,
                        "Buy Date": year_df.iloc[buy_idx]["Date"].date(),
                        "Buy Price": round(float(buy_price), 4),
                        "% Below MA100": round(float(pct_below), 2),
                        "Sell Date": date.date(),
                        "Sell Price": round(float(sell_price), 4),
                        "% Gain": round(float(pct_gain), 4),
                        "Holding Days": int(held_bars)
                    })
                    holding = False

        if any(r["Ticker"] == ticker for r in results):
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
            
            # ---- PRICE CHART ----
            ax1.plot(year_df["Date"], year_df["Close"], label="Close", color="black", linewidth=1.2)
            ax1.plot(year_df["Date"], year_df["MA_SHORT"], label=f"{MA_SHORT}-Day MA", color="blue", linewidth=1.1)
            ax1.plot(year_df["Date"], year_df["MA_LONG"], label=f"{MA_LONG}-Day MA", color="orange", linewidth=1.1)
            
            for r in [r for r in results if r["Ticker"] == ticker]:
                ax1.axvline(pd.to_datetime(r["Buy Date"]), linestyle="--", color="green", alpha=0.7)
                ax1.axvline(pd.to_datetime(r["Sell Date"]), linestyle="--", color="red", alpha=0.7)
            
            ax1.set_title(f"{ticker} — {year}")
            ax1.legend()
            ax1.grid(alpha=0.3)
            
            # ---- RSI CHART ----
            ax2.plot(year_df["Date"], year_df["RSI"], color="purple", linewidth=1.0, label="RSI")
            ax2.axhline(RSI_OVERSOLD, color="green", linestyle="--", alpha=0.5, label=f"Oversold ({RSI_OVERSOLD})")
            ax2.axhline(RSI_OVERBOUGHT, color="red", linestyle="--", alpha=0.5, label=f"Overbought ({RSI_OVERBOUGHT})")
            ax2.axhline(RSI_BULLISH_LEVEL, color="orange", linestyle="--", alpha=0.4, label=f"Bullish ({RSI_BULLISH_LEVEL})")
            ax2.set_ylim(0, 100)
            ax2.set_ylabel("RSI")
            ax2.legend()
            ax2.grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, f"{ticker}_{year}.png"), bbox_inches="tight")
            plt.close()

    if results:
        df_res = pd.DataFrame(results).sort_values("Buy Date")
        csv_name = f"{year}_perf.csv"
        df_res.to_csv(csv_name, index=False)

        serial = select_serial_trades(df_res)
        capital = 1.0
        for g in serial["% Gain"]:
            capital *= (1 + g / 100)
        compounded = (capital - 1) * 100

        with open(csv_name, "a", encoding="utf-8") as f:
            f.write(f"\nFinished processing year {year}. Compounded gain: {compounded:.2f}%\n")
            f.write(f"Serial trades used: {len(serial)} of {len(df_res)} total trades\n")

        with open("results.txt", "a", encoding="utf-8") as f:
            f.write(f"Finished processing year {year}. Compounded gain: {compounded:.2f}%\n")

        return float(compounded)
    else:
        with open("results.txt", "a", encoding="utf-8") as f:
            f.write(f"Finished processing year {year}. Compounded gain: 0.00%\n")
        return 0.0


# -------------------------
# Boilerplate headers
# -------------------------
def write_intro():
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("=== S&P 500 RSI Swing Rejection + Bullish Swing + Moving-Average Strategy ===\n\n")
        f.write("Strategy Description:\n")
        f.write(
            f"We buy when Close is {int(DEEP_DISCOUNT*100)}% below the {MA_LONG}-day MA, "
            f"the {MA_SHORT}-day MA is rising, and either RSI shows a swing rejection "
            f"(rising after being < {RSI_OVERSOLD}) or a bullish swing (crossing above {RSI_BULLISH_LEVEL}).\n"
            f"We sell when Close > {MA_LONG}-day MA, RSI > {RSI_OVERBOUGHT}, "
            f"more than {HOLD_MAX_BARS} trading days have elapsed, or year-end.\n\n"
        )
        f.write("=" * 80 + "\n\n")



# ==========================================================
# 📊 Generate Per-Ticker Results Overview After Full Run
# ==========================================================
def generate_results_overview_from_outputs(output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    all_files = [f for f in os.listdir() if f.endswith("_perf.csv")]
    if not all_files:
        print("⚠️ No *_perf.csv files found — run the full backtest first.")
        return

    yearly_data = []
    for csv in all_files:
        try:
            year = int(csv.split("_")[0])
            df = pd.read_csv(csv, on_bad_lines="skip")

            if "% Gain" not in df.columns:
                continue

            # Clean numeric columns
            df["% Gain"] = pd.to_numeric(df["% Gain"], errors="coerce")
            df["Holding Days"] = pd.to_numeric(df.get("Holding Days", pd.Series(dtype=float)), errors="coerce")
            df = df.dropna(subset=["% Gain"])
            if df.empty:
                continue

            avg_ret = float(df["% Gain"].mean())
            avg_hold = float(df["Holding Days"].mean()) if "Holding Days" in df.columns else 0.0
            trades = int(len(df))

            # ✅ Compound only the serial (non-overlapping) trades
            serial = select_serial_trades(df)
            serial = serial.dropna(subset=["% Gain"])
            capital = 1.0
            for g in serial["% Gain"]:
                capital *= (1 + g / 100)
            total = float((capital - 1) * 100)

            yearly_data.append({
                "year": year,
                "avg_ret": avg_ret,
                "avg_hold": avg_hold,
                "trades": trades,
                "serial_trades": len(serial),
                "total": total
            })
        except Exception as e:
            print(f"⚠️ Error parsing {csv}: {e}")
            continue

    if not yearly_data:
        print("⚠️ No valid trade data found to build summary.")
        return

    # Sort by ascending year
    yearly_data = sorted(yearly_data, key=lambda x: x["year"])
    out_path = os.path.join(output_dir, "results_overview.txt")

    # Calculate cumulative growth
    cumulative_growth = []
    cumulative_capital = 1.0
    for d in yearly_data:
        cumulative_capital *= (1 + d["total"] / 100)
        cumulative_growth.append((cumulative_capital - 1) * 100)

    for i, d in enumerate(yearly_data):
        d["cumulative_growth"] = cumulative_growth[i]

    # 🧾 Write plain text summary
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Backtest Results Overview\n")
        f.write("-" * 60 + "\n")
        for d in yearly_data:
            f.write(
                f"Year: {d['year']} | "
                f"AvgRet: {d['avg_ret']:+.2f}% | "
                f"AvgHold: {d['avg_hold']:.1f}d | "
                f"Trades: {d['trades']} | "
                f"Serial Used: {d['serial_trades']} | "
                f"Total: {d['total']:+.2f}% | "
                f"Cumulative: {d['cumulative_growth']:+.2f}%\n"
            )

    # 📈 Plot performance
    years = [d["year"] for d in yearly_data]
    comp = [1 + (d["cumulative_growth"] / 100) for d in yearly_data]

    plt.figure(figsize=(8, 5))
    plt.plot(years, comp, marker="o", linewidth=2)
    plt.title("Cumulative Performance by Year (Serial Compounded)")
    plt.xlabel("Year")
    plt.ylabel("Growth (×)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "performance.png"))
    plt.close()

    # 💾 Write Excel summary with numeric values
    try:
        df_summary = pd.DataFrame(yearly_data)
        df_summary = df_summary[["year", "avg_ret", "avg_hold", "trades", "serial_trades", "total", "cumulative_growth"]]
        excel_path = os.path.join(output_dir, "compounding_summary.xlsx")
        df_summary.to_excel(excel_path, index=False, float_format="%.2f")
        print(f"📊 Saved Excel summary at {excel_path}")
    except Exception as e:
        print(f"⚠️ Could not export Excel summary: {e}")

    print(f"📄 Saved {out_path} and performance.png")
