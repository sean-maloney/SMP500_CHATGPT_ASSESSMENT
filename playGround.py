#These imports bring in the libraries used:
#os handles folders and file paths.
#pandas manages CSV data.
#matplotlib makes charts.
#tqdm adds progress bars for long loops.
#numpy helps with math operations.
import os
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# ===========================
# Tunable strategy parameters
# ===========================
#These are the strategy parameters that control how trades are triggered:
#We backtest between 2014–2025.
#DEEP_DISCOUNT: how far below the 100-day moving average the price must fall to qualify as “discounted.”
#MA_LONG and MA_SHORT: long and short moving averages.
#RSI_PERIOD: period used for RSI calculation.
#RSI_OVERSOLD: RSI level considered oversold (potential buy zone).
#RSI_OVERBOUGHT: RSI level considered overbought (potential sell zone).
#RSI_BULLISH_LEVEL: RSI level indicating bullish momentum.
#HOLD_MAX_BARS: maximum number of trading days to hold a stock before selling.
YEAR_RANGE_DESCRIPTION = "2014–2025"
DEEP_DISCOUNT = 0.10
MA_LONG = 100
MA_SHORT = 40
RSI_PERIOD = 14
RSI_OVERSOLD = 40
RSI_OVERBOUGHT = 70
RSI_BULLISH_LEVEL = 45
HOLD_MAX_BARS = 40

#Folders for input data (CSV files) and output plots
DATA_DIR = "yahooStockData"
PLOTS_DIR = "plots"


# -------------------------
# Indicators / helper utils
# -------------------------
#This function calculates the RSI (Relative Strength Index) using Wilder’s smoothing method:
#Finds price changes (delta).
#Separates upward and downward movements.
#Applies exponential smoothing to get average gains/losses.
#Computes RSI = 100 − (100 / (1 + RS)).
#Returns the RSI time series.
def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)

    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down
    rsi = 100 - (100 / (1 + rs))
    return rsi


#Checks if there are any trades. If none, return an empty DataFrame.
def select_serial_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return trades_df.copy()

#Creates a working copy of the trades DataFrame, converts buy/sell dates into date format, and sorts them chronologically.
    df = trades_df.copy()
    df["Buy Date"] = pd.to_datetime(df["Buy Date"])
    df["Sell Date"] = pd.to_datetime(df["Sell Date"])
    df = df.sort_values(["Buy Date", "Sell Date"]).reset_index(drop=True)


#This loop ensures we only keep non-overlapping trades:
#If a trade starts after the previous one ends, keep it.
#This ensures serial (one-at-a-time) trades for realistic compounding.
    kept = []
    last_sell = None
    for _, row in df.iterrows():
        if last_sell is None or row["Buy Date"] > last_sell:
            kept.append(row)
            last_sell = row["Sell Date"]
#Returns the cleaned serial-trades DataFrame.
    return pd.DataFrame(kept)

#Creates the folders for plots and output results if they don’t already exist.
def ensure_dirs():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs("output", exist_ok=True)


# -------------------------
# Core backtest per-year
# -------------------------
#Starts the backtest for one specific year (e.g., 2018).
#Makes sure folders exist and initializes an empty results list for trades.
def stock_strategy(year: int) -> float:
    ensure_dirs()
    results = []


    #Lists all stock data files (one per ticker symbol).
    #Prints progress info for the current year.
    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")]
    print(f"\n📊 Processing {len(files)} tickers for {year}...")


    #Loops through every stock CSV file using a progress bar.
    #Extracts the ticker name from the filename.
    for filename in tqdm(files, desc=f"Year {year}", unit="file"):
        path = os.path.join(DATA_DIR, filename)
        ticker = os.path.splitext(filename)[0]


        #Tries to load the CSV data.
        #If there’s an error (like missing columns), skips that ticker and logs the problem.
        try:
            df = pd.read_csv(path, skiprows=lambda x: x == 1)
        except Exception as e:
            tqdm.write(f"⚠️ {ticker}: read error -> {e}")
            continue

        #Ensures required columns (Date and Close) exist.
        #If not, skip this file.
        col_ok = {"Date", "Close"}.issubset(df.columns)
        if not col_ok:
            tqdm.write(f"⚠️ {ticker}: missing required columns; skipping.")
            continue


        #Cleans up the dataset:
        #Ensures date and close values are valid numbers.
        #Removes invalid or zero prices.
        #Sorts by date. 
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df[df["Close"] > 0].dropna(subset=["Close"])


        #Calculates:
        #The 100-day and 40-day moving averages.
        #The RSI for momentum signals.
        df["MA_LONG"] = df["Close"].rolling(MA_LONG, min_periods=MA_LONG).mean()
        df["MA_SHORT"] = df["Close"].rolling(MA_SHORT, min_periods=MA_SHORT).mean()
        df["RSI"] = rsi_wilder(df["Close"], RSI_PERIOD)

        #Filters data to only include the chosen year.
        #If there’s no data for that year, skip the ticker.
        year_df = df[df["Date"].dt.year == year].copy()
        if year_df.empty:
            continue
        

        #Resets all tracking variables for a new ticker.
        holding = False
        buy_price = None
        buy_idx = None
        pct_below = None


        #Iterates through each day in the year’s price data.
        for i in range(1, len(year_df)):
            row = year_df.iloc[i]
            prev = year_df.iloc[i - 1]

            #Extracts the current and previous day’s data for comparison.
            date = row["Date"]
            close = row["Close"]
            maL = row["MA_LONG"]
            maS = row["MA_SHORT"]
            rsi = row["RSI"]
            rsi_prev = prev["RSI"]

            #Skips early rows where indicators haven’t fully loaded yet.
            if pd.isna(maL) or pd.isna(maS) or pd.isna(rsi) or pd.isna(rsi_prev):
                continue
            
            #Defines the core signal conditions:
            #deep_value: price significantly discounted or MA crossover signal.
            #ma_short_up: short MA turning upward.
            #swing_rejection: RSI bouncing off oversold.
            #bullish_swing: RSI crossing the bullish momentum threshold.
            deep_value = (close <= (1 - DEEP_DISCOUNT) * maL) or (prev["MA_SHORT"] < prev["MA_LONG"] and maS > maL)
            ma_short_up = maS > prev["MA_SHORT"]
            swing_rejection = (rsi_prev < RSI_OVERSOLD) and (rsi > rsi_prev) and (rsi > RSI_OVERSOLD)
            bullish_swing = (rsi_prev <= RSI_BULLISH_LEVEL) and (rsi > RSI_BULLISH_LEVEL)

            #If not currently holding a stock, check for buy signal.
            if (not holding) and ma_short_up and (swing_rejection or bullish_swing):
                
                #Decides how “strong” the buy signal is based on how discounted the price is below the long MA.
                if close <= (1 - DEEP_DISCOUNT) * maL:
                    buy_weight = 1.0
                elif close <= (1 - 0.10) * maL:
                    buy_weight = 0.5
                elif close <= (1 - 0.05) * maL:
                    buy_weight = 0.25
                else:
                    continue
                #Records the buy trade details.
                holding = True
                buy_price = close
                buy_idx = i
                pct_below = (1 - close / maL) * 100 * buy_weight


            #If holding a stock, check exit conditions:
            #Price above MA.
            #RSI too high.
            #Max hold time reached.
            #End of year.
            #Profit target achieved.
            if holding:
                held_bars = i - buy_idx
                exit_cross = close > maL
                exit_rsi = rsi > RSI_OVERBOUGHT
                exit_time = held_bars > HOLD_MAX_BARS
                exit_eoy = (i == len(year_df) - 1)
                exit_profit = (close / buy_price - 1) > 0.10
                
                #Executes the sell, but caps losses at -20% to avoid unrealistic large drawdowns.
                if exit_cross or exit_rsi or exit_time or exit_eoy or exit_profit:
                    sell_price = close
                    pct_gain = (sell_price / buy_price - 1) * 100
                    if pct_gain < -20:
                        pct_gain = -20

                    #Stores the trade results into the list.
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

        #If this ticker had trades, generate charts.
        if any(r["Ticker"] == ticker for r in results):
            
            #Creates a two-panel figure (top = price, bottom = RSI).
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
            
            # ---- PRICE CHART ----
            #Plots the main price and moving averages.
            ax1.plot(year_df["Date"], year_df["Close"], label="Close", color="black", linewidth=1.2)
            ax1.plot(year_df["Date"], year_df["MA_SHORT"], label=f"{MA_SHORT}-Day MA", color="blue", linewidth=1.1)
            ax1.plot(year_df["Date"], year_df["MA_LONG"], label=f"{MA_LONG}-Day MA", color="orange", linewidth=1.1)
            
            #Draws vertical lines for buy/sell points.
            for r in [r for r in results if r["Ticker"] == ticker]:
                ax1.axvline(pd.to_datetime(r["Buy Date"]), linestyle="--", color="green", alpha=0.7)
                ax1.axvline(pd.to_datetime(r["Sell Date"]), linestyle="--", color="red", alpha=0.7)
            
            #Formats the top chart.
            ax1.set_title(f"{ticker} — {year}")
            ax1.legend()
            ax1.grid(alpha=0.3)
            
            # ---- RSI CHART ----
            #Plots RSI and threshold lines on the lower chart.
            ax2.plot(year_df["Date"], year_df["RSI"], color="purple", linewidth=1.0, label="RSI")
            ax2.axhline(RSI_OVERSOLD, color="green", linestyle="--", alpha=0.5, label=f"Oversold ({RSI_OVERSOLD})")
            ax2.axhline(RSI_OVERBOUGHT, color="red", linestyle="--", alpha=0.5, label=f"Overbought ({RSI_OVERBOUGHT})")
            ax2.axhline(RSI_BULLISH_LEVEL, color="orange", linestyle="--", alpha=0.4, label=f"Bullish ({RSI_BULLISH_LEVEL})")
            ax2.set_ylim(0, 100)
            ax2.set_ylabel("RSI")
            ax2.legend()
            ax2.grid(alpha=0.3)
            
            #Saves the plot and closes it to free memory.
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, f"{ticker}_{year}.png"), bbox_inches="tight")
            plt.close()


#If any trades occurred that year:
#Convert the list of trade dictionaries (results) into a pandas DataFrame.
#Sort them by buy date for clarity.
#Save them to a CSV named after the year (e.g., 2024_perf.csv).
    if results:
        df_res = pd.DataFrame(results).sort_values("Buy Date")
        csv_name = f"{year}_perf.csv"
        df_res.to_csv(csv_name, index=False)

        #Filters the trades down to non-overlapping (serial) ones using the helper function.
        #This is used to simulate compounding realistically — one trade finishes before another begins.
        serial = select_serial_trades(df_res)
        
        #Calculates compounded return for that year:
        #Start with 1.0 (representing 100% of initial capital).
        #For each trade’s percent gain, multiply by (1 + gain/100).
        #Convert final result to a percentage increase.  
        capital = 1.0
        for g in serial["% Gain"]:
            capital *= (1 + g / 100)
        compounded = (capital - 1) * 100

        #Appends two summary lines to the bottom of the yearly CSV file:
        #The compounded yearly gain.
        #How many serial trades were used out of total trades.
        with open(csv_name, "a", encoding="utf-8") as f:
            f.write(f"\nFinished processing year {year}. Compounded gain: {compounded:.2f}%\n")
            f.write(f"Serial trades used: {len(serial)} of {len(df_res)} total trades\n")

        #Also adds a line to the global log file (results.txt) summarizing that year’s performance.
        with open("results.txt", "a", encoding="utf-8") as f:
            f.write(f"Finished processing year {year}. Compounded gain: {compounded:.2f}%\n")

        #Returns the compounded gain as a number for this specific year (used later in main.py).
        return float(compounded)
    
        #If no trades were made that year, it logs a 0% gain and returns 0.
    else:
        with open("results.txt", "a", encoding="utf-8") as f:
            f.write(f"Finished processing year {year}. Compounded gain: 0.00%\n")
        return 0.0


# -------------------------
# Boilerplate headers
# -------------------------
#Creates (or overwrites) the main results.txt summary file and writes:
#The project title.
#A human-readable explanation of the buy/sell logic.
#A separator line for clarity.
#This file is later appended to by each year’s results.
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
#This section combines all yearly result files into one master summary with charts and an Excel file.
#Ensures the output directory exists (where the summary files will go).
def generate_results_overview_from_outputs(output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)

    #Searches for all yearly _perf.csv files generated earlier.
    #If none are found, it tells the user to run the backtest first
    all_files = [f for f in os.listdir() if f.endswith("_perf.csv")]
    if not all_files:
        print("⚠️ No *_perf.csv files found — run the full backtest first.")
        return


    #Loops through every _perf.csv file:
    #Extracts the year from its filename.
    #Reads the file into a DataFrame.
    yearly_data = []
    for csv in all_files:
        try:
            year = int(csv.split("_")[0])
            df = pd.read_csv(csv, on_bad_lines="skip")
            #Skips files that don’t have a % Gain column — usually non-trade years.
            if "% Gain" not in df.columns:
                continue

            # Clean numeric columns and removes invalid rows.
            df["% Gain"] = pd.to_numeric(df["% Gain"], errors="coerce")
            df["Holding Days"] = pd.to_numeric(df.get("Holding Days", pd.Series(dtype=float)), errors="coerce")
            df = df.dropna(subset=["% Gain"])
            if df.empty:
                continue
            
            #Computes:
            #Average percent return per trade.
            #Average holding time.
            #Total number of trades that year.
            avg_ret = float(df["% Gain"].mean())
            avg_hold = float(df["Holding Days"].mean()) if "Holding Days" in df.columns else 0.0
            trades = int(len(df))

            # ✅ Compound only the serial (non-overlapping) trades
            #to maintain consistency with the year-by-year calculations.
            serial = select_serial_trades(df)
            serial = serial.dropna(subset=["% Gain"])
            capital = 1.0
            for g in serial["% Gain"]:
                capital *= (1 + g / 100)
            total = float((capital - 1) * 100)


            #Adds the year’s summary stats to a list for later reporting.
            yearly_data.append({
                "year": year,
                "avg_ret": avg_ret,
                "avg_hold": avg_hold,
                "trades": trades,
                "serial_trades": len(serial),
                "total": total
            })

            #Handles any parsing issues gracefully without stopping the program.
        except Exception as e:
            print(f"⚠️ Error parsing {csv}: {e}")
            continue

            #Stops if no valid trade data was found (e.g., all years were empty).
    if not yearly_data:
        print("⚠️ No valid trade data found to build summary.")
        return

    #Sorts the summary by year and defines the output path for the overview text file.
    yearly_data = sorted(yearly_data, key=lambda x: x["year"])
    out_path = os.path.join(output_dir, "results_overview.txt")

    # Calculate cumulative growth
    #Computes cumulative growth across all years —
    #as if profits were reinvested annually.
    cumulative_growth = []
    cumulative_capital = 1.0
    for d in yearly_data:
        cumulative_capital *= (1 + d["total"] / 100)
        cumulative_growth.append((cumulative_capital - 1) * 100)

    #Adds each year’s cumulative total to its dictionary for reporting.
    for i, d in enumerate(yearly_data):
        d["cumulative_growth"] = cumulative_growth[i]

    # 🧾 Write plain text summary
    #Creates a human-readable text report showing each year’s:
    #Average return and hold time.
    #Number of trades and serial trades.
    #Annual total return.
    #Running cumulative return (year-to-year compounding).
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
    #Prepares data for plotting — cumulative performance each year.
    years = [d["year"] for d in yearly_data]
    comp = [1 + (d["cumulative_growth"] / 100) for d in yearly_data]

    #Plots and saves a clean cumulative growth chart (performance.png).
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
    #Builds a structured Excel file with all yearly results for easy analysis in Excel or Google Sheets.
    try:
        df_summary = pd.DataFrame(yearly_data)
        df_summary = df_summary[["year", "avg_ret", "avg_hold", "trades", "serial_trades", "total", "cumulative_growth"]]
        excel_path = os.path.join(output_dir, "compounding_summary.xlsx")
        df_summary.to_excel(excel_path, index=False, float_format="%.2f")
        print(f"📊 Saved Excel summary at {excel_path}")
    except Exception as e:
        print(f"⚠️ Could not export Excel summary: {e}")

    #Prints a confirmation that the results overview and plot were saved.
    print(f"📄 Saved {out_path} and performance.png")
