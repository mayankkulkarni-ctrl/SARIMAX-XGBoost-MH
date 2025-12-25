# =====================================================
# IMPORTS
# =====================================================
import os, glob, warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
import joblib

from statsmodels.tsa.statespace.sarimax import SARIMAX
import xgboost as xgb

from Weather_Service import get_today_weather

warnings.filterwarnings("ignore")

# =====================================================
# CONFIG
# =====================================================
PRICE_GLOB = "Maharashtra_Onion_*.csv"
WEATHER_PATH = "weather.csv"
OUTPUT_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_ROWS_TO_TRAIN = 100

SARIMAX_ORDER = (1, 1, 1)
SARIMAX_SEASONAL_ORDER = (0, 1, 1, 7)   # safer than (1,1,1,7)

EXOG_COLUMNS = ["T2M", "PRECTOTCORR", "RH2M", "WS10M"]
LAG_FEATURES = [1, 7, 14]
ROLL_FEATURES = [7, 30]

# =====================================================
# UNIT FIX (KG → QUINTAL)
# =====================================================
def force_quintal_prices(df):
    for (d, m), g in df.groupby(["district", "market"]):
        if g["price"].median() < 100:
            df.loc[g.index, "price"] *= 100
            print(f"[UNIT FIX] {d}-{m}: KG → QUINTAL")
    return df

# =====================================================
# LOAD PRICE FILES (DIRTY SAFE)
# =====================================================
def load_price_files():
    dfs = []

    for f in glob.glob(PRICE_GLOB):
        df = pd.read_csv(f)

        df = df.rename(columns={
            "Arrival_Date": "date",
            "District": "district",
            "Market": "market",
            "Modal_Price": "price"
        })

        df = df[["date", "district", "market", "price"]]

        def parse_date_safe(x):
            try:
                if isinstance(x, (int, float)) or (
                    isinstance(x, str) and x.isdigit() and len(x) == 8
                ):
                    return pd.to_datetime(str(int(x)), format="%Y%m%d", errors="coerce")
                return pd.to_datetime(x, dayfirst=True, errors="coerce")
            except:
                return pd.NaT

        df["date"] = df["date"].apply(parse_date_safe)
        df = df.dropna(subset=["date"])

        df["district"] = df["district"].astype(str).str.title()
        df["market"] = df["market"].astype(str).str.title()
        df["price"] = pd.to_numeric(df["price"], errors="coerce")

        df = df.dropna(subset=["price"])
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all.sort_values(["district", "market", "date"])

    return df_all.reset_index(drop=True)

# =====================================================
# WEATHER
# =====================================================
def load_weather():
    w = pd.read_csv(WEATHER_PATH)
    w["date"] = pd.to_datetime(w["date"])
    w["district"] = w["district"].astype(str).str.title()
    return w

def merge_price_weather(p, w):
    return pd.merge(p, w, on=["date", "district"], how="left")

# =====================================================
# FEATURES
# =====================================================
def create_features(df):
    for lag in LAG_FEATURES:
        df[f"lag_{lag}"] = df["price"].shift(lag)

    for r in ROLL_FEATURES:
        df[f"rollmean_{r}"] = df["price"].shift(1).rolling(r, min_periods=1).mean()

    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    return df

# =====================================================
# TRAINING (SAFE)
# =====================================================
def train_models_for_all(df):

    for (district, market), g in df.groupby(["district", "market"]):

        if len(g) < MIN_ROWS_TO_TRAIN:
            continue

        print(f"Training {district}-{market}")

        # -------------------------------
        # DAILY INDEX + PRICE CLEAN
        # -------------------------------
        g = g.groupby("date", as_index=False).mean(numeric_only=True)
        g = g.set_index("date").asfreq("D")
        g["price"] = g["price"].interpolate("time").ffill().bfill()

        # -------------------------------
        # HARD GUARDS (VERY IMPORTANT)
        # -------------------------------
        if g["price"].nunique() < 10:
            print(f"[SKIP SARIMAX] {district}-{market}: low variability")
            continue

        if g["price"].std() < 1:
            print(f"[SKIP SARIMAX] {district}-{market}: near constant")
            continue

        # -------------------------------
        # CLEAN EXOG
        # -------------------------------
        exogs = [c for c in EXOG_COLUMNS if c in g.columns]
        exog_df = None

        if exogs:
            exog_df = g[exogs].dropna(axis=1, how="all")
            if not exog_df.empty:
                exog_df = (
                    exog_df.replace([np.inf, -np.inf], np.nan)
                           .interpolate("time")
                           .ffill().bfill().fillna(0)
                )
            else:
                exog_df = None

        # -------------------------------
        # SARIMAX (TIME-BOUND)
        # -------------------------------
        try:
            sarimax = SARIMAX(
                g["price"],
                exog=exog_df,
                order=SARIMAX_ORDER,
                seasonal_order=SARIMAX_SEASONAL_ORDER,
                enforce_stationary=False,
                enforce_invertibility=False
            ).fit(
                disp=False,
                maxiter=20,
                method="lbfgs"
            )
        except Exception as e:
            print(f"[SARIMAX FAIL] {district}-{market}: {e}")
            continue

        g["residual"] = g["price"] - sarimax.fittedvalues

        # -------------------------------
        # FEATURE ENGINEERING
        # -------------------------------
        g = g.reset_index()
        g = create_features(g).dropna()

        xgb_cols = [c for c in g.columns if c.startswith("lag_") or c.startswith("rollmean_")]
        xgb_cols += ["dayofweek", "month"]

        # -------------------------------
        # XGB (OPTIONAL)
        # -------------------------------
        if g.shape[0] < 30:
            xgb_model = None
            scaler = None
            print(f"[SKIP XGB] {district}-{market}: insufficient rows")
        else:
            scaler = StandardScaler()
            X = scaler.fit_transform(g[xgb_cols])
            y = g["residual"]

            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5
            )
            xgb_model.fit(X, y)

        # -------------------------------
        # SAVE
        # -------------------------------
        safe = f"{district}___{market}".replace(" ", "_")

        joblib.dump(sarimax, f"{OUTPUT_DIR}/sarimax_{safe}.pkl")

        if xgb_model is not None:
            joblib.dump(xgb_model, f"{OUTPUT_DIR}/xgb_{safe}.pkl")
            joblib.dump(scaler, f"{OUTPUT_DIR}/scaler_{safe}.pkl")
        else:
            print(f"[INFO] {district}-{market}: SARIMAX only")

        joblib.dump(xgb_cols, f"{OUTPUT_DIR}/meta_{safe}.pkl")

# =====================================================
# PREDICTION
# =====================================================
def predict(district, market, dates, df_weather, df_price):

    safe = f"{district}___{market}".replace(" ", "_")

    sarimax = joblib.load(f"{OUTPUT_DIR}/sarimax_{safe}.pkl")
    xgb_model = None
    scaler = None

    if os.path.exists(f"{OUTPUT_DIR}/xgb_{safe}.pkl"):
        xgb_model = joblib.load(f"{OUTPUT_DIR}/xgb_{safe}.pkl")
        scaler = joblib.load(f"{OUTPUT_DIR}/scaler_{safe}.pkl")

    xgb_cols = joblib.load(f"{OUTPUT_DIR}/meta_{safe}.pkl")

    dates = pd.to_datetime(dates)

    weather = (
        df_weather[(df_weather["district"] == district) & (df_weather["date"].isin(dates))]
        .set_index("date")
        .reindex(dates)
        .interpolate("time")
        .ffill().bfill()
    )

    exog = weather[[c for c in EXOG_COLUMNS if c in weather.columns]].fillna(0)

    sarimax_pred = sarimax.get_forecast(len(dates), exog=exog).predicted_mean

    result = pd.DataFrame({
        "date": dates,
        "sarimax_pred": sarimax_pred.values
    })

    result["final"] = result["sarimax_pred"]

    if xgb_model is not None:
        hist = df_price[
            (df_price["district"] == district) &
            (df_price["market"] == market)
        ][["date", "price"]].set_index("date")

        frame = hist.reindex(hist.index.union(dates))
        frame["price"] = frame["price"].ffill()
        frame = create_features(frame.reset_index()).set_index("date")

        Xp = scaler.transform(frame.loc[dates][xgb_cols])
        corr = xgb_model.predict(Xp)

        result["xgb_corr"] = corr
        result["final"] = result["final"] + result["xgb_corr"]

    return result

# =====================================================
# TABLES
# =====================================================
# ======================================================
# FINAL OUTPUT TABLES (ACCURACY SAFE)
# ======================================================

def build_quintal_table(pred_df):
    """
    TABLE–1 (QUINTAL):
    - sarimax_pred (rounded)
    - xgb_corr (rounded, if exists)
    - final (rounded)
    """
    df = pred_df.copy()

    df["sarimax_pred"] = df["sarimax_pred"].round()

    if "xgb_corr" in df.columns:
        df["xgb_corr"] = df["xgb_corr"].round()
    else:
        df["xgb_corr"] = 0

    df["final"] = df["final"].round()

    return df[["date", "sarimax_pred", "xgb_corr", "final"]]


def build_kg_table(quintal_df, df_price_history, district, market):
    """
    TABLE–2 (KG):
    - pred_price_kg
    - min/max/avg (7-day rolling)
    - daily_change_%
    - weekly_change_%
    """

    df = quintal_df.copy()
    df["pred_price_kg"] = (df["final"] / 100).round(1)

    # ------------------------------
    # LAST 7 DAYS HISTORICAL
    # ------------------------------
    hist = df_price_history.copy()
    hist["date"] = pd.to_datetime(hist["date"])

    hist = hist[
        (hist["district"].str.title() == district.title()) &
        (hist["market"].str.title() == market.title())
    ][["date", "price"]].sort_values("date")

    last7 = hist.tail(7).copy()
    last7["pred_price_kg"] = (last7["price"] / 100).round(1)

    # ------------------------------
    # COMBINE HIST + FUTURE
    # ------------------------------
    combo = pd.concat([
        last7[["date", "pred_price_kg"]],
        df[["date", "pred_price_kg"]]
    ]).sort_values("date")

    combo["min_kg"] = combo["pred_price_kg"].rolling(7, min_periods=1).min().round(1)
    combo["max_kg"] = combo["pred_price_kg"].rolling(7, min_periods=1).max().round(1)
    combo["avg_kg"] = combo["pred_price_kg"].rolling(7, min_periods=1).mean().round(1)

    combo["daily_change_%"] = (combo["pred_price_kg"].pct_change() * 100).round(2)
    combo["weekly_change_%"] = (combo["pred_price_kg"].pct_change(7) * 100).round(2)

    out = combo[combo["date"].isin(df["date"])].copy()

    return out[
        [
            "date",
            "pred_price_kg",
            "min_kg",
            "max_kg",
            "avg_kg",
            "daily_change_%",
            "weekly_change_%"
        ]
    ]


def get_prediction_tables(district, market, dates, df_weather, df_price_history):
    """
    Wrapper:
    predict() → quintal table → kg table
    """
    raw = predict(district, market, dates, df_weather, df_price_history)

    q_table = build_quintal_table(raw)
    kg_table = build_kg_table(q_table, df_price_history, district, market)

    return q_table, kg_table


# =====================================================
# GRADE-WISE PRICE TABLE
# =====================================================
def build_grade_table(kg_table):
    df = kg_table.copy()

    # Base Gola calculation
    df["Gola"] = (df["avg_kg"] / 0.72).round(1)

    df["Gola_AB"] = (0.8 * df["Gola"]).round(1)
    df["Golti"] = (0.6 * df["Gola"]).round(1)
    df["Khad_Jhopla"] = (0.3 * df["Gola"]).round(1)

    return df[
        ["date", "Gola", "Gola_AB", "Golti", "Khad_Jhopla"]
    ]

# =====================================================
# WEATHER TABLE
# =====================================================
def build_weather_table(district, market):
    """
    Build weather forecast table for the given district.
    """
    weather = get_today_weather(district)
    return weather

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":

    df_price = force_quintal_prices(load_price_files())
    df_weather = load_weather()
    df = merge_price_weather(df_price, df_weather)

    train_models_for_all(df)

    tomorrow = pd.Timestamp.today().normalize() + timedelta(days=1)
    dates = [tomorrow + timedelta(days=i) for i in range(7)]

    q_table, kg_table = get_prediction_tables(
        "Nashik",
        "Lasalgaon",
        dates,
        df_weather,
        df_price
    )

    grade_table = build_grade_table(kg_table)
    weather_table = build_weather_table("Nashik", "Lasalgaon")

    print("\n=== QUINTAL TABLE ===")
    print(q_table)

    print("\n=== KG TABLE (MIN / MAX / AVG) ===")
    print(kg_table)

    print("\n=== GRADE TABLE ===")
    print(grade_table)

    print("\n=== WEATHER TABLE ===")
    print(weather_table)




