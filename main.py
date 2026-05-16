import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from scipy.stats import skew


def load_data():
    """Ingests experimental CSV files with robust error handling."""
    try:
        exp1 = pd.read_csv("data/Exp1.csv")
        exp2 = pd.read_csv("data/Exp2.csv")

        df = pd.concat([exp1, exp2], ignore_index=True)

        print("Data loaded successfully")
        print("Initial shape:", df.shape)
        return df

    except FileNotFoundError as e:
        print(f"[ERROR] Engine data pipeline failed. Missing file: {e.filename}")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print("[ERROR] Failed to ingest data. One or more CSV files are empty.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred during ingestion: {e}")
        sys.exit(1)


def clean_data(df):
    """Handles missing values, removes duplicates, and corrects corrupted data types."""
    # 1. Check and handle missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())
    df = df.dropna()

    # 2. Correct corrupted data types (Enforce numerical arrays)
    target_columns = ["ap", "vc", "f", "Ra", "Fx", "Fy", "Fz", "TCond"]
    for col in target_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop any rows that became NaN due to type conversion failure
    df = df.dropna()

    # 3. Remove duplicates
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]

    print(f"\nDuplicates removed: {before - after}")
    print("Shape after cleaning:", df.shape)

    return df


def apply_unique_filter(df):
    """Applies a strict programmatic filter to isolate a unique data slice."""
    filtered_df = df[df["TCond"] == 0.1].copy()

    print("\n--- UNIQUE FILTER APPLIED ---")
    print("Condition: TCond = 0.1 (mid-life tool slice)")
    print("Before:", df.shape)
    print("After:", filtered_df.shape)

    return filtered_df


def compute_statistics(df):
    """Computes descriptive stats, skewness, and maps anomalies via NumPy."""
    # Ensure it's a clean NumPy array for calculation requirements
    ra = df["Ra"].to_numpy()

    # 1. Descriptive Statistics (Strict NumPy integration)
    mean_val = np.mean(ra)
    median_val = np.median(ra)
    std_val = np.std(ra)
    var_val = np.var(ra)

    # 2. Distribution Analysis (Skewness & Outliers)
    skewness_val = skew(ra)

    # IQR Outlier Detection Rule
    q75, q25 = np.percentile(ra, [75, 25])
    iqr = q75 - q25
    upper_bound = q75 + (1.5 * iqr)
    lower_bound = q25 - (1.5 * iqr)
    outliers = ra[(ra > upper_bound) | (ra < lower_bound)]

    print("\n--- RA ADVANCED METRICS ---")
    print(f"Mean:        {mean_val:.4f}")
    print(f"Median:      {median_val:.4f}")
    print(f"Std Dev:     {std_val:.4f}")
    print(f"Variance:    {var_val:.4f}")
    print(f"Skewness:    {skewness_val:.4f}")
    print(f"Outliers:    {len(outliers)} detected anomalies")


def compare_groups(df):
    """Executes a comparative analytics group split based on median feed rate."""
    median_feed = df["f"].median()

    low_feed = df[df["f"] < median_feed]
    high_feed = df[df["f"] >= median_feed]

    print("\n--- GROUP COMPARISON (Feed Rate Split) ---")
    print(f"Low feed (<{median_feed:.3f}) Ra mean: ", low_feed["Ra"].mean())
    print(f"High feed (>={median_feed:.3f}) Ra mean:", high_feed["Ra"].mean())


def visualize_data(df):
    os.makedirs("outputs", exist_ok=True)

    # Define your matcha color palette
    matcha_dark = "#3B5323"
    matcha_latte = "#8F9779"
    matcha_soft = "#A3B19B"

    # 1. Histogram (Using soft matcha for bars, dark for borders)
    plt.figure()
    plt.hist(df["Ra"], bins=30, color=matcha_soft, edgecolor=matcha_dark)
    plt.title("Distribution of Surface Roughness (Ra)")
    plt.xlabel("Ra")
    plt.ylabel("Frequency")
    plt.savefig("outputs/ra_histogram.png")
    plt.close()

    # 2. Scatter plot (Using matcha latte with slight transparency)
    plt.figure()
    plt.scatter(df["f"], df["Ra"], color=matcha_latte, alpha=0.7)
    plt.title("Feed Rate vs Surface Roughness")
    plt.xlabel("Feed rate (f)")
    plt.ylabel("Ra")
    plt.savefig("outputs/feed_rate_vs_ra.png")
    plt.close()

    # 3. Correlation heatmap (Using a sequential green colormap)
    plt.figure()
    # "Greens" or "YlGn" (Yellow-Green) map perfectly to a matcha theme
    sns.heatmap(
        df[["ap", "vc", "f", "Ra", "Fx", "Fy", "Fz"]].corr(),
        annot=True,
        cmap="Greens",
        fmt=".2f",
    )
    plt.title("Correlation Matrix Heatmap")
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()


def create_animations(df):
    os.makedirs("outputs", exist_ok=True)
    matcha_dark = "#3B5323"
    matcha_latte = "#8F9779"

    # --- Animation 1: Ra trend (Dark matcha line) ---
    fig, ax = plt.subplots()
    x_data, y_data = [], []
    (line,) = ax.plot([], [], color=matcha_dark, lw=2)  # Changed color here

    ax.set_xlim(0, len(df))
    ax.set_ylim(df["Ra"].min() * 0.9, df["Ra"].max() * 1.1)
    ax.set_title("Surface Roughness Trend Evolution")
    ax.set_xlabel("Data Index")
    ax.set_ylabel("Ra")

    def update(frame):
        x_data.append(frame)
        y_data.append(df["Ra"].iloc[frame])
        line.set_data(x_data, y_data)
        return (line,)

    ani = FuncAnimation(fig, update, frames=range(len(df)), interval=20)
    ani.save("outputs/ra_trend.gif", writer="pillow", fps=30)
    plt.close()

    # --- Animation 2: Dynamic Scatter Plot (Matcha latte points) ---
    fig2, ax2 = plt.subplots()
    ax2.set_xlim(df["f"].min() * 0.9, df["f"].max() * 1.1)
    ax2.set_ylim(df["Ra"].min() * 0.9, df["Ra"].max() * 1.1)
    ax2.set_title("Animated Feed Rate vs Ra Real-Time Mapping")
    ax2.set_xlabel("Feed Rate (f)")
    ax2.set_ylabel("Ra")

    scatter = ax2.scatter([], [], color=matcha_latte)  # Changed color here
    x_vals, y_vals = [], []

    def update_scatter(frame):
        x_vals.append(df["f"].iloc[frame])
        y_vals.append(df["Ra"].iloc[frame])
        scatter.set_offsets(np.c_[x_vals, y_vals])
        return (scatter,)

    ani2 = FuncAnimation(
        fig2, update_scatter, frames=range(len(df)), interval=20
    )
    ani2.save("outputs/feed_rate_vs_ra.gif", writer="pillow", fps=30)
    plt.close()


if __name__ == "__main__":
    # Ensure working directories exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Run Data Ingestion Pipeline
    df_raw = load_data()
    df_raw.to_csv("data/dataset_original.csv", index=False)

    # Process and Filter Pipeline
    df_cleaned = clean_data(df_raw)
    df_unique = apply_unique_filter(df_cleaned)
    df_unique.to_csv("data/dataset_cleaned.csv", index=False)

    # Run Analytics Engine
    compute_statistics(df_unique)
    compare_groups(df_unique)

    # Render Deliverables
    visualize_data(df_unique)
    create_animations(df_unique)
    print("\nPipeline execution complete.")