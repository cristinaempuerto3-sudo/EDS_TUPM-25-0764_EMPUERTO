import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from scipy.stats import skew

class CNCSurfaceRoughnessPipeline:

    def __init__(self):
        self.df_raw = None
        self.df_cleaned = None
        self.df_filtered = None

    def load_data(self):
        """Ingests experimental CSV files with robust error handling."""
        try:
            exp1 = pd.read_csv("data/Exp1.csv")
            exp2 = pd.read_csv("data/Exp2.csv")

            self.df_raw = pd.concat([exp1, exp2], ignore_index=True)

            print("Data loaded successfully")
            print("Initial shape:", self.df_raw.shape)

            return self.df_raw

        except FileNotFoundError as e:
            print(f"[ERROR] Missing file: {e.filename}")
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] Unexpected ingestion error: {e}")
            sys.exit(1)

    def clean_data(self):
        """Handles missing values, duplicates, and data type correction."""

        df = self.df_raw.copy()

        print("\nMissing values per column:")
        print(df.isnull().sum())

        df = df.dropna()

        target_columns = ["ap", "vc", "f", "Ra", "Fx", "Fy", "Fz", "TCond"]

        for col in target_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna()

        before = df.shape[0]
        df = df.drop_duplicates()
        after = df.shape[0]

        print(f"\nDuplicates removed: {before - after}")
        print("Shape after cleaning:", df.shape)

        self.df_cleaned = df
        return df

   
    def apply_unique_filter(self):
    
        df = self.df_cleaned.copy()
        filtered = df[
            (df["TCond"] == 0.1) &
            (df["vc"] > df["vc"].median())
        ]

        # FALLBACK IF EMPTY
        if filtered.empty:
            print("\n[WARNING] Primary filter returned empty dataset.")
            print("Switching to fallback filter (TCond only).")

            filtered = df[df["TCond"] == 0.1]

        self.df_filtered = filtered.copy()

        print("\n--- UNIQUE FILTER APPLIED ---")
        print("Before:", df.shape)
        print("After:", self.df_filtered.shape)

        return self.df_filtered

    def compute_statistics(self):

        df = self.df_filtered
        ra = df["Ra"].to_numpy()

        mean_val = np.mean(ra)
        median_val = np.median(ra)
        std_val = np.std(ra)
        var_val = np.var(ra)
        skewness_val = skew(ra)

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
        print(f"Outliers:    {len(outliers)} detected")

        print("\n--- ENGINEERING INTERPRETATION ---")

        if skewness_val > 1:
            print("⚠ High positive skew → unstable machining conditions likely.")

        if std_val > np.mean(ra) * 0.3:
            print("⚠ High variability → inconsistent cutting performance.")

        if len(outliers) > 5:
            print("⚠ Outliers detected → possible tool wear or chatter vibration.")

    def correlation_analysis(self):

        df = self.df_filtered.copy()

        df_numeric = df[["ap", "vc", "f", "Ra"]].copy()

        df_numeric = df_numeric.apply(pd.to_numeric, errors="coerce")

        # Drop rows with NaN
        df_numeric = df_numeric.dropna()

        zero_var_cols = df_numeric.columns[df_numeric.nunique() <= 1]

        if len(zero_var_cols) > 0:
            print(f"\n[WARNING] Constant columns detected: {list(zero_var_cols)}")
            print("They will be excluded from correlation ONLY if invalid.")

        corr = df_numeric.corr()

      
        print("\n--- CORRELATION WITH SURFACE ROUGHNESS ---")
        print("\nDataset size used for correlation:", df_numeric.shape)
        print(corr["Ra"].sort_values(ascending=False))

        print("\n--- CORRELATION INTERPRETATION ---")

        for var, val in corr["Ra"].items():
            if var == "Ra":
                continue

            if abs(val) > 0.7:
                print(f"{var}: Strong relationship with Ra ({val:.3f})")
            elif abs(val) > 0.3:
                print(f"{var}: Moderate relationship with Ra ({val:.3f})")
            else:
                print(f"{var}: Weak relationship with Ra ({val:.3f})")

    def compare_groups(self):

        df = self.df_filtered

        median_feed = df["f"].median()

        low_feed = df[df["f"] < median_feed]
        high_feed = df[df["f"] >= median_feed]

        print("\n--- GROUP COMPARISON (Feed Rate Split) ---")
        print("Low feed Ra mean:", low_feed["Ra"].mean())
        print("High feed Ra mean:", high_feed["Ra"].mean())

    def visualize_data(self):

        os.makedirs("outputs", exist_ok=True)

        df = self.df_filtered

        # Histogram
        plt.figure()
        plt.hist(df["Ra"], bins=30)
        plt.title("Surface Roughness Distribution")
        plt.savefig("outputs/ra_histogram.png")
        plt.close()

        # Scatter
        plt.figure()
        plt.scatter(df["f"], df["Ra"])
        plt.title("Feed Rate vs Ra")
        plt.savefig("outputs/feed_rate_vs_ra.png")
        plt.close()

        # Heatmap
        plt.figure()
        sns.heatmap(df[["ap", "vc", "f", "Ra", "Fx", "Fy", "Fz"]].corr(),
                    annot=True, cmap="Greens")
        plt.title("Correlation Heatmap")
        plt.savefig("outputs/correlation_heatmap.png")
        plt.close()

       # Boxplot
        plt.figure()
        sns.boxplot(x=df["Ra"])
        plt.title("Surface Roughness Outlier Distribution")
        plt.savefig("outputs/ra_boxplot.png")
        plt.close()

    #Animations
    def create_animations(self):

        os.makedirs("outputs", exist_ok=True)
        df = self.df_filtered

        # Ra Evolution Animation
        fig, ax = plt.subplots()

        x_data, y_data = [], []
        (line,) = ax.plot([], [], lw=2)

        ax.set_title("Fig 1. Surface Roughness Evolution Over Samples")
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Surface Roughness (Ra)")
        ax.set_xlim(0, len(df))
        ax.set_ylim(df["Ra"].min() * 0.9, df["Ra"].max() * 1.1)

        def update(frame):
            x_data.append(frame)
            y_data.append(df["Ra"].iloc[frame])
            line.set_data(x_data, y_data)
            return (line,)

        ani1 = FuncAnimation(fig, update, frames=range(len(df)), interval=20)
        ani1.save("outputs/fig1_ra_evolution.gif", writer="pillow", fps=30)
        plt.close()

        # Feed Rate vs Ra Animation
        fig2, ax2 = plt.subplots()

        ax2.set_title("Fig 2. Feed Rate Influence on Surface Roughness")
        ax2.set_xlabel("Feed Rate (f)")
        ax2.set_ylabel("Surface Roughness (Ra)")

        ax2.set_xlim(df["f"].min(), df["f"].max())
        ax2.set_ylim(df["Ra"].min(), df["Ra"].max())

        scatter = ax2.scatter([], [], alpha=0.7)

        x_vals, y_vals = [], []

        def update2(frame):
            x_vals.append(df["f"].iloc[frame])
            y_vals.append(df["Ra"].iloc[frame])
            scatter.set_offsets(np.c_[x_vals, y_vals])
            return (scatter,)

        ani2 = FuncAnimation(fig2, update2, frames=range(len(df)), interval=20)
        ani2.save("outputs/fig2_feed_vs_ra.gif", writer="pillow", fps=30)
        plt.close()

    #Summary
    def pipeline_summary(self):

        print("\n--- PIPELINE SUMMARY ---")
        print("Raw shape:", self.df_raw.shape)
        print("Cleaned shape:", self.df_cleaned.shape)
        print("Filtered shape:", self.df_filtered.shape)



#Main
if __name__ == "__main__":

    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    pipeline = CNCSurfaceRoughnessPipeline()

    pipeline.load_data()
    pipeline.clean_data()
    pipeline.apply_unique_filter()

    pipeline.compute_statistics()
    pipeline.correlation_analysis()
    pipeline.compare_groups()

    pipeline.visualize_data()
    pipeline.create_animations()

    pipeline.pipeline_summary()

    print("\nPipeline execution complete.")