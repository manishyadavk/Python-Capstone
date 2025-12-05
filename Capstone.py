import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# DATA LOADER

def load_and_merge_data(data_dir="data"):
    files = list(Path(data_dir).glob("*.csv"))
    logs, dfs = [], []

    if not files: logs.append("No CSV files found in data directory.")

    for f in files:
        try: df = pd.read_csv(f)
        except: logs.append(f"Corrupt data skipped: {f.name}"); continue

        if not {"timestamp","kwh"}.issubset(df.columns):
            logs.append(f"Missing required columns: {f.name}"); continue

        name = f.stem.split("_")
        df["building"] = df.get("building", name[0] if name else "Unknown")
        df["month"]    = df.get("month",    name[1] if len(name)>1 else "Unknown")
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df.dropna(subset=["timestamp","kwh"], inplace=True)

    return df, logs


# AGGREGATION

resampled = lambda df, w: df.set_index("timestamp").resample(w)["kwh"].sum().reset_index()
calculate_daily_totals   = lambda df: resampled(df,"D")
calculate_weekly_totals  = lambda df: resampled(df,"W")
daily_by_building        = lambda df: df.set_index("timestamp").groupby("building")["kwh"].resample("D").sum().reset_index()
weekly_by_building       = lambda df: df.set_index("timestamp").groupby("building")["kwh"].resample("W").sum().reset_index()
building_wise_summary    = lambda df: df.groupby("building")["kwh"].agg(total="sum",mean="mean",minimum="min",maximum="max").reset_index()


# OOP MODEL

class MeterReading:  
    def __init__(self,ts,kwh): self.timestamp, self.kwh = ts, kwh

class Building:
    def __init__(self,name): self.name, self.data = name, []

    def add(self,r): self.data.append(r)
    def total(self): return sum(x.kwh for x in self.data)

    def df(self):
        if not self.data: return pd.DataFrame()
        return pd.DataFrame({"timestamp":[x.timestamp for x in self.data],
                             "kwh":[x.kwh for x in self.data],
                             "building":[self.name]*len(self.data)})

    def report(self):
        df = self.df()
        if df.empty: return f"No data for {self.name}"
        return f"Building: {self.name}\nTotal:{df.kwh.sum():.2f} kWh | Avg:{df.kwh.mean():.2f}\nMin:{df.kwh.min():.2f} Max:{df.kwh.max():.2f}\n"


class BuildingManager:
    def __init__(self): self.b={}

    def load(self,df):
        for _,r in df.iterrows():
            self.b.setdefault(r.building,Building(r.building)).add(MeterReading(r.timestamp,r.kwh))

    def campus_total(self): return sum(x.total() for x in self.b.values())
    def highest(self): return max(self.b.values(),key=lambda x:x.total(),default=None)


# DASHBOARD GENERATOR

def create_dashboard(df,out="output/dashboard.png"):
    if df.empty: return print("No data available.")

    daily, weekly = daily_by_building(df), weekly_by_building(df)
    weekly_avg = weekly.groupby("building")["kwh"].mean().reset_index()

    df["hour"] = df.timestamp.dt.hour
    peaks = df.loc[df.groupby(["building",df.timestamp.dt.date])["kwh"].idxmax()]

    fig,ax = plt.subplots(3,1,figsize=(10,11)); fig.tight_layout(pad=3)

    for b in daily.building.unique():
        t=daily[daily.building==b]; ax[0].plot(t.timestamp,t.kwh,label=b)
    ax[0].set(title="Daily Consumption",ylabel="kWh"); ax[0].legend()

    ax[1].bar(weekly_avg.building,weekly_avg.kwh)
    ax[1].set(title="Weekly Average",ylabel="kWh")

    ax[2].scatter(peaks.hour,peaks.kwh)
    ax[2].set(title="Peak Hour",xlabel="Hour",ylabel="kWh")

    os.makedirs(Path(out).parent,exist_ok=True)
    plt.savefig(out); plt.close()


# SAVE OUTPUTS

def save_outputs(df,summary,out="output"):
    os.makedirs(out,exist_ok=True)
    df.to_csv(f"{out}/cleaned_energy_data.csv",index=False)
    summary.to_csv(f"{out}/building_summary.csv",index=False)
    print("Saved:",f"{out}/cleaned_energy_data.csv")
    print("Saved:",f"{out}/building_summary.csv")
