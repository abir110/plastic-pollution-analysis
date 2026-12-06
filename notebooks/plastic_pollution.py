# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The Plastic Age: 70 Years of Plastic, and the Next 20
#
# Plastic has been mass-produced only since around 1950, within a single human lifetime. In that time it has gone from a novelty to something found in deep-sea trenches, Arctic ice and human blood.
#
# This project uses open data to answer four questions, one step at a time:
#
# 1. **How fast has plastic production grown?**
# 2. **Where does our plastic end up?** (recycled, burned or thrown away)
# 3. **Where does the plastic in the ocean come from?**
# 4. **What happens over the next 20 years if nothing changes?** (my own forecast, checked against the OECD's)
#
# Each section starts with **what you'll learn**, shows the chart, and ends with **what it means**. You don't need to read the code to follow the story.
#
# *Key findings are summarised at the end and are generated from the data, so they update if the data does.*

# %% [markdown]
# ## Setup

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)
DATA, FIG = Path("../data/raw"), Path("../figures")
FIG.mkdir(exist_ok=True)

GREY, ACCENT, LIGHT, DARK = "#8a8f98", "#0b6e99", "#d9dce1", "#222222"
plt.rcParams.update({
    "figure.figsize": (10, 5), "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left", "font.size": 10.5,
    "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True,
})

def savefig(name, source=None):
    if source:
        plt.gcf().text(0.01, -0.01, f"Source: {source}", fontsize=8.5, color=GREY)
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.show()

def load(name):
    return pd.read_csv(DATA / f"{name}.csv")

# %% [markdown]
# ## The data
#
# All data is open and was collected by researchers, then published by [Our World in Data](https://ourworldindata.org/plastic-pollution).
#
# | Dataset | What it measures | Years |
# |---|---|---|
# | Geyer, Jambeck & Law (2017), *Science Advances*; OECD (2022) | Global plastic production | 1950–2019 |
# | Geyer et al. (2017) | Share of plastic waste recycled, incinerated or discarded | 1980–2015 |
# | Jambeck et al. (2015), *Science* | Plastic waste per person and how much is mismanaged, by country | 2010 |
# | Meijer et al. (2021), *Science Advances* | Plastic reaching the ocean, by country and by river | 2015–2019 |
# | Lebreton et al. (2019), *Scientific Reports* | Floating plastic building up in the ocean, with scenarios | 1950–2050 |
# | OECD *Global Plastics Outlook* (2022) | Official projections to 2060, used to check my forecast | 2019–2060 |
#
# **One note on honesty:** Our World in Data filled in 2016–2018 production by assuming 5% annual growth between Geyer's 2015 figure and the OECD's 2019 figure. Those three years are estimates, not measurements, so my forecasting model does not train on them.

# %%
prod_raw = load("Global plastic production (Geyer et al. and OECD)").set_index("Year")
production = prod_raw["Global plastics production (million tonnes)"].rename("production_mt")
cumulative = production.cumsum()
measured = production.drop([2016, 2017, 2018])  # keep only measured years for modelling
production.tail()

# %% [markdown]
# ---
# ## 1. How fast has plastic production grown?
#
# **What you'll learn:** how much plastic the world makes each year, and how much of all the plastic ever made is recent.

# %%
total_ever = cumulative.iloc[-1]
half_year = int(cumulative[cumulative >= total_ever / 2].index[0])
since_2000 = production.loc[2000:].sum() / total_ever
growth = production.iloc[-1] / production.iloc[0]

print(f"1950: {production.loc[1950]:,.0f} million tonnes  ->  2019: {production.loc[2019]:,.0f} million tonnes ({growth:,.0f}x)")
print(f"Total plastic ever produced, 1950–2019: {total_ever/1000:,.1f} billion tonnes")
print(f"Half of it was made in {half_year}–2019, the last {2019 - half_year + 1} years")
print(f"{since_2000:.0%} of it was made since 2000")

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
ax1.fill_between(production.index, production.values, color=ACCENT, alpha=0.25)
ax1.plot(production.index, production.values, color=ACCENT, lw=2.5)
ax1.set_title(f"Each year: from {production.loc[1950]:.0f} Mt (1950) to {production.loc[2019]:.0f} Mt (2019)")
ax1.set_ylabel("Million tonnes produced per year")

share = cumulative / total_ever
ax2.plot(share.index, share.values, color=GREY, lw=2.5)
ax2.axhline(0.5, color=LIGHT, lw=1); ax2.axvline(half_year, color=ACCENT, lw=1.5, ls="--")
ax2.annotate(f"Half of all plastic ever made\nwas produced after {half_year}", xy=(half_year, 0.5),
             xytext=(1962, 0.62), fontsize=10, color=ACCENT, arrowprops=dict(arrowstyle="-", color=ACCENT))
ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax2.set_title("Running total: share of all plastic ever made")
ax2.set_ylabel("Share of 1950–2019 total")
savefig("01_production_growth", "Geyer et al. (2017); OECD (2022); Our World in Data")

# %% [markdown]
# **Growth is slowing in percentage terms, but not in tonnes.** In the 1960s production grew about 15% a year; in the 2010s, about 4%. But 4% of a huge number is still a huge number: the world now adds more plastic production each year than the *entire* world produced in 1965.

# %%
g10 = np.log(production).diff().rolling(10).mean().apply(np.expm1)
added = production.diff()
first_year_exceeding = int(production[production >= added.loc[2010:2019].mean()].index[0])
print("Average annual growth over the previous 10 years:")
print(g10.loc[[1960, 1970, 1980, 1990, 2000, 2010, 2015]].map("{:.1%}".format).to_string())
print(f"\nAverage extra production added each year in the 2010s: {added.loc[2010:2019].mean():.0f} Mt; "
      f"total world production first reached that level in {first_year_exceeding}")

# %% [markdown]
# **What it means:** plastic pollution is a *recent* problem. Most of the plastic on Earth today was made in the last two decades, and the yearly amount is still rising.
#
# ---
# ## 2. Where does our plastic end up?
#
# **What you'll learn:** when plastic is thrown away, how much is recycled, burned (incinerated), or discarded into landfill or the environment.

# %%
fate = load("Plastic discarded, recycled, incinerated - Geyer et al. (2017)")
hist = fate.pivot(index="Year", columns="Entity", values="Estimated historic plastic fate").dropna(how="all")
extrap = fate.pivot(index="Year", columns="Entity", values="Extrapolation of plastic fate").dropna(how="all")
hist.loc[[1980, 1990, 2000, 2010, 2015]]

# %%
fig, ax = plt.subplots()
colors = {"Discarded": GREY, "Incinerated": "#c98b2b", "Recycled": ACCENT}
for k, c in colors.items():
    ax.plot(hist.index, hist[k], color=c, lw=2.5, label=k)
    ax.plot(extrap.index, extrap[k], color=c, lw=1.5, ls=":")
    nudge = {"Incinerated": 3, "Recycled": -3}.get(k, 0)
    ax.text(2014.4, hist[k].iloc[-1] + nudge, f"{hist[k].iloc[-1]:.0f}%", color=c, va="center", ha="right", fontweight="bold")
ax.axvline(2015, color=LIGHT, lw=1)
ax.text(2016, 98, "Geyer et al.'s\nextrapolation →", fontsize=9, color=GREY, va="top")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(100))
ax.set_ylabel("Share of global plastic waste")
ax.set_title(f"In 2015, {hist['Discarded'].iloc[-1]:.0f}% of plastic waste was still simply thrown away")
ax.legend(frameon=False, loc="center left")
savefig("02_plastic_fate", "Geyer et al. (2017); Our World in Data")

# %% [markdown]
# **What it means:** recycling has grown from almost nothing in 1980 to about one fifth of plastic waste, but most plastic is still discarded. Burning it avoids landfill but releases greenhouse gases. Even the OECD's 2060 projection expects that under current policies [less than a fifth of plastic waste will be recycled](https://oecd.org/environment/global-plastic-waste-set-to-almost-triple-by-2060.htm).
#
# ---
# ## 3. Where does ocean plastic come from?
#
# **What you'll learn:** which countries produce the most plastic waste per person, and which ones the ocean plastic actually comes from. **These are not the same countries**, and that is one of the most important points in this project.

# %%
jam = load("Plastic Waste - Jambeck et al. (2015)")
mei = load("Plastic ocean pollution (Meijer et al. 2021)")
regions = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America", "World"]
mei_c = mei[~mei.Entity.isin(regions)]
mei_r = mei[mei.Entity.isin(regions[:-1])]

waste_pc = jam.set_index("Entity")["Per capita plastic waste (kg/person/day)"] * 365   # kg per person per year
mismanaged_share = jam.set_index("Entity")["Share of plastic inadequately managed"]
ocean_share = mei_c.set_index("Entity")["Share of global plastics emitted to ocean"].sort_values(ascending=False)

focus = ["United States", "Germany", "United Kingdom", "China", "Brazil", "Indonesia", "Philippines", "India"]
compare = pd.DataFrame({
    "Plastic waste (kg/person/yr)": waste_pc.reindex(focus),
    "Share mismanaged (%)": mismanaged_share.reindex(focus),
    "Share of world ocean plastic (%)": ocean_share.reindex(focus),
}).round(1)
compare

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
c1 = compare.sort_values("Plastic waste (kg/person/yr)")
ax1.barh(c1.index, c1["Plastic waste (kg/person/yr)"],
         color=[ACCENT if v == c1["Plastic waste (kg/person/yr)"].max() else GREY for v in c1["Plastic waste (kg/person/yr)"]])
for i, v in enumerate(c1["Plastic waste (kg/person/yr)"]):
    ax1.text(v + 1, i, f"{v:.0f}", va="center", fontsize=9)
ax1.set_title("Who makes the most plastic waste per person"); ax1.set_xlabel("kg per person per year (2010)")

top = ocean_share.head(10).sort_values()
ax2.barh(top.index, top.values, color=[ACCENT if v == top.max() else GREY for v in top.values])
for i, v in enumerate(top.values):
    ax2.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
ax2.set_title("Where ocean plastic actually comes from"); ax2.set_xlabel("Share of global plastic entering the ocean (%)")
ax2.xaxis.set_major_formatter(mtick.PercentFormatter(100))
savefig("03_who_pollutes", "Jambeck et al. (2015); Meijer et al. (2021); Our World in Data")

# %%
top10_share = ocean_share.head(10).sum()
asia_share = mei_r.set_index("Entity")["Share of global plastics emitted to ocean"]
rivers = load("Plastic pollution by top 50 rivers (Meijer et al. 2021)")
rivers_share = rivers["Share of global plastics emitted to ocean"].sum()
print(f"Top 10 countries: {top10_share:.0f}% of plastic entering the ocean")
print("By region:", ", ".join(f"{k} {v:.0f}%" for k, v in asia_share.sort_values(ascending=False).items()))
print(f"The 50 most polluting rivers alone carry {rivers_share:.0f}% of the world's ocean plastic "
      f"(Meijer et al. model over 1,000 rivers in total)")

# %% [markdown]
# **What it means:** rich countries such as the US, UK and Germany produce far more plastic waste per person, but almost all of it is collected and managed, so very little reaches the sea *from their own coasts*. Most ocean plastic comes from places where waste collection is poor, many of them coastal countries with many rivers, especially in South and Southeast Asia.
#
# **Two caveats to keep in mind:**
# * These datasets count where plastic *enters* the ocean, not where it was *bought*. Rich countries have exported large amounts of plastic waste for "recycling", some of which was mismanaged abroad, so they share responsibility.
# * The country figures come from models. Different studies rank countries differently, but they agree that leakage is concentrated where waste management is weak.
#
# So better waste collection in a few dozen countries and river basins could cut ocean plastic dramatically, and that is a hopeful finding.
#
# ---
# ## 4. Forecasting plastic production to 2045
#
# **What you'll learn:** how much plastic the world is likely to make over the next 20 years, and how sure we can be.
#
# ### 4.1 Choosing a model fairly
#
# I tested four simple models of how production grows. To pick one fairly, each model is trained only on data **up to 2005** and asked to predict **2006–2019**, years it hasn't seen. The one with the smallest error wins. This is called **backtesting**, and it stops us from choosing a model just because it looks nice.
#
# | Model | Idea |
# |---|---|
# | Linear | adds the same number of tonnes every year |
# | Exponential | grows by the same percentage every year |
# | Logistic (S-curve) | grows fast, then levels off towards a ceiling |
# | Slowing growth | the growth *rate* keeps falling at a steady pace (as seen in Section 1) |

# %%
def m_linear(train, years):
    t = train.loc[train.index >= train.index.max() - 19]
    return np.polyval(np.polyfit(t.index, t.values, 1), years)

def m_exponential(train, years):
    t = train.loc[train.index >= train.index.max() - 19]
    return np.exp(np.polyval(np.polyfit(t.index, np.log(t.values), 1), years))

def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))

def m_logistic(train, years):
    p, _ = curve_fit(logistic, train.index, train.values, p0=[2000, 0.08, 2030], maxfev=20000,
                     bounds=([train.max(), 0.001, 1950], [1e5, 1, 2200]))
    return logistic(np.asarray(years, float), *p)

def growth_trend(train, start=1975):
    """Fit a straight line to log growth per year (handles the gap 2015->2019 as an average)."""
    s = np.log(train.loc[start:])
    yrs = s.index.values
    rates = np.diff(s.values) / np.diff(yrs)
    mids = (yrs[1:] + yrs[:-1]) / 2
    return np.polyfit(mids, rates, 1), (mids, rates)

def m_slowing(train, years, coef=None):
    coef = coef if coef is not None else growth_trend(train)[0]
    last_y, last_v = train.index.max(), train.iloc[-1]
    out = []
    for y in years:
        steps = np.arange(last_y + 0.5, y, 1.0)
        rate = np.polyval(coef, steps).clip(min=0) if len(steps) else np.array([])
        out.append(last_v * np.exp(rate.sum()))
    return np.array(out)

models = {"Linear": m_linear, "Exponential": m_exponential, "Logistic (S-curve)": m_logistic, "Slowing growth": m_slowing}

train, test = measured.loc[:2005], measured.loc[2006:]
bt = pd.DataFrame({name: f(train, test.index.values) for name, f in models.items()}, index=test.index)
bt["Actual"] = test
mape = bt.drop(columns="Actual").sub(bt.Actual, axis=0).abs().div(bt.Actual, axis=0).mean().sort_values()
print("Average error predicting 2006–2019 from data up to 2005:")
print(mape.map("{:.1%}".format).to_string())
best = mape.index[0]
print(f"\nBest model: {best}")

# %%
fig, ax = plt.subplots()
ax.plot(measured.loc[1980:].index, measured.loc[1980:].values, "o-", color=DARK, ms=3, lw=1.5, label="Actual")
for name in models:
    ax.plot(bt.index, bt[name], lw=2.5 if name == best else 1.2, color=ACCENT if name == best else GREY,
            alpha=1 if name == best else 0.6, label=f"{name} ({mape[name]:.1%} error)")
ax.axvspan(2005.5, 2019.5, color=LIGHT, alpha=0.35)
ax.text(2006, ax.get_ylim()[1] * 0.97, "Test period (hidden from models)", fontsize=9, color=GREY, va="top")
ax.set_title(f"Backtest: '{best}' predicted the unseen years best")
ax.set_ylabel("Million tonnes per year"); ax.legend(frameon=False, fontsize=9, loc="upper left")
savefig("04_backtest", "Geyer et al. (2017); OECD (2022); own analysis")

# %% [markdown]
# ### 4.2 The forecast, with uncertainty
#
# The winning model is refitted on all measured data (1950–2019). The future can't be predicted exactly, so instead of one line I **simulate 10,000 possible futures**. Each one resamples the year-to-year wobbles in the historical growth rate (a *bootstrap*). The shaded band shows where 80% of those futures land.
#
# I then compare my forecast with the official **OECD baseline**, which projects plastic use rising from [460 Mt in 2019 to 1,231 Mt in 2060](https://oecd.org/environment/global-plastic-waste-set-to-almost-triple-by-2060.htm) if no new policies are introduced. The OECD's yearly path is interpolated at a constant growth rate between those two points.

# %%
H = np.arange(2020, 2046)
fit_fn = models[best]
central = pd.Series(fit_fn(measured, H), index=H)

# Bootstrap: resample residuals around the growth-rate trend (blocks of 5 years keep realistic runs)
coef, (mids, rates) = growth_trend(measured)
resid = rates - np.polyval(coef, mids)
N, block = 10_000, 5
sims = np.empty((N, len(H)))
for i in range(N):
    starts = rng.integers(0, len(resid) - block, size=len(H) // block + 1)
    noise = np.concatenate([resid[s:s + block] for s in starts])[:len(H)]
    r = (np.polyval(coef, H - 0.5).clip(min=0) + noise)
    sims[i] = measured.iloc[-1] * np.exp(np.cumsum(r))
band = pd.DataFrame({"p10": np.percentile(sims, 10, 0), "median": np.median(sims, 0), "p90": np.percentile(sims, 90, 0)}, index=H)

oecd_rate = (1231 / 460) ** (1 / (2060 - 2019))
oecd = pd.Series(460 * oecd_rate ** (H - 2019), index=H)

print(f"OECD baseline implies {oecd_rate - 1:.1%} growth a year")
summary = pd.DataFrame({"My forecast (median)": band["median"], "Low (10%)": band.p10, "High (90%)": band.p90,
                        "OECD baseline": oecd}).loc[[2025, 2030, 2035, 2040, 2045]].round(0)
summary

# %%
fig, ax = plt.subplots()
ax.plot(production.loc[1980:].index, production.loc[1980:].values, color=DARK, lw=2, label="Historical")
ax.fill_between(H, band.p10, band.p90, color=ACCENT, alpha=0.2, label="My forecast, 80% range")
ax.plot(H, band["median"], color=ACCENT, lw=2.5, label="My forecast, median")
ax.plot(H, oecd, color=GREY, lw=2, ls="--", label="OECD baseline (2022)")
ax.annotate(f"{band['median'].loc[2045]:,.0f} Mt", xy=(2045, band['median'].loc[2045]), xytext=(2040.5, band['median'].loc[2045] * 1.12),
            color=ACCENT, fontweight="bold")
ax.axvline(2019.5, color=LIGHT, lw=1)
ax.set_title(f"By 2045 the world could be making ~{band['median'].loc[2045]/production.loc[2019]:.1f}x as much plastic as in 2019")
ax.set_ylabel("Million tonnes per year"); ax.legend(frameon=False, loc="upper left")
savefig("05_forecast_2045", "Geyer et al. (2017); OECD (2022); own forecast")

# %% [markdown]
# **What it means:** for the next few years my model and the OECD's agree closely, even though they work in completely different ways. Mine only extrapolates the historical trend, while the OECD's models the whole world economy. After about 2035 they diverge: my model assumes growth keeps slowing as it has since the 1970s, while the OECD expects booming economies in Asia and Africa to keep demand rising. So **my forecast is the cautious, lower estimate, and the OECD's is the higher one**. The truth is likely somewhere between, unless new policies (such as the UN plastics treaty under negotiation) change the path.
#
# ---
# ## 5. How much more damage in the next 20 years?
#
# **What you'll learn:** what the forecast means for waste and for plastic escaping into nature.
#
# To turn production into impact, I use the ratios in the OECD's own figures:
# * **Waste:** in 2019, [353 Mt of plastic waste](https://oecd.org/environment/global-plastic-waste-set-to-almost-triple-by-2060.htm) were generated from 460 Mt of use.
# * **Leakage into the environment:** 22 Mt in 2019, projected to reach [44 Mt a year by 2060](https://oecd.org/environment/global-plastic-waste-set-to-almost-triple-by-2060.htm). The leakage rate per tonne used is interpolated between those two points.

# %%
waste_ratio = 353 / 460
leak_2019, leak_2060 = 22 / 460, 44 / 1231
leak_rate = pd.Series(np.interp(H, [2019, 2060], [leak_2019, leak_2060]), index=H)

next20 = range(2026, 2046)
prod20 = sims[:, [list(H).index(y) for y in next20]]
cum_prod = prod20.sum(1)
cum_leak = (prod20 * leak_rate.loc[list(next20)].values).sum(1)
cum_waste = prod20.sum(1) * waste_ratio

ever_to_2025 = cumulative.loc[2019] + band["median"].loc[2020:2025].sum()
oecd20 = oecd.loc[2026:2045]
impact = pd.DataFrame({
    "my forecast (median)": [np.median(cum_prod), np.median(cum_waste), np.median(cum_leak)],
    "low (10%)": [np.percentile(cum_prod, 10), np.percentile(cum_waste, 10), np.percentile(cum_leak, 10)],
    "high (90%)": [np.percentile(cum_prod, 90), np.percentile(cum_waste, 90), np.percentile(cum_leak, 90)],
    "using OECD path": [oecd20.sum(), oecd20.sum() * waste_ratio, (oecd20 * leak_rate.loc[2026:2045]).sum()],
}, index=["Plastic produced 2026–2045 (Mt)", "Plastic waste 2026–2045 (Mt)", "Plastic leaking into nature 2026–2045 (Mt)"]).round(0)
print(f"Plastic ever made up to 2025 (estimated): {ever_to_2025/1000:.1f} billion tonnes")
print(f"Plastic made in the next 20 years: {np.median(cum_prod)/1000:.1f} billion tonnes "
      f"= {np.median(cum_prod)/ever_to_2025:.0%} of everything made in the previous 75 years")
impact

# %% [markdown]
# ### 5.1 Floating plastic in the ocean
#
# Lebreton et al. (2019) modelled how floating plastic builds up in the ocean under three scenarios: emissions keep **growing**, stay **level** after 2020, or **stop completely** in 2020. Their key insight is that big pieces of plastic slowly break into **microplastics**, so ocean pollution keeps rising for decades *even if we stopped polluting today*.

# %%
leb = load("Missing plastic budget (Lebreton et al. 2019)")
leb["total_mt"] = (leb.iloc[:, 2] + leb.iloc[:, 3]) / 1e6
leb["micro_mt"] = leb.iloc[:, 3] / 1e6
piv = leb.pivot(index="Year", columns="Entity", values="total_mt")
micro = leb.pivot(index="Year", columns="Entity", values="micro_mt")

fig, ax = plt.subplots()
styles = {"Emissions growth to 2050": (ACCENT, 2.5, "-"), "Emissions level to 2020": (GREY, 2, "-"), "Emissions stop in 2020": (DARK, 2, "--")}
for k, (c, lw, ls) in styles.items():
    ax.plot(piv.index, piv[k], color=c, lw=lw, ls=ls, label=k.replace("Emissions", "Pollution"))
    ax.text(2050.5, piv[k].loc[2050], f"{piv[k].loc[2050]:.1f} Mt", color=c, va="center", fontsize=9)
ax.axvspan(2025, 2045, color=LIGHT, alpha=0.3); ax.text(2026, ax.get_ylim()[1] * 0.95, "next 20 years", fontsize=9, color=GREY, va="top")
g25, g45 = piv["Emissions growth to 2050"].loc[[2025, 2045]]
ax.set_title(f"Floating ocean plastic could grow {g45/g25:.1f}x between 2025 and 2045 if pollution keeps rising")
ax.set_ylabel("Million tonnes of floating plastic"); ax.legend(frameon=False, loc="upper left")
savefig("06_ocean_plastic_scenarios", "Lebreton et al. (2019); Our World in Data")

s25, s45 = piv["Emissions stop in 2020"].loc[[2025, 2045]]
m25, m45 = micro["Emissions stop in 2020"].loc[[2025, 2045]]
print(f"Even if all pollution had stopped in 2020, floating plastic would still rise {s45/s25 - 1:+.0%} from 2025 to 2045, "
      f"and microplastics alone would rise {m45/m25 - 1:+.0%}.")

# %% [markdown]
# **What it means:** plastic doesn't disappear, it gets smaller. That's why stopping pollution sooner matters so much more than cleaning up later.
#
# ---
# ## 6. Is there any good news?
#
# Yes. The OECD also modelled what happens if countries act together. Under its **Regional Action** scenario, plastic leaking into the environment in 2060 would be [62% lower than the baseline](https://www.oecd.org/en/publications/global-plastics-outlook_aa1edf33-en/full-report/component-14.html), and the share of waste recycled would rise from 17% to 40%. Section 3 showed why that's achievable: ocean plastic is concentrated in a limited number of places where better waste collection makes a big difference.
#
# What helps most, according to the research used here:
# 1. **Waste collection** in fast-growing economies, which stops leakage at the source.
# 2. **Using less single-use plastic.** Packaging is the largest source of short-lived plastic waste.
# 3. **Designing for recycling,** and making recycled plastic cheaper than new plastic.
# 4. **Not exporting plastic waste** to countries that can't manage it.

# %% [markdown]
# ---
# ## Key findings

# %%
from IPython.display import Markdown
findings = f"""
1. **Plastic is a recent problem.** Production grew from {production.loc[1950]:.0f} Mt in 1950 to {production.loc[2019]:.0f} Mt in 2019 ({growth:,.0f}x). **Half of all plastic ever made was produced after {half_year}.**
2. **Most of it is never recycled.** In 2015, {hist['Recycled'].iloc[-1]:.0f}% of plastic waste was recycled, {hist['Incinerated'].iloc[-1]:.0f}% burned and {hist['Discarded'].iloc[-1]:.0f}% discarded.
3. **Who uses the most plastic is not who leaks the most.** Americans generate about {waste_pc['United States']:.0f} kg of plastic waste a person each year, yet the top 10 leaking countries account for {top10_share:.0f}% of ocean plastic, and just 50 rivers carry {rivers_share:.0f}%.
4. **My forecast:** about {band['median'].loc[2045]:,.0f} Mt a year by 2045 (80% range {band.p10.loc[2045]:,.0f}–{band.p90.loc[2045]:,.0f}). It matches the OECD baseline closely to 2030 ({band['median'].loc[2030]:,.0f} vs {oecd.loc[2030]:,.0f} Mt) but is more cautious by 2045 (OECD: {oecd.loc[2045]:,.0f} Mt). The backtested model was off by only {mape[best]:.0%} on years it hadn't seen.
5. **The next 20 years:** about {np.median(cum_prod)/1000:.1f} billion tonnes of new plastic ({oecd20.sum()/1000:.1f} on the OECD path), nearly as much as **everything made in the previous 75 years**, with roughly {np.median(cum_leak):,.0f}–{(oecd20 * leak_rate.loc[2026:2045]).sum():,.0f} Mt leaking into nature.
6. **Plastic doesn't go away, it breaks down.** Even if pollution had stopped in 2020, floating ocean plastic would still grow {s45/s25 - 1:.0%} by 2045 as it breaks into microplastics.
"""
Markdown(findings)

# %% [markdown]
# ## Limitations
#
# * **Data age.** The detailed country and fate data comes from 2010–2019 studies, and newer global production estimates use slightly different definitions.
# * **The 2016–2018 production figures are interpolated** by Our World in Data, so the model trains only on measured years.
# * **The forecast is trend-based.** It assumes no major new policy, recession or technology shift. A strong UN plastics treaty would make it too high.
# * **Impact ratios are borrowed from the OECD,** so the waste and leakage estimates inherit the OECD model's assumptions.
# * **The ocean scenarios cover floating plastic only,** which is a small part of all ocean plastic; much of it sinks to the seafloor.
#
# ## References
#
# * Geyer, R., Jambeck, J. R. & Law, K. L. (2017). Production, use, and fate of all plastics ever made. *Science Advances* 3(7).
# * Jambeck, J. R. et al. (2015). Plastic waste inputs from land into the ocean. *Science* 347(6223).
# * Meijer, L. J. J. et al. (2021). More than 1000 rivers account for 80% of global riverine plastic emissions into the ocean. *Science Advances* 7(18).
# * Lebreton, L., Egger, M. & Slat, B. (2019). A global mass budget for positively buoyant macroplastic debris in the ocean. *Scientific Reports* 9.
# * OECD (2022). *Global Plastics Outlook: Policy Scenarios to 2060.* [Press release](https://oecd.org/environment/global-plastic-waste-set-to-almost-triple-by-2060.htm).
# * Ritchie, H., Samborska, V. & Roser, M. *Plastic Pollution.* [Our World in Data](https://ourworldindata.org/plastic-pollution).
