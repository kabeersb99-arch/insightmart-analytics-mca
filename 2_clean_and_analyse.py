import numpy as np, pandas as pd, json, warnings
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

W = "./"
raw = pd.read_csv(W + "insightmart_raw.csv")
R = {}                      # results store
log = []                    # cleaning log rows

def L(step, issue, count, action):
    log.append({"Step": step, "Issue found": issue, "Rows affected": int(count), "Action taken": action})

R["raw_rows"] = len(raw)
R["raw_revenue"] = float(raw.order_value.sum())
R["raw_orders"] = int(raw.order_placed.sum())

# ------------------------------------------------------------- CLEANING
df = raw.copy()
# 1 duplicates
d = df.duplicated(subset="session_id").sum()
df = df.drop_duplicates(subset="session_id", keep="first")
L(1, "Duplicate sessions (same session_id repeated)", d, "Kept first copy, removed the rest")
# 2 labels
before = {c: df[c].nunique() for c in ["device", "region", "channel"]}
m_dev = {"mobile": "Mobile", "mob": "Mobile", "desktop": "Desktop", "tablet": "Tablet"}
dn = df.device.astype("string").str.strip().str.lower()
bad_dev = (df.device.notna() & ~df.device.isin(["Mobile", "Desktop", "Tablet"])).sum()
df["device"] = dn.map(m_dev)
rn = df.region.astype("string").str.strip().str.title()
bad_reg = (df.region.notna() & ~df.region.isin(["North", "South", "East", "West", "Central"])).sum()
df["region"] = rn
cn = df.channel.astype("string").str.strip().str.lower().str.replace("-", " ")
m_ch = {"organic search": "Organic Search", "paid ads": "Paid Ads", "social media": "Social Media",
        "email": "Email", "direct": "Direct"}
bad_ch = (df.channel.notna() & ~df.channel.isin(list(m_ch.values()))).sum()
df["channel"] = cn.map(m_ch)
L(2, "Inconsistent device labels (mobile / MOBILE / Mob / 'Desktop ')", bad_dev, "Trimmed spaces, fixed case, mapped to Mobile / Desktop / Tablet")
L(2, "Inconsistent region labels (NORTH / 'south ')", bad_reg, "Trimmed spaces, converted to proper case")
L(2, "Inconsistent channel labels (paid ads / Paid-Ads)", bad_ch, "Mapped to the 5 standard channel names")
# 3 missing categories
for c in ["region", "device", "channel"]:
    n = df[c].isna().sum()
    df[c] = df[c].fillna("Unknown")
    L(3, f"Missing {c}", n, "Labelled 'Unknown' (row kept so volumes stay correct)")
# 4 dates
df["session_date"] = pd.to_datetime(df.session_date)
fut = (df.session_date > "2026-09-30").sum()
df = df[df.session_date <= "2026-09-30"]
L(4, "Future-dated sessions (after 30-Sep-2026)", fut, "Removed - date is impossible")
# 5 response time
neg = (df.response_time_ms <= 0).sum()
sec = ((df.response_time_ms > 0) & (df.response_time_ms < 20)).sum()
df.loc[(df.response_time_ms > 0) & (df.response_time_ms < 20), "response_time_ms"] *= 1000
med_rt = df.loc[df.response_time_ms > 0].groupby(["device", "region"]).response_time_ms.median()
bad = df.response_time_ms <= 0
df.loc[bad, "response_time_ms"] = [med_rt.get((a, b), df.response_time_ms[df.response_time_ms > 0].median())
                                   for a, b in zip(df.loc[bad, "device"], df.loc[bad, "region"])]
L(5, "Response time in seconds instead of milliseconds (< 20)", sec, "Multiplied by 1000 to convert to ms")
L(5, "Zero / negative response time", neg, "Replaced with median of same device + region")
# 6 discount
bd = df.discount_pct.notna() & ((df.discount_pct < 0) | (df.discount_pct > 60))
med_disc = df.loc[df.discount_pct.between(0, 60)].groupby("channel").discount_pct.median()
df.loc[bd, "discount_pct"] = df.loc[bd, "channel"].map(med_disc).fillna(df.discount_pct.median())
L(6, "Invalid discount (below 0% or above 60%)", bd.sum(), "Replaced with median discount of the same channel")
# 7 rating
br = df.rating.notna() & ~df.rating.between(1, 5)
df.loc[br, "rating"] = np.nan
L(7, "Invalid rating (outside 1-5)", br.sum(), "Set to blank (not guessed)")
# 8 order value
mv = (df.order_placed == 1) & df.order_value.isna()
cat_med = df.loc[df.order_placed == 1].groupby("product_category").order_value.median()
ratio = df.order_value / df.product_category.map(cat_med)
big_err = (df.order_placed == 1) & (ratio > 30)
big_ok = (df.order_placed == 1) & (ratio > 5) & (ratio <= 30)
df = df[~(mv | big_err)]
L(8, "Order placed but order value missing", mv.sum(), "Removed - revenue cannot be guessed")
L(8, "Extreme order value (> 30x category median, typing error)", big_err.sum(), "Removed")
L(8, "Large but genuine-looking bulk orders (5x-30x median)", big_ok.sum(), "Kept and flagged; medians used to avoid distortion")
df = df.reset_index(drop=True)
R["clean_rows"] = len(df)

# --------------------------------------------------- derived fields
df["year_month"] = df.session_date.dt.strftime("%Y-%m")
df["month_name"] = df.session_date.dt.strftime("%b")
df["day_of_week"] = df.session_date.dt.day_name()
df["is_festive"] = df.session_date.dt.month.isin([10, 11, 12]).astype(int)
df["profit"] = df.order_value - df.order_cost
df["margin_pct"] = (df.profit / df.order_value * 100).round(2)
df["discount_band"] = pd.cut(df.discount_pct, [-0.1, 5, 10, 15, 100], labels=["0-5%", "5-10%", "10-15%", "15%+"])
df["rt_band"] = pd.cut(df.response_time_ms, [0, 800, 1200, 2000, 1e9],
                       labels=["Fast (<0.8s)", "Normal (0.8-1.2s)", "Slow (1.2-2s)", "Very slow (>2s)"])
df["bulk_order_flag"] = ((df.order_value / df.product_category.map(cat_med)) > 5).astype(int)
df["available"] = 1 - df.outage_flag
df.to_csv(W + "insightmart_clean.csv", index=False)
R["clean_revenue"] = float(df.order_value.sum())
R["clean_orders"] = int(df.order_placed.sum())
R["dup_removed"] = int(d)

# ------------------------------------------------------------- KPIs
def kpis(g):
    s = len(g); o = g.order_placed.sum(); c = g.added_to_cart.sum()
    rev = g.order_value.sum(); prof = g.profit.sum()
    return pd.Series({
        "Sessions": s, "Orders": o, "Revenue": rev,
        "AOV": rev / o if o else np.nan,
        "Conversion %": o / s * 100,
        "Abandon %": (1 - o / c) * 100 if c else np.nan,
        "Margin %": prof / rev * 100 if rev else np.nan,
        "Rating": g.rating.mean(),
        "Resp ms (median)": g.response_time_ms.median(),
        "Resp ms (P95)": g.response_time_ms.quantile(.95),
        "Error %": g.error_flag.mean() * 100,
        "Avail %": g.available.mean() * 100,
    })

K = kpis(df); R["kpi"] = K.to_dict()
cust = df.groupby("customer_id").agg(sessions=("session_id", "count"), orders=("order_placed", "sum"), rev=("order_value", "sum"))
buyers = cust[cust.orders > 0]
R["buyers"] = len(buyers); R["repeat_rate"] = float((buyers.orders >= 2).mean() * 100)
R["customers"] = df.customer_id.nunique()

monthly = df.groupby("year_month").apply(kpis)
monthly.to_csv(W + "monthly_kpi.csv")
R["monthly"] = monthly.round(2).to_dict("index")

dims = {}
for dcol in ["device", "region", "channel", "customer_segment", "product_category", "city_tier"]:
    t = df.groupby(dcol).apply(kpis)
    dims[dcol] = t
    t.to_csv(W + f"dim_{dcol}.csv")
R["dims"] = {k: v.round(2).to_dict("index") for k, v in dims.items()}

# funnel
fun = pd.Series({"Sessions": len(df), "Viewed product": df.viewed_product.sum(), "Added to cart": df.added_to_cart.sum(),
                 "Started checkout": df.started_checkout.sum(), "Payment attempted": df.payment_attempted.sum(),
                 "Order placed": df.order_placed.sum()})
R["funnel"] = fun.to_dict()
fun_dev = df.groupby("device")[["viewed_product", "added_to_cart", "started_checkout", "payment_attempted", "order_placed"]].sum()
fun_dev.insert(0, "sessions", df.groupby("device").size())
R["funnel_dev"] = fun_dev.to_dict("index")

# response-time bands
rtb = df.groupby("rt_band").apply(kpis)
R["rtb"] = rtb.round(2).to_dict("index")
disc_b = df[df.order_placed == 1].groupby("discount_band").agg(orders=("order_placed", "sum"), rev=("order_value", "sum"),
                                                              prof=("profit", "sum"))
disc_b["margin"] = disc_b.prof / disc_b.rev * 100
R["disc_b"] = disc_b.round(2).to_dict("index")

# pareto
cs = buyers.sort_values("rev", ascending=False)
top10 = cs.rev.head(int(len(cs) * .10)).sum() / cs.rev.sum() * 100
top20 = cs.rev.head(int(len(cs) * .20)).sum() / cs.rev.sum() * 100
R["pareto10"] = float(top10); R["pareto20"] = float(top20)

# ------------------------------------------------ statistics
o = df[df.order_placed == 1]
R["skew_order_value"] = float(o.order_value.skew()); R["mean_ov"] = float(o.order_value.mean()); R["med_ov"] = float(o.order_value.median())
R["mean_rt"] = float(df.response_time_ms.mean()); R["med_rt"] = float(df.response_time_ms.median())
R["skew_rt"] = float(df.response_time_ms.skew())
R["rating_mean"] = float(df.rating.mean()); R["rating_sd"] = float(df.rating.std())

num = df[["response_time_ms", "error_flag", "viewed_product", "added_to_cart", "order_placed", "discount_pct", "margin_pct", "rating", "session_duration_sec"]]
corr_p = num.corr(method="pearson"); corr_s = num.corr(method="spearman")
R["corr_rt_order_p"] = float(corr_p.loc["response_time_ms", "order_placed"])
R["corr_rt_order_s"] = float(corr_s.loc["response_time_ms", "order_placed"])
R["corr_rt_err_s"] = float(corr_s.loc["response_time_ms", "error_flag"])
R["corr_rt_rating_s"] = float(corr_s.loc["response_time_ms", "rating"])
R["corr_disc_margin_p"] = float(corr_p.loc["discount_pct", "margin_pct"])
R["corr_rating_order"] = float(corr_s.loc["rating", "margin_pct"])
R["corr_err_order_p"] = float(corr_p.loc["error_flag", "order_placed"])

# H1 mobile vs desktop conversion (two-proportion z-test)
def prop_test(a_hit, a_n, b_hit, b_n):
    p1, p2 = a_hit / a_n, b_hit / b_n
    p = (a_hit + b_hit) / (a_n + b_n)
    se = np.sqrt(p * (1 - p) * (1 / a_n + 1 / b_n))
    z = (p1 - p2) / se
    return p1, p2, z, 2 * (1 - stats.norm.cdf(abs(z)))
mob = df[df.device == "Mobile"]; dsk = df[df.device == "Desktop"]
R["H1"] = dict(zip(["p_mob", "p_desk", "z", "p"], prop_test(mob.order_placed.sum(), len(mob), dsk.order_placed.sum(), len(dsk))))
# H2 response time slow vs fast conversion (chi-square) + mann-whitney on rt for orders vs non orders
fast = df[df.response_time_ms < 800]; slow = df[df.response_time_ms > 1500]
R["H2"] = dict(zip(["p_fast", "p_slow", "z", "p"], prop_test(fast.order_placed.sum(), len(fast), slow.order_placed.sum(), len(slow))))
R["H2"]["n_fast"] = len(fast); R["H2"]["n_slow"] = len(slow)
mw = stats.mannwhitneyu(df[df.order_placed == 1].response_time_ms, df[df.order_placed == 0].response_time_ms)
R["H2_mw_p"] = float(mw.pvalue)
R["rt_orders_med"] = float(df[df.order_placed == 1].response_time_ms.median()); R["rt_noorders_med"] = float(df[df.order_placed == 0].response_time_ms.median())
# H3 pareto -> above
# H4 discount vs margin -> corr
# H5 regions chi-square on conversion
ct = pd.crosstab(df.region[df.region != "Unknown"], df.order_placed[df.region != "Unknown"])
chi, pchi, _, _ = stats.chi2_contingency(ct)
R["H5"] = {"chi2": float(chi), "p": float(pchi)}
# error vs conversion
e1 = df[df.error_flag == 1]; e0 = df[df.error_flag == 0]
R["err_conv"] = prop_test(e1.order_placed.sum(), len(e1), e0.order_placed.sum(), len(e0))[:2]
R["err_n"] = len(e1)
# ANOVA of discount by channel
groups = [g.discount_pct.dropna() for _, g in o.groupby("channel")]
f, pa = stats.f_oneway(*groups); R["anova_disc_channel"] = {"F": float(f), "p": float(pa)}
# 95% CI overall conversion
p = K["Conversion %"] / 100; n = len(df); se = np.sqrt(p * (1 - p) / n)
R["conv_ci"] = [float((p - 1.96 * se) * 100), float((p + 1.96 * se) * 100)]

# ---------------------------------------------------------- forecast
mrev = monthly.Revenue.copy(); msess = monthly.Sessions.copy(); idx = list(mrev.index)
act = mrev.iloc[-3:].values
train_r = mrev.iloc[:-3]; train_s = msess.iloc[:-3]
def err(f):
    f = np.array(f, dtype=float); mae = np.mean(np.abs(act - f)); mape = np.mean(np.abs((act - f) / act)) * 100
    rmse = np.sqrt(np.mean((act - f) ** 2)); return float(mae), float(rmse), float(mape)
def traffic_method(tr_r, tr_s, ly_s):
    # forecast sessions = same month last year x YoY traffic growth; revenue = sessions x revenue-per-session (last 6 months)
    g = tr_s.iloc[-9:].sum() / tr_s.iloc[-21:-12].sum()
    rps = tr_r.iloc[-6:].sum() / tr_s.iloc[-6:].sum()
    return [s_ * g * rps for s_ in ly_s], g, rps
f_naive = [train_r.iloc[-1]] * 3
f_snaive = [train_r.iloc[-12 + i] for i in range(3)]
g_tr = train_r.iloc[-9:].sum() / train_r.iloc[-21:-12].sum()
f_growth = [train_r.iloc[-12 + i] * g_tr for i in range(3)]
f_traffic, g_s, rps = traffic_method(train_r, train_s, [train_s.iloc[-12 + i] for i in range(3)])
R["fc_eval"] = {"Naive (repeat last month)": err(f_naive),
                "Seasonal naive (same month last year)": err(f_snaive),
                "Seasonal naive x revenue growth": err(f_growth),
                "Traffic forecast x revenue per session": err(f_traffic)}
R["fc_pred_traffic"] = [float(x) for x in f_traffic]; R["fc_pred_growth"] = [float(x) for x in f_growth]; R["fc_actual"] = act.tolist()
R["fc_test_months"] = idx[-3:]; R["fc_traffic_g"] = float(g_s); R["fc_rps"] = float(rps)
# final forecast with all data: best method on the holdout = Seasonal naive x revenue growth
best = min(R["fc_eval"], key=lambda k: R["fc_eval"][k][2]); R["fc_best"] = best
gfull = mrev.iloc[-9:].sum() / mrev.iloc[-21:-12].sum()
last_year = [float(mrev.loc["2025-10"]), float(mrev.loc["2025-11"]), float(mrev.loc["2025-12"])]
base = [x * gfull for x in last_year]
fut_months = ["2026-10", "2026-11", "2026-12"]
band = R["fc_eval"][best][2] / 100
R["fc_base"] = [float(b) for b in base]
R["fc_last_year"] = last_year
R["fc_growth_full"] = float(gfull); R["fc_band"] = float(band * 100)
# scenarios
mob_c = len(df[(df.device=="Mobile")&(df.order_placed==1)])/len(df[df.device=="Mobile"])
dsk_c = len(df[(df.device=="Desktop")&(df.order_placed==1)])/len(df[df.device=="Desktop"])
mob_share = len(df[df.device=="Mobile"]) / len(df); R["mob_share"] = float(mob_share)
gap = dsk_c - mob_c
up_pp = gap * 0.25 * mob_share * 100                       # close 25% of mobile-desktop gap
R["up_conv_pp"] = float(up_pp); up_pct = up_pp / K["Conversion %"]
R["up_rev_pct"] = float(up_pct * 100)
feb = monthly.loc["2026-02", "Conversion %"]; other = monthly.drop("2026-02")["Conversion %"].mean()
shock = feb / other - 1; R["feb_conv"] = float(feb); R["other_conv"] = float(other); R["shock_pct"] = float(shock * 100)
g_half = 1 + (gfull - 1) / 2
down = [last_year[0] * g_half, last_year[1] * g_half * (1 + shock), last_year[2] * g_half]
up = [b_ * (1 + up_pct) for b_ in base]
R["fc_up"] = [float(x) for x in up]; R["fc_down"] = [float(x) for x in down]; R["g_half"] = float(g_half)
R["fc_months"] = fut_months
R["rev_by_month"] = mrev.round(0).to_dict()

# -------------------------------------------------------------- CHARTS
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BL, OR, GR, RD = "#1f4e79", "#e07b00", "#7a7a7a", "#b22222"

# 1 monthly revenue
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.bar(monthly.index, monthly.Revenue / 1e5, color=BL)
ax.set_ylabel("Revenue (INR lakh)"); ax.set_title("Monthly revenue, Oct 2024 - Sep 2026")
ax.set_xticks(range(len(monthly))); ax.set_xticklabels(monthly.index, rotation=90, fontsize=7)
plt.tight_layout(); plt.savefig(W + "c1_revenue.png"); plt.close()
# 2 funnel
fig, ax = plt.subplots(figsize=(6.5, 2.8))
vals = fun.values; labs = fun.index
ax.barh(labs[::-1], vals[::-1], color=BL)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 300, i, f"{int(v):,} ({v / vals[0] * 100:.1f}%)", va="center", fontsize=8)
ax.set_xlim(0, vals[0] * 1.3); ax.set_title("Conversion funnel (all sessions)")
plt.tight_layout(); plt.savefig(W + "c2_funnel.png"); plt.close()
# 3 conversion by device & region
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6))
t = dims["device"]["Conversion %"].sort_values()
axs[0].barh(t.index, t.values, color=[RD if v == t.min() else BL for v in t.values]); axs[0].set_title("Conversion % by device")
for i, v in enumerate(t.values): axs[0].text(v + .05, i, f"{v:.2f}", va="center", fontsize=8)
t = dims["region"]["Conversion %"].drop("Unknown", errors="ignore").sort_values()
axs[1].barh(t.index, t.values, color=[RD if v == t.min() else BL for v in t.values]); axs[1].set_title("Conversion % by region")
for i, v in enumerate(t.values): axs[1].text(v + .05, i, f"{v:.2f}", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(W + "c3_conv_dev_reg.png"); plt.close()
# 4 response time vs conversion (bands)
fig, ax = plt.subplots(figsize=(6.5, 2.6))
t = rtb["Conversion %"]
ax.bar(t.index, t.values, color=[BL, BL, OR, RD]); ax.set_ylabel("Conversion %"); ax.set_title("Conversion falls as response time rises")
for i, v in enumerate(t.values): ax.text(i, v + .1, f"{v:.2f}%", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(W + "c4_rt_conv.png"); plt.close()
# 5 channel revenue vs margin
fig, ax = plt.subplots(figsize=(6.5, 2.8))
t = dims["channel"]
ax.scatter(t["Revenue"] / 1e5, t["Margin %"], s=t["Orders"] / 2, color=BL, alpha=.7)
for n_, r_ in t.iterrows(): ax.annotate(n_, (r_["Revenue"] / 1e5, r_["Margin %"]), fontsize=8, xytext=(5, 5), textcoords="offset points")
ax.set_xlabel("Revenue (INR lakh)"); ax.set_ylabel("Margin %"); ax.set_title("Channels: revenue vs margin (bubble = orders)")
plt.tight_layout(); plt.savefig(W + "c5_channel.png"); plt.close()
# 6 category margin
fig, ax = plt.subplots(figsize=(6.5, 2.6))
t = dims["product_category"].sort_values("Margin %")
ax.barh(t.index, t["Margin %"], color=[RD if v < 15 else BL for v in t["Margin %"]]); ax.set_title("Profit margin % by product category")
for i, v in enumerate(t["Margin %"].values): ax.text(v + .3, i, f"{v:.1f}%", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(W + "c6_cat_margin.png"); plt.close()
# 7 forecast
fig, ax = plt.subplots(figsize=(6.5, 2.9))
hist = monthly.Revenue / 1e5
ax.plot(hist.index, hist.values, color=BL, marker="o", ms=3, label="Actual")
ax.plot(fut_months, np.array(R["fc_base"]) / 1e5, color=OR, marker="o", ms=3, label="Base forecast")
ax.plot(fut_months, np.array(R["fc_up"]) / 1e5, color="green", ls="--", marker="o", ms=3, label="Upside")
ax.plot(fut_months, np.array(R["fc_down"]) / 1e5, color=RD, ls="--", marker="o", ms=3, label="Downside")
allx = list(hist.index) + fut_months
ax.set_xticks(range(len(allx))); ax.set_xticklabels(allx, rotation=90, fontsize=7)
ax.set_ylabel("INR lakh"); ax.set_title("Revenue forecast, Oct-Dec 2026"); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(W + "c7_forecast.png"); plt.close()
# 8 discount band margin
fig, ax = plt.subplots(figsize=(6.5, 2.5))
t = disc_b["margin"]
ax.bar(t.index.astype(str), t.values, color=[BL, BL, OR, RD]); ax.set_title("Profit margin % by discount band (orders only)")
for i, v in enumerate(t.values): ax.text(i, v + .3, f"{v:.1f}%", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(W + "c8_disc_margin.png"); plt.close()

# save log and results
pd.DataFrame(log).to_csv(W + "cleaning_log.csv", index=False)
json.dump(R, open(W + "results.json", "w"), indent=1, default=lambda x: float(x) if hasattr(x, "__float__") else str(x))
print(pd.DataFrame(log).to_string())
print()
print("RAW rows", R["raw_rows"], "-> CLEAN", R["clean_rows"], "| raw revenue", round(R["raw_revenue"]), "clean revenue", round(R["clean_revenue"]))
print(K.round(2).to_string())
print("repeat rate", round(R["repeat_rate"], 1), "buyers", R["buyers"], "customers", R["customers"])
for k in ["device", "region", "channel", "customer_segment", "product_category", "city_tier"]:
    print("\n", k); print(dims[k][["Sessions", "Orders", "Revenue", "AOV", "Conversion %", "Abandon %", "Margin %", "Rating", "Resp ms (median)", "Error %"]].round(2).to_string())
print("\nRT bands"); print(rtb[["Sessions", "Conversion %", "Error %", "Rating"]].round(2))
print("\nDisc bands"); print(disc_b.round(2))
print("\nfunnel", fun.to_dict())
print("\nH1", R["H1"]); print("H2", R["H2"], R["H2_mw_p"]); print("H5", R["H5"]); print("err conv", R["err_conv"], R["err_n"])
print("corr", {k: round(v, 3) for k, v in R.items() if k.startswith("corr")})
print("pareto", top10, top20); print("anova", R["anova_disc_channel"])
print("fc eval"); [print(k, [round(x,1) for x in v]) for k,v in R["fc_eval"].items()]; print("best", R["fc_best"], "base", [round(x) for x in base], "up", [round(x) for x in R["fc_up"]], "down", [round(x) for x in R["fc_down"]], "band", R["fc_band"], "growth", gfull, "g_half", g_half, "up_pp", R["up_conv_pp"], "up%", R["up_rev_pct"], "shock", R["shock_pct"], R["feb_conv"], R["other_conv"])
print("monthly rev"); print((monthly.Revenue / 1e5).round(1).to_string())
print("monthly conv"); print(monthly["Conversion %"].round(2).to_string())
print("resp"); print(monthly["Resp ms (median)"].round(0).to_string())
