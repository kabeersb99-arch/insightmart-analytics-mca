"""
InsightMart India - SIMULATED dataset generator (for academic use only).
All data is artificial. Fixed seed => same data every run.
Period: Oct 2024 - Sep 2026 (24 months), one row = one website/app session.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def logit(p):
    return np.log(p / (1 - p))

# ---------------------------------------------------------------- customers
N_CUST = 12000
cust = pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(1, N_CUST + 1)]})
cust["region"] = rng.choice(["North", "South", "West", "East", "Central"], N_CUST,
                            p=[.28, .27, .25, .12, .08])
cust["city_tier"] = rng.choice(["Tier 1", "Tier 2", "Tier 3"], N_CUST, p=[.40, .35, .25])
cust["customer_segment"] = rng.choice(["New", "Returning", "Loyal"], N_CUST, p=[.50, .33, .17])
mob_p = np.where(cust.city_tier == "Tier 3", .72, np.where(cust.city_tier == "Tier 2", .64, .55))
u = rng.random(N_CUST)
cust["device"] = np.where(u < mob_p, "Mobile", np.where(u < mob_p + (1 - mob_p) * .78, "Desktop", "Tablet"))
weights = cust.customer_segment.map({"New": 1.0, "Returning": 2.2, "Loyal": 4.0}).values
weights = weights / weights.sum()

# ---------------------------------------------------------------- sessions
months = pd.period_range("2024-10", "2026-09", freq="M")
season = {1: .95, 2: .92, 3: .95, 4: .95, 5: .93, 6: .88, 7: .88, 8: .95, 9: 1.0, 10: 1.35, 11: 1.30, 12: 1.12}
rows_per_month = []
for i, m in enumerate(months):
    n = int(2700 * (1.018 ** i) * season[m.month])
    rows_per_month.append(n)
N = sum(rows_per_month)

month_idx = np.concatenate([[i] * n for i, n in enumerate(rows_per_month)])
period = np.array(months)[month_idx]
days = np.array([m.days_in_month for m in months])[month_idx]
day = (rng.random(N) * days).astype(int) + 1
hour = np.clip(rng.normal(15, 5.5, N).round().astype(int) % 24, 0, 23)
dates = pd.to_datetime([f"{p.year}-{p.month:02d}-{d:02d}" for p, d in zip(period, day)])

cid = rng.choice(N_CUST, N, p=weights)
s = cust.iloc[cid].reset_index(drop=True)
df = pd.DataFrame({
    "session_id": [f"S{i:06d}" for i in range(1, N + 1)],
    "customer_id": s.customer_id,
    "session_date": dates,
    "session_hour": hour,
    "region": s.region, "city_tier": s.city_tier,
    "customer_segment": s.customer_segment, "device": s.device,
})
df["channel"] = rng.choice(["Organic Search", "Paid Ads", "Social Media", "Email", "Direct"], N,
                           p=[.32, .24, .16, .14, .14])
df["product_category"] = rng.choice(["Electronics", "Fashion", "Grocery", "Home & Kitchen", "Beauty"], N,
                                    p=[.22, .28, .20, .17, .13])
mon = dates.month.values
ym = dates.strftime("%Y-%m").values

# ------------------------------------------------- technical performance
rt_med = 900 * np.ones(N)
rt_med *= np.where(df.device == "Mobile", 1.15, np.where(df.device == "Tablet", 1.05, 1.0))
rt_med *= np.where(df.region == "East", 1.25, np.where(df.region == "Central", 1.10, 1.0))
rt_med *= np.where(df.product_category == "Electronics", 1.12, 1.0)
rt_med *= np.where(np.isin(mon, [10, 11]), 1.20, 1.0)          # festive load
rt_med *= np.where(ym == "2026-02", 1.45, 1.0)                  # bad release in Feb 2026
rt = rt_med * rng.lognormal(0, 0.42, N)
df["response_time_ms"] = rt.round(0)
df["api_latency_ms"] = (rt * 0.45 * rng.lognormal(0, .2, N)).round(0)
df["db_query_ms"] = (rt * 0.20 * rng.lognormal(0, .25, N)).round(0)
p_err = np.clip(0.006 + 0.000022 * np.maximum(rt - 1000, 0), 0, .30)
err = rng.random(N) < p_err
df["error_flag"] = err.astype(int)
outage_days = set(rng.choice(np.arange(N), 6, replace=False))
# outage: pick 6 specific calendar days, ~35% of sessions on those days fail
od = pd.to_datetime(["2025-01-14", "2025-06-03", "2025-11-08", "2026-02-11", "2026-02-12", "2026-07-21"])
on_outage_day = df.session_date.isin(od).values
df["outage_flag"] = ((rng.random(N) < 0.35) & on_outage_day).astype(int)

# ------------------------------------------------------------ funnel
z = (rt - 900) / 1000.0                                          # slowness
dev = df.device.values; seg = df.customer_segment.values; ch = df.channel.values
reg = df.region.values; tier = df.city_tier.values
fest = np.isin(mon, [10, 11]) * 0.20 + (mon == 12) * 0.10

p_view = sigmoid(logit(.82) - 0.55 * z + 0.0)
view = (rng.random(N) < p_view) & (df.outage_flag.values == 0)

d_cart = np.select([dev == "Mobile", dev == "Desktop"], [-0.12, 0.22], 0.0)
s_cart = np.select([seg == "New", seg == "Returning", seg == "Loyal"], [-0.25, 0.20, 0.55])
c_cart = np.select([ch == "Email", ch == "Paid Ads", ch == "Social Media", ch == "Organic Search", ch == "Direct"],
                   [0.30, -0.05, -0.20, 0.05, 0.12])
p_cart = sigmoid(logit(.17) + d_cart + s_cart + c_cart + fest - 0.45 * z)
cart = view & (rng.random(N) < p_cart)

d_chk = np.select([dev == "Mobile", dev == "Desktop"], [-0.28, 0.25], 0.0)
p_chk = sigmoid(logit(.62) + d_chk + 0.15 * (seg == "Loyal") - 0.40 * z - 0.10 * (reg == "East"))
chk = cart & (rng.random(N) < p_chk)

p_pay = sigmoid(logit(.74) + np.where(dev == "Mobile", -0.15, 0.10) + np.where(tier == "Tier 3", -0.18, 0.0) - 0.25 * z)
pay = chk & (rng.random(N) < p_pay)

p_order = np.where(err, 0.50, 0.90)
order = pay & (rng.random(N) < p_order)

df["viewed_product"] = view.astype(int)
df["added_to_cart"] = cart.astype(int)
df["started_checkout"] = chk.astype(int)
df["payment_attempted"] = pay.astype(int)
df["order_placed"] = order.astype(int)

pm = rng.choice(["UPI", "Credit/Debit Card", "Net Banking", "Cash on Delivery", "Wallet"], N,
                p=[.45, .25, .10, .12, .08])
df["payment_method"] = np.where(pay, pm, None)

dur = rng.lognormal(np.log(150), .6, N) * np.where(order, 1.8, np.where(cart, 1.3, 1.0)) * np.where(view, 1, .3)
df["session_duration_sec"] = dur.round(0)

# -------------------------------------------------------------- orders
cat = df.product_category.values
med = pd.Series(cat).map({"Electronics": 6500, "Fashion": 1400, "Grocery": 650, "Home & Kitchen": 2200, "Beauty": 900}).values
qty = np.where(cat == "Grocery", rng.integers(1, 6, N), rng.choice([1, 1, 1, 2, 3], N))
unit = med * rng.lognormal(0, .45, N) * np.where(tier == "Tier 3", .85, 1.0) * np.where(seg == "Loyal", 1.10, 1.0)
list_total = unit * qty
base_disc = np.select([ch == "Email", ch == "Paid Ads", ch == "Social Media", ch == "Organic Search", ch == "Direct"],
                      [12, 10, 9, 4, 3])
disc = base_disc + np.where(np.isin(mon, [10, 11]), 6, np.where(mon == 12, 3, 0)) + np.where(seg == "New", 2, 0) \
       + np.where(cat == "Electronics", 2, 0) + rng.normal(0, 2.5, N)
disc = np.clip(disc, 0, 40).round(1)
net = list_total * (1 - disc / 100)
cost_ratio = pd.Series(cat).map({"Electronics": .86, "Fashion": .58, "Grocery": .84, "Home & Kitchen": .68, "Beauty": .55}).values
cost = list_total * cost_ratio * rng.normal(1, .03, N)

df["discount_pct"] = np.where(order, disc, np.nan)
df["order_value"] = np.where(order, net.round(0), np.nan)
df["order_cost"] = np.where(order, cost.round(0), np.nan)
rated = order & (rng.random(N) < .55)
rating = np.clip(np.round(4.45 - 0.55 * z + 0.15 * (seg == "Loyal") - 0.9 * err + rng.normal(0, .7, N)), 1, 5)
df["rating"] = np.where(rated, rating, np.nan)

clean_truth = df.copy()

# =========================================================== INJECT ERRORS
raw = df.copy()
raw["session_date"] = raw["session_date"].dt.strftime("%Y-%m-%d")
idx = np.arange(N)

def pick(frac, pool=None):
    pool = idx if pool is None else pool
    return rng.choice(pool, int(len(pool) * frac) if frac < 1 else int(frac), replace=False)

# 1. messy labels
i = pick(.030, idx[raw.device.values == "Mobile"]); raw.loc[i, "device"] = rng.choice(["mobile", "MOBILE", "Mob"], len(i))
i = pick(.012, idx[raw.device.values == "Desktop"]); raw.loc[i, "device"] = "Desktop "
i = pick(.020); raw.loc[i, "region"] = raw.loc[i, "region"].str.upper()
i = pick(.010); raw.loc[i, "region"] = raw.loc[i, "region"].str.lower() + " "
i = pick(.015, idx[raw.channel.values == "Paid Ads"]); raw.loc[i, "channel"] = rng.choice(["paid ads", "Paid-Ads"], len(i))
# 2. missing values
raw.loc[pick(.010), "region"] = np.nan
raw.loc[pick(.007), "device"] = np.nan
raw.loc[pick(.005), "channel"] = np.nan
ordr = idx[raw.order_placed.values == 1]
raw.loc[pick(.006, ordr), "order_value"] = np.nan
# 3. invalid values
i = pick(.003); raw.loc[i, "response_time_ms"] = rng.choice([0, -1, -250], len(i))
i = pick(.006); raw.loc[i, "response_time_ms"] = (raw.loc[i, "response_time_ms"] / 1000).round(2)   # seconds, not ms
i = pick(25); raw.loc[i, "session_date"] = rng.choice(["2027-01-15", "2027-03-02", "2026-12-25"], len(i))
i = pick(12, ordr); raw.loc[i, "discount_pct"] = rng.choice([-5, 105, 150], len(i))
i = pick(10, ordr); raw.loc[i, "rating"] = rng.choice([0, 6, 9], len(i))
# 4. outliers: 6 data-entry errors (x100), 5 genuine bulk orders (x6)
i = pick(6, ordr); raw.loc[i, "order_value"] = raw.loc[i, "order_value"] * 100
j = pick(5, np.setdiff1d(ordr, i)); raw.loc[j, "order_value"] = raw.loc[j, "order_value"] * 6
# 5. duplicate rows
dup = raw.sample(int(N * .012), random_state=1)
raw = pd.concat([raw, dup]).sample(frac=1, random_state=3).reset_index(drop=True)

raw.to_csv("./insightmart_raw.csv", index=False)
clean_truth.to_csv("./_truth.csv", index=False)
print("raw rows:", len(raw), " true rows:", N, " customers:", N_CUST)
print("orders:", int(clean_truth.order_placed.sum()), " conv:", round(clean_truth.order_placed.mean() * 100, 2), "%")
print("revenue (truth):", round(np.nansum(clean_truth.order_value)))
