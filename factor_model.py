import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize

# 忽略不必要的警告
warnings.filterwarnings("ignore")

# ==========================================
# 0. 配置路径
# ==========================================
DATA_DIR = r"D:\ditality\光亿旺达-投资研究实习生（指增）\data"

FILES = {
    "open": "OPEN.pkl",
    "high": "HIGH.pkl",
    "low": "LOW.pkl",
    "close": "CLOSE.pkl",
    "volume": "VOLUME.pkl",
    "turnover": "TURNOVER.pkl",
    "turnover_rate": "DAILY_TURNOVER_RATE.pkl",
    "market_cap": "market_cap.pkl",
    "benchmark": "850814.pkl",
}

# ==========================================
# 1. 数据加载与对齐 (Data Loading)
# ==========================================
print(">>> Step 1: Loading & Aligning Data...")
raw_data = {}

for name, file in FILES.items():
    path = os.path.join(DATA_DIR, file)
    with open(path, "rb") as f:
        raw_data[name] = pickle.load(f)

# --- Benchmark 处理 ---
bench_df = raw_data.pop("benchmark")
if isinstance(bench_df.index, pd.MultiIndex):
    bench_df.reset_index(inplace=True)
bench_df.columns = [str(c).lower() for c in bench_df.columns]
if "date" in bench_df.columns:
    bench_df.set_index("date", inplace=True)
bench_df.index = pd.to_datetime(bench_df.index)
bench_ret = bench_df["close"].pct_change(fill_method=None).sort_index()

# --- 个股处理 ---
stock_dfs = raw_data
for k, df in stock_dfs.items():
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        stock_dfs[k].index = pd.to_datetime(df.index)

# --- 对齐 ---
common_index = None
common_columns = None

for df in stock_dfs.values():
    if common_index is None:
        common_index, common_columns = df.index, df.columns
    else:
        common_index = common_index.intersection(df.index)
        common_columns = common_columns.intersection(df.columns)

common_index = common_index.intersection(bench_ret.index)

data = {k: df.loc[common_index, common_columns].sort_index() for k, df in stock_dfs.items()}
bench_ret = bench_ret.loc[common_index]

# --- 基础变量 ---
close = data["close"]
high = data["high"]
low = data["low"]
volume = data["volume"]
turnover = data["turnover"]  # 成交额
market_cap = data["market_cap"]

ret = close.pct_change(fill_method=None)
label = ret.shift(-1)

# --- 清洗 Mask ---
is_trading = volume.fillna(0) > 0
valid_mask = is_trading & (~close.isna()) & (~label.isna())

print(f"Data Ready. Dates: {len(common_index)}, Stocks: {len(common_columns)}")

# ==========================================
# 2. 因子构建 (Advanced Factors)
# ==========================================
print("\n>>> Step 2: Calculating Advanced Factors...")
factors = {}

# F1: 传统动量 (Momentum) - 锚点
factors["momentum_60"] = close.pct_change(60, fill_method=None)

# F2: 路径平滑度 (Information Discreteness) - 高质量动量
# 逻辑：区间涨幅 / 每日绝对涨幅之和。值越大，走势越稳。
window_id = 20
period_ret = close.pct_change(window_id, fill_method=None)
abs_daily_ret_sum = ret.abs().rolling(window_id).sum()
factors["info_discreteness"] = period_ret / (abs_daily_ret_sum + 1e-9)

# F3: 阿米胡德非流动性 (Amihud Illiquidity) - 交易拥挤度
# 逻辑：|收益| / 成交额。值越大，流动性越差（对成交量越敏感）。
# 通常取对数并取负（偏好高流动性或作为反转因子）
daily_illide = ret.abs() / (turnover + 1e-9)
amihud = daily_illide.rolling(20).mean()
factors["amihud_liquidity"] = -1 * np.log(amihud + 1e-9)

# F4: 量价相关性 (Volume-Price Correlation) - 情绪因子
# 逻辑：量价齐升(Corr>0)看多，量价背离看空
factors["vp_corr"] = close.rolling(20).corr(volume)

# F5: 波动率均值回归 (Vol Deviation) - 风险因子
# 逻辑：当前波动 / 长期波动。如果 > 1 说明近期风险激增，需规避（取负）
curr_vol = ret.rolling(20).std()
long_vol = ret.rolling(60).std()
factors["vol_deviation"] = -1 * (curr_vol / (long_vol + 1e-9))

# ==========================================
# 3. 因子预处理 (Winsorize & Standardize)
# ==========================================
print("\n>>> Step 3: Standardizing Factors...")

def winsorize_and_standardize(factor_df, mask):
    clean_factor = factor_df.where(mask)

    def process_row(row):
        if row.isna().all():
            return row
        m, s = row.mean(), row.std()
        if s == 0:
            return row - m
        # 3倍标准差去极值
        row_win = row.clip(lower=m - 3 * s, upper=m + 3 * s)
        # Z-Score
        return (row_win - row_win.mean()) / (row_win.std() + 1e-9)

    return clean_factor.apply(process_row, axis=1)

processed_factors = {}
for name, df in factors.items():
    processed_factors[name] = winsorize_and_standardize(df, valid_mask)

# ==========================================
# 3.5 市值中性化 (Orthogonalization)
# ==========================================
print("\n>>> Step 3.5: Neutralizing Factors against Market Cap...")

def neutralize_series(target, risk, mask):
    resid_data = target.copy()
    for date in target.index:
        curr_mask = mask.loc[date] & (~target.loc[date].isna()) & (~risk.loc[date].isna())
        if curr_mask.sum() < 10:
            continue
        y = target.loc[date, curr_mask].values.reshape(-1, 1)
        x = risk.loc[date, curr_mask].values.reshape(-1, 1)
        model = LinearRegression().fit(x, y)
        resid_data.loc[date, curr_mask] = (y - model.predict(x)).flatten()
    return resid_data

# 风险因子：Log Market Cap
risk_factor = np.log(market_cap.fillna(0) + 1.0)

for name in processed_factors:
    processed_factors[name] = neutralize_series(processed_factors[name], risk_factor, valid_mask)
    processed_factors[name] = winsorize_and_standardize(processed_factors[name], valid_mask)

print("中性化处理完成！")

# ==========================================
# 4. ICIR 动态加权
# ==========================================
print("\n>>> Step 4: Calculating ICIR Weights...")

# 1. 计算 Rank IC
ic_data = {}
for name, factor in processed_factors.items():
    daily_ic = factor.corrwith(label, axis=1, method="spearman")
    valid_count = factor.count(axis=1)
    daily_ic[valid_count < 30] = np.nan
    ic_data[name] = daily_ic

ic_df = pd.DataFrame(ic_data)

# 2. 自动方向修正 (Smart Flip)
# 如果某因子长期平均 IC < 0，说明我们定义的方向反了，自动翻转
ic_long_term_mean = ic_df.mean()
print("\n[Factor Direction Check]")
for name, mean_ic in ic_long_term_mean.items():
    if mean_ic < 0:
        print(f" -> Flipping {name} (Mean IC: {mean_ic:.4f})")
        processed_factors[name] = -1 * processed_factors[name]
        ic_df[name] = -1 * ic_df[name]  # IC 也要翻转
    else:
        print(f" -> Keeping {name} (Mean IC: {mean_ic:.4f})")

# 3. 计算 ICIR 权重 (Rolling)
W, half_life = 252, 20
ic_shifted = ic_df.shift(1)  # 防未来函数
rolling_mean = ic_shifted.rolling(window=W, min_periods=60).mean()
rolling_std = ic_shifted.rolling(window=W, min_periods=60).std()
raw_icir = rolling_mean / (rolling_std + 1e-9)

clamped_icir = raw_icir.clip(-3, 3)
non_negative_weights = clamped_icir.clip(lower=0)  # 只做正向贡献
smoothed_weights = non_negative_weights.ewm(halflife=half_life).mean()

# 归一化
row_sums = smoothed_weights.sum(axis=1)
final_weights = smoothed_weights.div(row_sums, axis=0).fillna(1.0 / len(processed_factors))

print("\nFinal Weights Sample (Last 5 days):")
print(final_weights.tail())

# ==========================================
# 5. 合成 Composite Score
# ==========================================
print("\n>>> Step 5: Synthesizing Composite Score...")
composite_score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
for name in processed_factors:
    weighted_fac = processed_factors[name].mul(final_weights[name], axis=0).fillna(0)
    composite_score = composite_score.add(weighted_fac, fill_value=0)

# ==========================================
# 6. 回测 (组合优化 MVO)
# ==========================================
print("\n>>> Step 6: Backtesting with MVO Optimization...")

# --- 优化求解器 ---
def optimize_portfolio(expected_scores, cov_matrix, risk_aversion=1.0):
    n = len(expected_scores)

    # 目标: Max (w * mu) - lambda * (w.T * Sigma * w)
    def objective(w):
        # 这里的 mu 和 cov 量级差异很大，需要 risk_aversion 调节
        # 或者对 mu 进行缩放
        util = np.dot(w, expected_scores) - risk_aversion * np.dot(w.T, np.dot(cov_matrix, w))
        return -util  # minimize negative utility

    w0 = np.ones(n) / n
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    # 单票仓位限制 [0, 0.15]
    bounds = tuple((0.0, 0.15) for _ in range(n))

    try:
        res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints, tol=1e-4)
        return res.x if res.success else w0
    except:
        return w0

# --- 回测参数 ---
top_k_pool = 30  # 选前30名进入优化器
rebalance_period = 5  # 周频
risk_lookback = 60  # 协方差回看天数
risk_aversion_param = 0.5  # 风险厌恶系数 (越大越分散)
fee = 0.0015
dates = composite_score.index[:-1]

nav = 1.0
nav_list = [nav]
prev_weights = pd.Series(dtype=float)

for i, date in enumerate(dates):
    is_rebalance_day = i % rebalance_period == 0

    if is_rebalance_day:
        # 1. 筛选候选池
        daily_scores = composite_score.loc[date]
        today_valid = daily_scores[valid_mask.loc[date]].dropna()

        if len(today_valid) == 0:
            current_weights = pd.Series(dtype=float)
        else:
            k_adj = min(top_k_pool, len(today_valid))
            candidates = today_valid.nlargest(k_adj).index

            # 2. 准备参数
            mu = daily_scores.loc[candidates].values
            # Z-Score标准化mu，使其与协方差矩阵量级匹配
            if mu.std() > 0:
                mu = (mu - mu.mean()) / mu.std()

            # 协方差矩阵
            past_ret = ret.loc[:date].iloc[-risk_lookback:][candidates].fillna(0)
            if len(past_ret) < 30:
                current_weights = pd.Series(1.0 / len(candidates), index=candidates)
            else:
                cov_mat = past_ret.cov().values

                # 3. 优化
                w_opt = optimize_portfolio(mu, cov_mat, risk_aversion=risk_aversion_param)

                # 清洗极小权重
                current_weights = pd.Series(w_opt, index=candidates)
                current_weights = current_weights[current_weights > 0.001]
                if current_weights.sum() > 0:
                    current_weights = current_weights / current_weights.sum()
                else:
                    current_weights = pd.Series(dtype=float)
    else:
        # 非调仓日，权重漂移 (这里简化为不变)
        current_weights = prev_weights

    # 计算收益
    if current_weights.empty:
        nav_list.append(nav_list[-1])
        prev_weights = pd.Series(dtype=float)
        continue

    selected_stocks = current_weights.index
    next_day_ret = label.loc[date, selected_stocks].fillna(0)
    portfolio_ret = (next_day_ret * current_weights).sum()

    # 成本计算 (增量换手)
    cost = 0.0
    if is_rebalance_day:
        weight_diff = current_weights.sub(prev_weights, fill_value=0).abs().sum()
        cost = fee * (weight_diff / 2.0)

    daily_ret = portfolio_ret - cost
    nav = nav * (1 + daily_ret)
    nav_list.append(nav)
    prev_weights = current_weights

# ==========================================
# 7. 结果展示
# ==========================================
dates_plot = dates[: len(nav_list) - 1]
perf_df = pd.DataFrame(index=dates_plot)
perf_df["Strategy"] = nav_list[:-1]

bench_curve = (1 + bench_ret.loc[perf_df.index].fillna(0)).cumprod()
bench_curve = bench_curve / bench_curve.iloc[0]
perf_df["Benchmark"] = bench_curve
perf_df["Excess"] = perf_df["Strategy"] - perf_df["Benchmark"]

# 指标
total_ret = perf_df["Strategy"].iloc[-1] - 1
annual_ret = (1 + total_ret) ** (252 / len(perf_df)) - 1
sharpe = (perf_df["Strategy"].pct_change().mean() / perf_df["Strategy"].pct_change().std()) * np.sqrt(252)
max_dd = (perf_df["Strategy"] / perf_df["Strategy"].cummax() - 1).min()
excess_ret = perf_df["Excess"].iloc[-1]

print("\n" + "=" * 40)
print("【FINAL RESULT: Pro Factors + MVO】")
print("=" * 40)
print(f"年化收益 (Ann Ret): {annual_ret:.2%}")
print(f"夏普比率 (Sharpe) : {sharpe:.2f}")
print(f"最大回撤 (Max DD) : {max_dd:.2%}")
print(f"超额收益 (Alpha) : {excess_ret:.2%}")

plt.figure(figsize=(15, 6))
plt.plot(perf_df["Strategy"], label="MVO Strategy", linewidth=2)
plt.plot(perf_df["Benchmark"], label="Benchmark", color="gray", alpha=0.6)
plt.plot(perf_df["Excess"], label="Excess Return", color="red", alpha=0.5)
plt.title(f"Backtest: Pro Factors + MVO (Sharpe={sharpe:.2f})")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
