import pandas as pd
import numpy as np
import warnings
import os
import matplotlib.pyplot as plt
from openpyxl import Workbook
warnings.filterwarnings('ignore')

# ===================== 全局实盘参数(可直接修改) =====================
WINDOW_BETA = 20                  # Beta滚动窗口
R2_THRESHOLD = 0.6                # R²判定阈值
CONSEC_RISK_DAYS = 3              # 连续3天R²过低触发风控
CONSEC_RECOVER_DAYS = 2           # 连续2天达标解除风控
CLOSE_EXPIRE_DAYS = 5             # 到期前5天平仓滚仓
RISK_BETA_SCALE = 0.5             # 风控时Beta减半
stock_initial_value = 1000000     # 个股初始本金100万元
option_multiplier = 10000         # 期权合约乘数
initial_margin_rate = 0.12        # 空头看涨保证金比例
ATM_CALL_DELTA = 0.5
ATM_PUT_DELTA = -0.5
fee_rate = 0.00003                # 双边手续费 万0.3
slippage_rate = 0.0005            # 单边滑点 千0.5
# ======================================================================

# 工具函数：最大回撤
def calc_max_drawdown(net_series):
    """计算最大回撤，自动处理空值"""
    net_series = net_series.dropna()
    if len(net_series) == 0:
        return 0.0, pd.Series()
    cum_max = net_series.cummax()
    drawdown = (net_series / cum_max) - 1
    max_dd = drawdown.min()
    return round(max_dd, 4), drawdown

# 工具函数：下跌行情对冲胜率
def calc_hedge_win_rate(stock_ret, port_ret):
    """计算下跌行情中的对冲胜率"""
    df_temp = pd.DataFrame({'stock': stock_ret, 'port': port_ret}).dropna()
    down_df = df_temp[df_temp['stock'] < 0]
    total_down = len(down_df)
    if total_down == 0:
        return 0.0, 0, 0
    win_cnt = len(down_df[down_df['port'] >= down_df['stock']])
    win_rate = win_cnt / total_down
    return round(win_rate, 4), total_down, win_cnt

# 工具函数：获取次月当日平值ATM期权（含异常处理）
def get_next_atm_option(df_opt, curr_date, underlying_price):
    """
    获取次月当日平值ATM期权代码
    返回: (call_code, put_code) 或 (None, None) 如果无匹配
    """
    try:
        curr_dt = pd.to_datetime(curr_date)
        curr_ym = pd.Period(curr_dt, freq='M')
        next_ym = curr_ym + 1
        
        df_target = df_opt[
            (df_opt['expire_ym'] == next_ym) & 
            (df_opt['trade_date'] == curr_dt)
        ].copy()
        
        if len(df_target) == 0:
            print(f"警告: {curr_dt.date()} 无次月期权数据")
            return None, None
        
        df_target['price_diff'] = abs(df_target['exercise_price'] - underlying_price)
        
        # 获取看涨期权
        call_df = df_target[df_target['call_put'].str.upper() == 'C']
        if len(call_df) == 0:
            print(f"警告: {curr_dt.date()} 无看涨期权数据")
            return None, None
        call_row = call_df.loc[call_df['price_diff'].idxmin()]
        
        # 获取看跌期权
        put_df = df_target[df_target['call_put'].str.upper() == 'P']
        if len(put_df) == 0:
            print(f"警告: {curr_dt.date()} 无看跌期权数据")
            return None, None
        put_row = put_df.loc[put_df['price_diff'].idxmin()]
        
        return call_row['ts_code'], put_row['ts_code']
    except Exception as e:
        print(f"错误: 获取次月期权失败 {curr_dt.date()}: {str(e)}")
        return None, None

# ===================== 数据加载（请替换为实际路径） =====================
# 提示：请将下方路径替换为你本地的真实数据文件路径
# df20需包含列: trade_date, beta, R2, stock_return, close_etf
# df80需包含列: trade_date, expire_date, settle, exercise_price, ts_code, call_put

df20_path = "你的df20数据源文件路径.csv"  # 请替换为实际路径
df80_path = "你的df80数据源文件路径.csv"  # 请替换为实际路径

# 数据加载前校验
if not os.path.exists(df20_path):
    raise FileNotFoundError(f"df20数据文件不存在: {df20_path}\n请修改代码中的df20_path为实际文件路径")
if not os.path.exists(df80_path):
    raise FileNotFoundError(f"df80数据文件不存在: {df80_path}\n请修改代码中的df80_path为实际文件路径")

df20 = pd.read_csv(df20_path, encoding='utf-8-sig')
df80 = pd.read_csv(df80_path, encoding='utf-8-sig')

# 数据完整性校验
required_cols_df20 = ['trade_date', 'beta', 'R2', 'stock_return', 'close_etf']
required_cols_df80 = ['trade_date', 'expire_date', 'settle', 'exercise_price', 'ts_code', 'call_put']

missing_df20 = [col for col in required_cols_df20 if col not in df20.columns]
missing_df80 = [col for col in required_cols_df80 if col not in df80.columns]

if missing_df20:
    raise ValueError(f"df20缺少必要列: {missing_df20}")
if missing_df80:
    raise ValueError(f"df80缺少必要列: {missing_df80}")

print(f"数据加载成功: df20({len(df20)}行), df80({len(df80)}行)")
# ======================================================================

# 数据预处理
df20['trade_date'] = pd.to_datetime(df20['trade_date'])
df20['below_r2'] = df20['R2'] < R2_THRESHOLD
df20['above_r2'] = df20['R2'] >= R2_THRESHOLD

# 【修复】正确判断连续N天满足条件
# 风控信号：连续CONSEC_RISK_DAYS天R²低于阈值
df20['risk_signal'] = (
    df20['below_r2']
    .rolling(CONSEC_RISK_DAYS)
    .apply(lambda x: x.all() if len(x) == CONSEC_RISK_DAYS else False, raw=True)
    .fillna(False)
    .astype(bool)
)

# 恢复信号：连续CONSEC_RECOVER_DAYS天R²达标
df20['recover_signal'] = (
    df20['above_r2']
    .rolling(CONSEC_RECOVER_DAYS)
    .apply(lambda x: x.all() if len(x) == CONSEC_RECOVER_DAYS else False, raw=True)
    .fillna(False)
    .astype(bool)
)

df80['trade_date'] = pd.to_datetime(df80['trade_date'])
df80['expire_date'] = pd.to_datetime(df80['expire_date'])
df80['days_to_expire'] = (df80['expire_date'] - df80['trade_date']).dt.days
df80['expire_ym'] = df80['expire_date'].dt.to_period('M')

# 初始化
backtest_log = []
current_call_code = None
current_put_code = None
stock_value = stock_initial_value
option_mv = 0.0
margin_occupy = 0.0
current_lots = 0
pure_stock_net = stock_initial_value
pure_stock_net_list = []

# 风控状态机
in_risk_mode = False

print("开始回测...")

# 全历史逐日循环回测
for idx, row in df20.iterrows():
    trade_dt = row['trade_date']
    raw_beta = row['beta']
    r2_val = row['R2']
    risk_signal_today = row['risk_signal']
    recover_signal_today = row['recover_signal']
    etf_price = row['close_etf']
    stock_ret_today = row['stock_return']
    
    # 跳过空值行
    if pd.isna(raw_beta) or pd.isna(r2_val) or pd.isna(etf_price) or pd.isna(stock_ret_today):
        continue
    
    # 【新增】风控状态切换逻辑
    if risk_signal_today and not in_risk_mode:
        in_risk_mode = True
        print(f"[风控触发] {trade_dt.date()} R²连续{CONSEC_RISK_DAYS}日低于{R2_THRESHOLD}")
    elif recover_signal_today and in_risk_mode:
        in_risk_mode = False
        print(f"[风控解除] {trade_dt.date()} R²连续{CONSEC_RECOVER_DAYS}日恢复")
    
    # 风控Beta判定
    hedge_beta = raw_beta * RISK_BETA_SCALE if in_risk_mode else raw_beta
    total_hedge_notional = stock_value * hedge_beta
    
    # Delta中性手数二次修正
    combo_unit_delta = (-1) * ATM_CALL_DELTA + ATM_PUT_DELTA
    target_total_delta = -hedge_beta
    target_lots = target_total_delta / combo_unit_delta
    
    # 获取当日期权数据
    opt_today = df80[df80['trade_date'] == trade_dt]
    
    # 【新增】初始化期权代码（首日或无持仓时）
    if current_call_code is None or current_put_code is None:
        current_call_code, current_put_code = get_next_atm_option(df80, trade_dt, etf_price)
        if current_call_code is None or current_put_code is None:
            print(f"警告: {trade_dt.date()} 无法获取初始期权，跳过该日")
            continue
    
    call_data = opt_today[opt_today['ts_code'] == current_call_code]
    put_data = opt_today[opt_today['ts_code'] == current_put_code]
    
    # 【新增】检查期权数据是否完整
    if len(call_data) == 0 or len(put_data) == 0:
        print(f"警告: {trade_dt.date()} 期权数据缺失，尝试切换次月合约")
        current_call_code, current_put_code = get_next_atm_option(df80, trade_dt, etf_price)
        if current_call_code is None or current_put_code is None:
            print(f"错误: {trade_dt.date()} 无法获取期权，跳过该日")
            continue
        call_data = opt_today[opt_today['ts_code'] == current_call_code]
        put_data = opt_today[opt_today['ts_code'] == current_put_code]
        if len(call_data) == 0 or len(put_data) == 0:
            continue
    
    need_roll = False
    roll_cost = 0
    roll_pnl = 0
    days_exp = call_data['days_to_expire'].iloc[0]
    
    if days_exp <= CLOSE_EXPIRE_DAYS:
        need_roll = True
    
    # 旧合约平仓，计入滑点手续费
    if need_roll and current_lots != 0:
        c_price = call_data['settle'].iloc[0]
        p_price = put_data['settle'].iloc[0]
        close_call = current_lots * c_price * (1 + slippage_rate) * option_multiplier
        close_put = current_lots * p_price * (1 - slippage_rate) * option_multiplier
        roll_pnl = close_call - close_put
        fee = abs(current_lots) * (c_price + p_price) * option_multiplier * fee_rate
        roll_cost = fee
        
        # 切换次月合约
        next_call, next_put = get_next_atm_option(df80, trade_dt, etf_price)
        if next_call is not None and next_put is not None:
            current_call_code, current_put_code = next_call, next_put
            # 重新获取新合约数据
            call_data = opt_today[opt_today['ts_code'] == current_call_code]
            put_data = opt_today[opt_today['ts_code'] == current_put_code]
            if len(call_data) == 0 or len(put_data) == 0:
                print(f"警告: {trade_dt.date()} 滚仓后新合约数据缺失")
                continue
    
    # 调仓交易成本
    delta_lots = target_lots - current_lots
    trade_cost = 0
    if delta_lots != 0:
        new_call_p = call_data['settle'].iloc[0]
        new_put_p = put_data['settle'].iloc[0]
        trade_amt = abs(delta_lots) * (new_call_p + new_put_p) * option_multiplier
        trade_cost = trade_amt * (fee_rate + slippage_rate)
    current_lots = target_lots
    
    # 期权市值与保证金
    call_p = call_data['settle'].iloc[0]
    put_p = put_data['settle'].iloc[0]
    call_mv = -current_lots * call_p * option_multiplier
    put_mv = current_lots * put_p * option_multiplier
    option_mv = call_mv + put_mv
    margin_occupy = abs(current_lots) * call_p * option_multiplier * initial_margin_rate
    
    # 当日资产结算
    stock_value = stock_value * (1 + stock_ret_today)
    pure_stock_net = pure_stock_net * (1 + stock_ret_today)
    
    total_net = stock_value + option_mv + roll_pnl - roll_cost - trade_cost
    
    log_row = {
        'trade_date': trade_dt,
        'raw_beta': round(raw_beta, 4),
        'use_beta': round(hedge_beta, 4),
        'R2': round(r2_val, 4),
        'risk_mode': in_risk_mode,
        'days_to_expire': days_exp,
        'call_code': current_call_code,
        'put_code': current_put_code,
        'contract_lots': round(current_lots, 2),
        'stock_value': round(stock_value, 2),
        'option_mv': round(option_mv, 2),
        'margin': round(margin_occupy, 2),
        'trade_cost': round(trade_cost + roll_cost, 2),
        'total_net': round(total_net, 2),
        'pure_stock_net': round(pure_stock_net, 2)
    }
    backtest_log.append(log_row)

print(f"回测完成，共{len(backtest_log)}个交易日")

# 绩效计算与文件导出
log_df = pd.DataFrame(backtest_log)
log_df['net_return'] = log_df['total_net'].pct_change()
log_df['pure_stock_return'] = log_df['pure_stock_net'].pct_change()

net_series = log_df['total_net']
stock_net_series = log_df['pure_stock_net']

# 两组最大回撤
max_dd_port, dd_series_port = calc_max_drawdown(net_series)
max_dd_stock, dd_series_stock = calc_max_drawdown(stock_net_series)
win_rate, down_days, win_days = calc_hedge_win_rate(
    log_df['pure_stock_return'].dropna(), 
    log_df['net_return'].dropna()
)

total_days = len(log_df)
# 年化收益
annual_return_port = (net_series.iloc[-1] / net_series.iloc[0]) ** (252 / total_days) - 1
annual_return_stock = (stock_net_series.iloc[-1] / stock_initial_value) ** (252 / total_days) - 1
total_return_port = net_series.iloc[-1] / stock_initial_value - 1
total_return_stock = stock_net_series.iloc[-1] / stock_initial_value - 1

# 导出CSV明细
csv_path = "BetaDelta对冲回测明细_含个股净值.csv"
log_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"CSV明细已导出: {csv_path}")

# 导出Excel绩效报告
excel_path = "BetaDelta对冲回测绩效报告_含个股对比.xlsx"
wb = Workbook()
ws1 = wb.active
ws1.title = "逐日明细"
ws1.append(list(log_df.columns))
for row in log_df.values.tolist():
    ws1.append(row)
ws2 = wb.create_sheet(title="绩效汇总")
perf_data = [
    ['回测起始日期', str(log_df['trade_date'].min().date())],
    ['回测结束日期', str(log_df['trade_date'].max().date())],
    ['总交易日', total_days],
    ['初始本金', stock_initial_value],
    ['===== 【纯个股裸多头】 =====', ''],
    ['期末个股总资产', round(stock_net_series.iloc[-1], 2)],
    ['个股累计总收益', f"{total_return_stock*100:.2f}%"],
    ['个股年化收益率', f"{annual_return_stock*100:.2f}%"],
    ['个股最大回撤', f"{max_dd_stock*100:.2f}%"],
    ['===== 【Beta+Delta对冲组合】 =====', ''],
    ['组合期末总资产', round(net_series.iloc[-1], 2)],
    ['组合累计总收益', f"{total_return_port*100:.2f}%"],
    ['组合年化收益率', f"{annual_return_port*100:.2f}%"],
    ['组合全局最大回撤', f"{max_dd_port*100:.2f}%"],
    ['下跌总天数', down_days],
    ['对冲有效天数', win_days],
    ['下跌行情对冲胜率', f"{win_rate*100:.2f}%"]
]
for line in perf_data:
    ws2.append(line)
wb.save(excel_path)
print(f"Excel绩效报告已导出: {excel_path}")

# 打印绩效报告
print("="*95)
print("        Beta+Delta双极致中性领口期权对冲 VS 纯个股裸多头 完整绩效对比报告")
print("="*95)
for item in perf_data:
    print(f"{item[0]:<30} : {item[1]}")
print("="*95)
print(f"风控规则：R²连续{CONSEC_RISK_DAYS}日低于{R2_THRESHOLD}，对冲Beta缩放至{int(RISK_BETA_SCALE*100)}%")
print(f"滚仓规则：合约到期前{CLOSE_EXPIRE_DAYS}日自动平仓，切换次月当日ATM平值期权")
print(f"交易成本：手续费万{fee_rate*10000:.1f}，单边滑点千{slippage_rate*1000:.1f}")
print(f"输出文件：逐日明细CSV、对比版绩效Excel报告")
print("="*95)

# ===================== 绘图：双曲线对比【纯个股 + 对冲组合】 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.figure(figsize=(16, 7))
# 对冲组合曲线
plt.plot(log_df['trade_date'], log_df['total_net'], color='#2864c8', linewidth=2.3, label='Beta+Delta对冲组合净值', zorder=3)
# 纯个股曲线
plt.plot(log_df['trade_date'], log_df['pure_stock_net'], color='#e63946', linewidth=2.3, linestyle='--', label='纯个股裸多头净值', zorder=2)
# 风控标记红点
risk_df = log_df[log_df['risk_mode']==True]
if len(risk_df) > 0:
    plt.scatter(risk_df['trade_date'], risk_df['total_net'], color='darkred', s=18, zorder=4, label='风控触发交易日')

plt.title('对冲组合 VS 纯个股 净值走势对比', fontsize=15, pad=12)
plt.xlabel('交易日', fontsize=12)
plt.ylabel('账户净资产（元）', fontsize=12)
plt.grid(alpha=0.3)
plt.legend(loc='best', fontsize=11)
plt.tight_layout()
plt.savefig('净值对比图.png', dpi=150, bbox_inches='tight')
print("净值对比图已保存: 净值对比图.png")
plt.show()