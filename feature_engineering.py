import numpy as np
import pandas as pd

def feature_engineering(df):
    # Create interaction features
    df['bid_ask_interaction'] = df['bid_qty'] * df['ask_qty']
    df['bid_buy_interaction'] = df['bid_qty'] * df['buy_qty']
    df['bid_sell_interaction'] = df['bid_qty'] * df['sell_qty']
    df['ask_buy_interaction'] = df['ask_qty'] * df['buy_qty']
    df['ask_sell_interaction'] = df['ask_qty'] * df['sell_qty']
    df['buy_sell_interaction'] = df['buy_qty'] * df['sell_qty']

    # Spread indicators
    df['spread_indicator'] = (df['ask_qty'] - df['bid_qty']) / (df['ask_qty'] + df['bid_qty'] + 1e-8)

    # Volume-weighted features
    df['volume_weighted_buy'] = df['buy_qty'] * df['volume']
    df['volume_weighted_sell'] = df['sell_qty'] * df['volume']
    df['volume_weighted_bid'] = df['bid_qty'] * df['volume']
    df['volume_weighted_ask'] = df['ask_qty'] * df['volume']

    # Ratio features
    df['buy_sell_ratio'] = df['buy_qty'] / (df['sell_qty'] + 1e-8)
    df['bid_ask_ratio'] = df['bid_qty'] / (df['ask_qty'] + 1e-8)

    # Order flow imbalance
    df['order_flow_imbalance'] = (df['buy_qty'] - df['sell_qty']) / (df['volume'] + 1e-8)

    # Market pressure indicators
    df['buying_pressure'] = df['buy_qty'] / (df['volume'] + 1e-8)
    df['selling_pressure'] = df['sell_qty'] / (df['volume'] + 1e-8)

    # Liquidity measures
    df['total_liquidity'] = df['bid_qty'] + df['ask_qty']
    df['liquidity_imbalance'] = (df['bid_qty'] - df['ask_qty']) / (df['total_liquidity'] + 1e-8)
    df['relative_spread'] = (df['ask_qty'] - df['bid_qty']) / (df['volume'] + 1e-8)

    # Trade intensity
    df['trade_intensity'] = (df['buy_qty'] + df['sell_qty']) / (df['volume'] + 1e-8)
    df['avg_trade_size'] = df['volume'] / (df['buy_qty'] + df['sell_qty'] + 1e-8)
    df['net_trade_flow'] = (df['buy_qty'] - df['sell_qty']) / (df['buy_qty'] + df['sell_qty'] + 1e-8)

    # Market depth and activity
    df['depth_ratio'] = df['total_liquidity'] / (df['volume'] + 1e-8)
    df['volume_participation'] = (df['buy_qty'] + df['sell_qty']) / (df['total_liquidity'] + 1e-8)
    df['market_activity'] = df['volume'] * df['total_liquidity']

    # Execution quality indicators
    df['effective_spread_proxy'] = np.abs(df['buy_qty'] - df['sell_qty']) / (df['volume'] + 1e-8)
    df['realized_volatility_proxy'] = np.abs(df['order_flow_imbalance']) * df['volume']

    # Normalized volumes
    df['normalized_buy_volume'] = df['buy_qty'] / (df['bid_qty'] + 1e-8)
    df['normalized_sell_volume'] = df['sell_qty'] / (df['ask_qty'] + 1e-8)

    # Complex interactions
    df['liquidity_adjusted_imbalance'] = df['order_flow_imbalance'] * df['depth_ratio']
    df['pressure_spread_interaction'] = df['buying_pressure'] * df['spread_indicator']
    df['pressure_imbalance'] = df['buying_pressure'] - df['selling_pressure']
    df['flow_vs_liquidity'] = df['order_flow_imbalance'] / (df['liquidity_imbalance'] + 1e-8)
    df['normalized_depth_imbalance'] = df['liquidity_imbalance'] / (df['depth_ratio'] + 1e-8)
    df['activity_vs_pressure'] = df['market_activity'] / (df['pressure_spread_interaction'] + 1e-8)
    df['buy_dominance'] = df['buy_qty'] / (df['buy_qty'] + df['sell_qty'] + 1e-8)
    df['bid_dominance'] = df['bid_qty'] / (df['bid_qty'] + df['ask_qty'] + 1e-8)

    # Binary Features
    df['is_buy_more_than_sell'] = (df['buy_qty'] > df['sell_qty']).astype(int)
    df['is_bid_more_than_ask'] = (df['bid_qty'] > df['ask_qty']).astype(int)
    df['is_liquidity_bid_dominant'] = (df['bid_qty'] > df['total_liquidity'] * 0.6).astype(int)
    df['is_buying_pressure_high'] = (df['buying_pressure'] > 0.6).astype(int)

    # Transformations
    df['buy_log'] = np.log1p(df['buy_qty'])
    df['sell_log'] = np.log1p(df['sell_qty'])
    df['bid_log'] = np.log1p(df['bid_qty'])
    df['ask_log'] = np.log1p(df['ask_qty'])
    df['volume_log'] = np.log1p(df['volume'])

    df['buy_squared'] = df['buy_qty'] ** 2
    df['sell_squared'] = df['sell_qty'] ** 2
    df['bid_squared'] = df['bid_qty'] ** 2
    df['ask_squared'] = df['ask_qty'] ** 2
    df['volume_squared'] = df['volume'] ** 2

    df['bid_cuberoot'] = np.cbrt(df['bid_qty'])
    df['ask_cuberoot'] = np.cbrt(df['ask_qty'])
    df['buy_cuberoot'] = np.cbrt(df['buy_qty'])
    df['sell_cuberoot'] = np.cbrt(df['sell_qty'])
    df['volume_cuberoot'] = np.cbrt(df['volume'])

    # Entropy Features
    df['order_flow_entropy'] = -(
        (df['buy_qty'] / (df['buy_qty'] + df['sell_qty'] + 1e-8)) * np.log(df['buy_qty'] / (df['buy_qty'] + df['sell_qty'] + 1e-8) + 1e-8) +
        (df['sell_qty'] / (df['buy_qty'] + df['sell_qty'] + 1e-8)) * np.log(df['sell_qty'] / (df['buy_qty'] + df['sell_qty'] + 1e-8) + 1e-8)
    )

    df['liquidity_entropy'] = -(
        (df['bid_qty'] / (df['bid_qty'] + df['ask_qty'] + 1e-8)) * np.log(df['bid_qty'] / (df['bid_qty'] + df['ask_qty'] + 1e-8) + 1e-8) +
        (df['ask_qty'] / (df['bid_qty'] + df['ask_qty'] + 1e-8)) * np.log(df['ask_qty'] / (df['bid_qty'] + df['ask_qty'] + 1e-8) + 1e-8)
    )

    # Additional advanced interactions
    df['liquidity_weighted_imbalance'] = df['order_flow_imbalance'] * (df['total_liquidity'] / (df['volume'] + 1e-8))
    df['aggressiveness_ratio'] = df['order_flow_imbalance'] / (df['liquidity_imbalance'] + 1e-8)
    df['pressure_skew'] = (df['buying_pressure'] - df['selling_pressure']) / (df['buying_pressure'] + df['selling_pressure'] + 1e-8)
    df['relative_trade_size'] = df['avg_trade_size'] / (df['total_liquidity'] + 1e-8)

    # New stacked features
    df['trade_flow_skew'] = (df['buy_qty'] - df['sell_qty']) / (df['buy_qty'] + df['sell_qty'] + 1e-8)
    df['liquidity_skew'] = (df['bid_qty'] - df['ask_qty']) / (df['bid_qty'] + df['ask_qty'] + 1e-8)

    df['buy_volume_ratio'] = df['buy_qty'] / (df['volume'] + 1e-8)
    df['sell_volume_ratio'] = df['sell_qty'] / (df['volume'] + 1e-8)
    df['bid_liquidity_ratio'] = df['bid_qty'] / (df['total_liquidity'] + 1e-8)
    df['ask_liquidity_ratio'] = df['ask_qty'] / (df['total_liquidity'] + 1e-8)

    df['abs_order_flow_imbalance'] = np.abs(df['order_flow_imbalance'])
    df['abs_liquidity_imbalance'] = np.abs(df['liquidity_imbalance'])
    df['normalized_relative_spread'] = df['relative_spread'] / (df['total_liquidity'] + 1e-8)

    df['pressure_liquidity_product'] = df['buying_pressure'] * df['liquidity_imbalance']
    df['flow_pressure_product'] = df['order_flow_imbalance'] * df['pressure_imbalance']
    df['liquidity_entropy_product'] = df['liquidity_entropy'] * df['liquidity_skew']

    df['buy_sqrt'] = np.sqrt(df['buy_qty'] + 1e-8)
    df['sell_sqrt'] = np.sqrt(df['sell_qty'] + 1e-8)
    df['bid_sqrt'] = np.sqrt(df['bid_qty'] + 1e-8)
    df['ask_sqrt'] = np.sqrt(df['ask_qty'] + 1e-8)
    df['volume_sqrt'] = np.sqrt(df['volume'] + 1e-8)

    df['buy_exp_decay'] = np.exp(-1 / (df['buy_qty'] + 1e-8))
    df['sell_exp_decay'] = np.exp(-1 / (df['sell_qty'] + 1e-8))
    df['bid_exp_decay'] = np.exp(-1 / (df['bid_qty'] + 1e-8))
    df['ask_exp_decay'] = np.exp(-1 / (df['ask_qty'] + 1e-8))
    df['volume_exp_decay'] = np.exp(-1 / (df['volume'] + 1e-8))

    df['imbalance_times_pressure'] = df['order_flow_imbalance'] * df['buying_pressure']
    df['imbalance_times_entropy'] = df['order_flow_imbalance'] * df['liquidity_entropy']
    df['imbalance_times_spread'] = df['order_flow_imbalance'] * df['relative_spread']
    df['imbalance_times_volume_ratio'] = df['order_flow_imbalance'] * df['buy_volume_ratio']
    df['pressure_times_entropy'] = df['buying_pressure'] * df['liquidity_entropy']
    df['imbalance_times_pressure_skew'] = df['order_flow_imbalance'] * df['pressure_skew']
    df['exp_buy_sell_pressure_ratio'] = df['buying_pressure'] / (df['selling_pressure'] + 1e-8)
    df['exp_pressure_times_buy_sell_ratio'] = df['imbalance_times_pressure'] * df['buy_sell_ratio']
    df['exp_order_flow_times_depth_ratio'] = df['order_flow_imbalance'] * df['depth_ratio']
    df['exp_order_flow_volume_interaction'] = df['order_flow_imbalance'] * df['volume']
    df['exp_normalized_depth_pressure'] = df['normalized_depth_imbalance'] * df['imbalance_times_pressure']
    df['exp_imbalance_entropy_volume'] = df['imbalance_times_entropy'] * df['volume']
    df['exp_realized_volatility_weighted_buy'] = df['realized_volatility_proxy'] * df['volume_weighted_buy']
    df['exp_realized_volatility_weighted_sell'] = df['realized_volatility_proxy'] * df['volume_weighted_sell']
    df['exp_buy_sell_ratio_times_volume'] = df['buy_sell_ratio'] * df['volume']
    df['exp_market_activity_times_buy_qty'] = df['market_activity'] * df['buy_qty']
    df['exp_market_activity_times_sell_qty'] = df['market_activity'] * df['sell_qty']
    df['exp_depth_ratio_squared'] = df['depth_ratio'] ** 2
    df['exp_buy_sell_ratio_squared'] = df['buy_sell_ratio'] ** 2
    df['exp_order_flow_imbalance_squared'] = df['order_flow_imbalance'] ** 2
    df['exp_normalized_depth_imbalance_squared'] = df['normalized_depth_imbalance'] ** 2


    # Clean NaNs/Infs
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)

    return df




