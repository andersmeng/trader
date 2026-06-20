from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from ..core.bar import Bar
from ..core.portfolio import TradeRecord
from ..core.order import OrderSide


def _draw_candle(ax, x, open_p, high, low, close, width=0.6):
    up = close >= open_p
    color = '#26a69a' if up else '#ef5350'
    ax.plot([x, x], [low, high], color='#555555', linewidth=1)
    body_top = max(open_p, close)
    body_bottom = min(open_p, close)
    rect = plt.Rectangle(
        (x - width / 2, body_bottom), width, body_top - body_bottom,
        facecolor=color, edgecolor=color, linewidth=0.5)
    ax.add_patch(rect)


def _pair_trades(trades):
    buys = [t for t in trades if t.side == OrderSide.BUY]
    sells = [t for t in trades if t.side == OrderSide.SELL]
    return list(zip(buys, sells))


def plot_trades(
    bars: list[Bar],
    trades: list[TradeRecord],
    title: str = "Trade Visualization",
    equity_curve: Optional[list[tuple]] = None,
    max_bars: int = 500,
    save_path: Optional[str] = None,
    figsize: tuple = (16, 10),
):
    if max_bars > 0 and len(bars) > max_bars:
        bars = bars[-max_bars:]

    n = len(bars)
    if n == 0:
        print("No bars to plot")
        return

    dates = [b.timestamp for b in bars]
    opens = np.array([b.open for b in bars])
    highs = np.array([b.high for b in bars])
    lows = np.array([b.low for b in bars])
    closes = np.array([b.close for b in bars])

    start_date = dates[0]
    end_date = dates[-1]
    visible_trades = [t for t in trades if start_date <= t.timestamp <= end_date]

    has_equity = equity_curve is not None
    if has_equity:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize, sharex=True,
            gridspec_kw={'height_ratios': [3, 1]})
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=figsize)

    x = np.arange(n)
    for i in range(n):
        _draw_candle(ax1, i, opens[i], highs[i], lows[i], closes[i])

    legend_handles = []
    entry_handle = ax1.scatter([], [], marker='^', s=120, color='#00c853',
                               zorder=5, edgecolors='black', linewidth=0.5,
                               label='Entry')
    win_handle = ax1.scatter([], [], marker='v', s=120, color='#00c853',
                             zorder=5, edgecolors='black', linewidth=0.5,
                             label='Exit (win)')
    loss_handle = ax1.scatter([], [], marker='v', s=120, color='#ff1744',
                              zorder=5, edgecolors='black', linewidth=0.5,
                              label='Exit (loss)')

    for t in visible_trades:
        if t.side == OrderSide.BUY:
            idx = np.searchsorted(dates, t.timestamp)
            if idx < n:
                ax1.scatter(idx, lows[idx] * 0.99, marker='^', s=120,
                            color='#00c853', zorder=5, edgecolors='black',
                            linewidth=0.5)
                legend_handles.append(entry_handle)

    for t in visible_trades:
        if t.side == OrderSide.SELL:
            idx = np.searchsorted(dates, t.timestamp)
            if idx < n:
                win = t.pnl > 0
                c = '#00c853' if win else '#ff1744'
                h = win_handle if win else loss_handle
                ax1.scatter(idx, highs[idx] * 1.01, marker='v', s=120,
                            color=c, zorder=5, edgecolors='black',
                            linewidth=0.5)
                legend_handles.append(h)

    pairs = _pair_trades(visible_trades)
    for buy, sell in pairs:
        bi = np.searchsorted(dates, buy.timestamp)
        si = np.searchsorted(dates, sell.timestamp)
        if bi < n and si < n:
            ax1.plot([bi, si], [closes[bi], closes[si]],
                     color='#999999', linestyle='--', linewidth=0.8, alpha=0.6)

    ax1.set_ylabel('Price')
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.2)
    if legend_handles:
        unique = dict((h.get_label(), h) for h in legend_handles)
        ax1.legend(unique.values(), [h.get_label() for h in unique.values()],
                   loc='upper left', fontsize=9)

    tick_step = max(1, n // 12)
    tick_positions = x[::tick_step]
    tick_labels = [dates[i].strftime('%Y-%m-%d')
                   for i in range(0, n, tick_step)]

    bottom_ax = ax2 if has_equity else ax1
    bottom_ax.set_xticks(tick_positions)
    bottom_ax.set_xticklabels(tick_labels, rotation=45, ha='right')

    if has_equity and equity_curve:
        eq_vals = [v for _, v in equity_curve[-n:]]
        eq_x = np.arange(len(eq_vals))
        ax2.plot(eq_x, eq_vals, color='#1976d2', linewidth=1.5)
        ax2.fill_between(eq_x, eq_vals, alpha=0.1, color='#1976d2')
        ax2.axhline(y=100000, color='gray', linestyle=':', linewidth=0.8,
                    alpha=0.5)
        ax2.set_ylabel('Equity ($)')
        ax2.grid(True, alpha=0.2)
        ax2.set_xlabel('Date')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved to {save_path}")
    else:
        plt.show()
