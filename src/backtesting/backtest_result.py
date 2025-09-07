"""Backtest result classes for storing and analyzing backtesting outcomes.

This module provides comprehensive result storage and analysis capabilities
for backtesting results, including performance metrics and visualization.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

@dataclass
class BacktestMetrics:
    """Comprehensive performance metrics for backtesting results."""
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0  # days
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    avg_trade_duration: float = 0.0  # hours
    avg_bars_held: float = 0.0
    volatility: float = 0.0
    var_95: float = 0.0  # Value at Risk 95%
    cvar_95: float = 0.0  # Conditional Value at Risk 95%
    beta: float = 0.0
    alpha: float = 0.0
    information_ratio: float = 0.0
    recovery_factor: float = 0.0
    ulcer_index: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'Total Return': f"{self.total_return:.2%}",
            'Annual Return': f"{self.annual_return:.2%}",
            'Sharpe Ratio': f"{self.sharpe_ratio:.2f}",
            'Sortino Ratio': f"{self.sortino_ratio:.2f}",
            'Calmar Ratio': f"{self.calmar_ratio:.2f}",
            'Max Drawdown': f"{self.max_drawdown:.2%}",
            'Max DD Duration': f"{self.max_drawdown_duration} days",
            'Win Rate': f"{self.win_rate:.2%}",
            'Profit Factor': f"{self.profit_factor:.2f}",
            'Avg Win': f"${self.avg_win:.2f}",
            'Avg Loss': f"${self.avg_loss:.2f}",
            'Largest Win': f"${self.largest_win:.2f}",
            'Largest Loss': f"${self.largest_loss:.2f}",
            'Total Trades': self.total_trades,
            'Winning Trades': self.winning_trades,
            'Losing Trades': self.losing_trades,
            'Avg Trade Duration': f"{self.avg_trade_duration:.1f} hours",
            'Volatility': f"{self.volatility:.2%}",
            'VaR 95%': f"${self.var_95:.2f}",
            'CVaR 95%': f"${self.cvar_95:.2f}",
            'Beta': f"{self.beta:.2f}",
            'Alpha': f"{self.alpha:.2%}",
            'Information Ratio': f"{self.information_ratio:.2f}",
            'Recovery Factor': f"{self.recovery_factor:.2f}",
            'Ulcer Index': f"{self.ulcer_index:.2f}"
        }

@dataclass
class DrawdownPeriod:
    """Represents a drawdown period."""
    start_date: datetime
    end_date: datetime
    peak_value: float
    trough_value: float
    drawdown_pct: float
    duration_days: int
    recovery_date: Optional[datetime] = None
    recovery_duration_days: Optional[int] = None
    
@dataclass
class MonthlyReturns:
    """Monthly return analysis."""
    returns: Dict[str, float] = field(default_factory=dict)  # 'YYYY-MM': return
    avg_monthly_return: float = 0.0
    best_month: Tuple[str, float] = ('', 0.0)
    worst_month: Tuple[str, float] = ('', 0.0)
    positive_months: int = 0
    negative_months: int = 0
    monthly_win_rate: float = 0.0
    monthly_volatility: float = 0.0

class BacktestResult:
    """Comprehensive backtesting result container."""
    
    def __init__(self, start_date: datetime, end_date: datetime,
                 initial_balance: float, final_balance: float,
                 total_trades: int, winning_trades: int, losing_trades: int,
                 trades: List, equity_curve: List[Tuple[datetime, float]],
                 metrics: BacktestMetrics, config: Any):
        """Initialize backtest result.
        
        Args:
            start_date: Backtest start date
            end_date: Backtest end date
            initial_balance: Starting balance
            final_balance: Ending balance
            total_trades: Total number of trades
            winning_trades: Number of winning trades
            losing_trades: Number of losing trades
            trades: List of trade objects
            equity_curve: List of (datetime, equity) tuples
            metrics: Performance metrics
            config: Backtest configuration
        """
        self.start_date = start_date
        self.end_date = end_date
        self.initial_balance = initial_balance
        self.final_balance = final_balance
        self.total_trades = total_trades
        self.winning_trades = winning_trades
        self.losing_trades = losing_trades
        self.trades = trades
        self.equity_curve = equity_curve
        self.metrics = metrics
        self.config = config
        
        # Calculated properties
        self._trades_df: Optional[pd.DataFrame] = None
        self._equity_df: Optional[pd.DataFrame] = None
        self._drawdown_periods: Optional[List[DrawdownPeriod]] = None
        self._monthly_returns: Optional[MonthlyReturns] = None
        
    @property
    def duration_days(self) -> int:
        """Total backtest duration in days."""
        return (self.end_date - self.start_date).days
    
    @property
    def average_trade(self) -> float:
        """Average trade P&L."""
        if not self.trades:
            return 0.0
        return sum(trade.pnl for trade in self.trades) / len(self.trades)
    
    @property
    def total_pnl(self) -> float:
        """Total profit and loss."""
        return self.final_balance - self.initial_balance
    
    @property
    def total_commission(self) -> float:
        """Total commission paid."""
        return sum(trade.commission for trade in self.trades)
    
    @property
    def trades_df(self) -> pd.DataFrame:
        """Get trades as DataFrame."""
        if self._trades_df is None:
            self._trades_df = self._create_trades_dataframe()
        return self._trades_df
    
    @property
    def equity_df(self) -> pd.DataFrame:
        """Get equity curve as DataFrame."""
        if self._equity_df is None:
            self._equity_df = self._create_equity_dataframe()
        return self._equity_df
    
    @property
    def drawdown_periods(self) -> List[DrawdownPeriod]:
        """Get drawdown periods."""
        if self._drawdown_periods is None:
            self._drawdown_periods = self._calculate_drawdown_periods()
        return self._drawdown_periods
    
    @property
    def monthly_returns(self) -> MonthlyReturns:
        """Get monthly returns analysis."""
        if self._monthly_returns is None:
            self._monthly_returns = self._calculate_monthly_returns()
        return self._monthly_returns
    
    def _create_trades_dataframe(self) -> pd.DataFrame:
        """Create DataFrame from trades list."""
        if not self.trades:
            return pd.DataFrame()
        
        data = []
        for trade in self.trades:
            data.append({
                'symbol': trade.symbol,
                'side': trade.side.value,
                'quantity': trade.quantity,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'entry_time': trade.entry_time,
                'exit_time': trade.exit_time,
                'pnl': trade.pnl,
                'commission': trade.commission,
                'duration': trade.duration,
                'return_pct': trade.return_pct
            })
        
        df = pd.DataFrame(data)
        df.set_index('exit_time', inplace=True)
        return df
    
    def _create_equity_dataframe(self) -> pd.DataFrame:
        """Create DataFrame from equity curve."""
        if not self.equity_curve:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.equity_curve, columns=['timestamp', 'equity'])
        df.set_index('timestamp', inplace=True)
        
        # Calculate returns and drawdown
        df['returns'] = df['equity'].pct_change()
        df['cumulative_returns'] = (df['equity'] / self.initial_balance) - 1
        
        # Calculate running maximum and drawdown
        df['running_max'] = df['equity'].expanding().max()
        df['drawdown'] = (df['equity'] - df['running_max']) / df['running_max']
        df['drawdown_pct'] = df['drawdown'] * 100
        
        return df
    
    def _calculate_drawdown_periods(self) -> List[DrawdownPeriod]:
        """Calculate all drawdown periods."""
        if self.equity_df.empty:
            return []
        
        drawdown_periods = []
        equity_values = self.equity_df['equity'].values
        timestamps = self.equity_df.index.values
        
        peak_idx = 0
        peak_value = equity_values[0]
        in_drawdown = False
        start_idx = 0
        
        for i, equity in enumerate(equity_values):
            if equity > peak_value:
                # New peak
                if in_drawdown:
                    # End of drawdown period
                    trough_idx = np.argmin(equity_values[start_idx:i]) + start_idx
                    trough_value = equity_values[trough_idx]
                    
                    drawdown_period = DrawdownPeriod(
                        start_date=pd.to_datetime(timestamps[start_idx]),
                        end_date=pd.to_datetime(timestamps[trough_idx]),
                        peak_value=peak_value,
                        trough_value=trough_value,
                        drawdown_pct=(peak_value - trough_value) / peak_value,
                        duration_days=(pd.to_datetime(timestamps[trough_idx]) - 
                                     pd.to_datetime(timestamps[start_idx])).days,
                        recovery_date=pd.to_datetime(timestamps[i]),
                        recovery_duration_days=(pd.to_datetime(timestamps[i]) - 
                                              pd.to_datetime(timestamps[trough_idx])).days
                    )
                    drawdown_periods.append(drawdown_period)
                    in_drawdown = False
                
                peak_value = equity
                peak_idx = i
            elif equity < peak_value and not in_drawdown:
                # Start of new drawdown
                in_drawdown = True
                start_idx = peak_idx
        
        # Handle ongoing drawdown at the end
        if in_drawdown:
            trough_idx = np.argmin(equity_values[start_idx:]) + start_idx
            trough_value = equity_values[trough_idx]
            
            drawdown_period = DrawdownPeriod(
                start_date=pd.to_datetime(timestamps[start_idx]),
                end_date=pd.to_datetime(timestamps[trough_idx]),
                peak_value=peak_value,
                trough_value=trough_value,
                drawdown_pct=(peak_value - trough_value) / peak_value,
                duration_days=(pd.to_datetime(timestamps[trough_idx]) - 
                             pd.to_datetime(timestamps[start_idx])).days
            )
            drawdown_periods.append(drawdown_period)
        
        return drawdown_periods
    
    def _calculate_monthly_returns(self) -> MonthlyReturns:
        """Calculate monthly returns analysis."""
        if self.equity_df.empty:
            return MonthlyReturns()
        
        # Resample to monthly
        monthly_equity = self.equity_df['equity'].resample('M').last()
        monthly_returns_series = monthly_equity.pct_change().dropna()
        
        returns_dict = {}
        for date, ret in monthly_returns_series.items():
            month_key = date.strftime('%Y-%m')
            returns_dict[month_key] = ret
        
        if not returns_dict:
            return MonthlyReturns()
        
        returns_values = list(returns_dict.values())
        
        # Find best and worst months
        best_return = max(returns_values)
        worst_return = min(returns_values)
        
        best_month = next(month for month, ret in returns_dict.items() if ret == best_return)
        worst_month = next(month for month, ret in returns_dict.items() if ret == worst_return)
        
        # Calculate statistics
        positive_months = sum(1 for ret in returns_values if ret > 0)
        negative_months = sum(1 for ret in returns_values if ret < 0)
        
        return MonthlyReturns(
            returns=returns_dict,
            avg_monthly_return=np.mean(returns_values),
            best_month=(best_month, best_return),
            worst_month=(worst_month, worst_return),
            positive_months=positive_months,
            negative_months=negative_months,
            monthly_win_rate=positive_months / len(returns_values) if returns_values else 0,
            monthly_volatility=np.std(returns_values) if len(returns_values) > 1 else 0
        )
    
    def get_trade_analysis(self) -> Dict[str, Any]:
        """Get detailed trade analysis."""
        if self.trades_df.empty:
            return {}
        
        df = self.trades_df
        
        # Basic statistics
        winning_trades = df[df['pnl'] > 0]
        losing_trades = df[df['pnl'] < 0]
        
        analysis = {
            'total_trades': len(df),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(df) if len(df) > 0 else 0,
            'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
            'avg_loss': losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0,
            'largest_win': df['pnl'].max(),
            'largest_loss': df['pnl'].min(),
            'avg_trade': df['pnl'].mean(),
            'total_pnl': df['pnl'].sum(),
            'total_commission': df['commission'].sum(),
            'avg_duration': df['duration'].mean(),
            'profit_factor': abs(winning_trades['pnl'].sum() / losing_trades['pnl'].sum()) 
                           if len(losing_trades) > 0 and losing_trades['pnl'].sum() != 0 else float('inf')
        }
        
        # Trade distribution by symbol
        symbol_stats = df.groupby('symbol').agg({
            'pnl': ['count', 'sum', 'mean'],
            'return_pct': 'mean'
        }).round(4)
        analysis['by_symbol'] = symbol_stats.to_dict()
        
        # Trade distribution by side
        side_stats = df.groupby('side').agg({
            'pnl': ['count', 'sum', 'mean'],
            'return_pct': 'mean'
        }).round(4)
        analysis['by_side'] = side_stats.to_dict()
        
        return analysis
    
    def get_risk_analysis(self) -> Dict[str, Any]:
        """Get detailed risk analysis."""
        if self.equity_df.empty:
            return {}
        
        df = self.equity_df
        returns = df['returns'].dropna()
        
        if len(returns) == 0:
            return {}
        
        # Risk metrics
        analysis = {
            'volatility_daily': returns.std(),
            'volatility_annual': returns.std() * np.sqrt(252),
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis(),
            'var_95': returns.quantile(0.05),
            'var_99': returns.quantile(0.01),
            'cvar_95': returns[returns <= returns.quantile(0.05)].mean(),
            'cvar_99': returns[returns <= returns.quantile(0.01)].mean(),
            'max_drawdown': df['drawdown'].min(),
            'avg_drawdown': df[df['drawdown'] < 0]['drawdown'].mean() if (df['drawdown'] < 0).any() else 0,
            'drawdown_periods': len(self.drawdown_periods),
            'max_drawdown_duration': max([dd.duration_days for dd in self.drawdown_periods]) 
                                   if self.drawdown_periods else 0
        }
        
        # Ulcer Index
        squared_drawdowns = (df['drawdown'] * 100) ** 2
        analysis['ulcer_index'] = np.sqrt(squared_drawdowns.mean())
        
        return analysis
    
    def summary(self) -> str:
        """Generate a comprehensive summary report."""
        summary_lines = [
            "=" * 60,
            "BACKTEST SUMMARY REPORT",
            "=" * 60,
            f"Period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}",
            f"Duration: {self.duration_days} days",
            "",
            "PERFORMANCE OVERVIEW",
            "-" * 30,
            f"Initial Balance: ${self.initial_balance:,.2f}",
            f"Final Balance: ${self.final_balance:,.2f}",
            f"Total Return: {self.metrics.total_return:.2%}",
            f"Annual Return: {self.metrics.annual_return:.2%}",
            f"Sharpe Ratio: {self.metrics.sharpe_ratio:.2f}",
            f"Max Drawdown: {self.metrics.max_drawdown:.2%}",
            "",
            "TRADE STATISTICS",
            "-" * 30,
            f"Total Trades: {self.total_trades}",
            f"Winning Trades: {self.winning_trades}",
            f"Losing Trades: {self.losing_trades}",
            f"Win Rate: {self.metrics.win_rate:.2%}",
            f"Profit Factor: {self.metrics.profit_factor:.2f}",
            f"Average Trade: ${self.average_trade:.2f}",
            f"Average Win: ${self.metrics.avg_win:.2f}",
            f"Average Loss: ${self.metrics.avg_loss:.2f}",
            f"Largest Win: ${self.metrics.largest_win:.2f}",
            f"Largest Loss: ${self.metrics.largest_loss:.2f}",
            "",
            "RISK METRICS",
            "-" * 30,
            f"Volatility: {self.metrics.volatility:.2%}",
            f"VaR 95%: ${self.metrics.var_95:.2f}",
            f"CVaR 95%: ${self.metrics.cvar_95:.2f}",
            f"Ulcer Index: {self.metrics.ulcer_index:.2f}",
            "=" * 60
        ]
        
        return "\n".join(summary_lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'start_date': self.start_date.isoformat(),
            'end_date': self.end_date.isoformat(),
            'duration_days': self.duration_days,
            'initial_balance': self.initial_balance,
            'final_balance': self.final_balance,
            'total_pnl': self.total_pnl,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'average_trade': self.average_trade,
            'total_commission': self.total_commission,
            'metrics': self.metrics.to_dict(),
            'trade_analysis': self.get_trade_analysis(),
            'risk_analysis': self.get_risk_analysis(),
            'monthly_returns': {
                'returns': self.monthly_returns.returns,
                'avg_monthly_return': self.monthly_returns.avg_monthly_return,
                'best_month': self.monthly_returns.best_month,
                'worst_month': self.monthly_returns.worst_month,
                'monthly_win_rate': self.monthly_returns.monthly_win_rate
            }
        }
    
    def save_to_csv(self, filepath: str):
        """Save trades to CSV file."""
        if not self.trades_df.empty:
            self.trades_df.to_csv(filepath)
            logger.info(f"Trades saved to {filepath}")
        else:
            logger.warning("No trades to save")
    
    def save_equity_curve(self, filepath: str):
        """Save equity curve to CSV file."""
        if not self.equity_df.empty:
            self.equity_df.to_csv(filepath)
            logger.info(f"Equity curve saved to {filepath}")
        else:
            logger.warning("No equity data to save")