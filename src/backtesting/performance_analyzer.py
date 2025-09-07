"""Performance analyzer for advanced backtesting analysis and visualization.

This module provides comprehensive analysis tools for backtesting results,
including statistical analysis, risk metrics, and visualization capabilities.
"""

import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from scipy import stats
import warnings

from .backtest_result import BacktestResult, BacktestMetrics

logger = logging.getLogger(__name__)

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

@dataclass
class AnalysisConfig:
    """Configuration for performance analysis."""
    benchmark_symbol: Optional[str] = None
    risk_free_rate: float = 0.02  # 2% annual
    confidence_level: float = 0.95
    rolling_window: int = 252  # 1 year for daily data
    figure_size: Tuple[int, int] = (12, 8)
    save_plots: bool = False
    plot_directory: str = "plots"
    
@dataclass
class RiskMetrics:
    """Comprehensive risk metrics."""
    volatility: float = 0.0
    downside_volatility: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    cvar_99: float = 0.0
    max_drawdown: float = 0.0
    avg_drawdown: float = 0.0
    drawdown_duration: float = 0.0
    ulcer_index: float = 0.0
    pain_index: float = 0.0
    burke_ratio: float = 0.0
    martin_ratio: float = 0.0
    
@dataclass
class ReturnMetrics:
    """Return-based performance metrics."""
    total_return: float = 0.0
    annual_return: float = 0.0
    excess_return: float = 0.0
    geometric_mean: float = 0.0
    arithmetic_mean: float = 0.0
    median_return: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    best_month: float = 0.0
    worst_month: float = 0.0
    positive_months: int = 0
    negative_months: int = 0
    
@dataclass
class RatioMetrics:
    """Risk-adjusted return ratios."""
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    sterling_ratio: float = 0.0
    burke_ratio: float = 0.0
    information_ratio: float = 0.0
    treynor_ratio: float = 0.0
    jensen_alpha: float = 0.0
    beta: float = 0.0
    r_squared: float = 0.0
    
class PerformanceAnalyzer:
    """Advanced performance analyzer for backtesting results."""
    
    def __init__(self, config: Optional[AnalysisConfig] = None):
        """Initialize performance analyzer.
        
        Args:
            config: Analysis configuration
        """
        self.config = config or AnalysisConfig()
        self.benchmark_data: Optional[pd.DataFrame] = None
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        logger.info("Performance analyzer initialized")
    
    def set_benchmark(self, benchmark_data: pd.DataFrame):
        """Set benchmark data for comparison.
        
        Args:
            benchmark_data: Benchmark price data with 'close' column
        """
        self.benchmark_data = benchmark_data.copy()
        logger.info(f"Benchmark data set with {len(benchmark_data)} periods")
    
    def analyze_result(self, result: BacktestResult) -> Dict[str, Any]:
        """Perform comprehensive analysis of backtest result.
        
        Args:
            result: Backtest result to analyze
            
        Returns:
            Dictionary with comprehensive analysis
        """
        analysis = {
            'basic_metrics': self._calculate_basic_metrics(result),
            'risk_metrics': self._calculate_risk_metrics(result),
            'return_metrics': self._calculate_return_metrics(result),
            'ratio_metrics': self._calculate_ratio_metrics(result),
            'trade_analysis': self._analyze_trades(result),
            'drawdown_analysis': self._analyze_drawdowns(result),
            'monthly_analysis': self._analyze_monthly_performance(result),
            'rolling_metrics': self._calculate_rolling_metrics(result)
        }
        
        if self.benchmark_data is not None:
            analysis['benchmark_comparison'] = self._compare_to_benchmark(result)
        
        logger.info("Comprehensive analysis completed")
        return analysis
    
    def _calculate_basic_metrics(self, result: BacktestResult) -> Dict[str, Any]:
        """Calculate basic performance metrics."""
        return {
            'start_date': result.start_date.strftime('%Y-%m-%d'),
            'end_date': result.end_date.strftime('%Y-%m-%d'),
            'duration_days': result.duration_days,
            'initial_balance': result.initial_balance,
            'final_balance': result.final_balance,
            'total_pnl': result.total_pnl,
            'total_return': result.metrics.total_return,
            'annual_return': result.metrics.annual_return,
            'total_trades': result.total_trades,
            'winning_trades': result.winning_trades,
            'losing_trades': result.losing_trades,
            'win_rate': result.metrics.win_rate,
            'average_trade': result.average_trade,
            'total_commission': result.total_commission
        }
    
    def _calculate_risk_metrics(self, result: BacktestResult) -> RiskMetrics:
        """Calculate comprehensive risk metrics."""
        if result.equity_df.empty:
            return RiskMetrics()
        
        returns = result.equity_df['returns'].dropna()
        equity_values = result.equity_df['equity'].values
        
        if len(returns) == 0:
            return RiskMetrics()
        
        # Basic volatility
        volatility = returns.std() * np.sqrt(252)  # Annualized
        
        # Downside volatility (Sortino denominator)
        negative_returns = returns[returns < 0]
        downside_volatility = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
        
        # Value at Risk
        var_95 = returns.quantile(0.05)
        var_99 = returns.quantile(0.01)
        
        # Conditional Value at Risk
        cvar_95 = returns[returns <= var_95].mean() if (returns <= var_95).any() else 0
        cvar_99 = returns[returns <= var_99].mean() if (returns <= var_99).any() else 0
        
        # Drawdown metrics
        drawdowns = result.equity_df['drawdown'].values
        max_drawdown = abs(drawdowns.min())
        avg_drawdown = abs(drawdowns[drawdowns < 0].mean()) if (drawdowns < 0).any() else 0
        
        # Drawdown duration
        drawdown_periods = result.drawdown_periods
        avg_drawdown_duration = np.mean([dd.duration_days for dd in drawdown_periods]) if drawdown_periods else 0
        
        # Ulcer Index
        squared_drawdowns = (drawdowns * 100) ** 2
        ulcer_index = np.sqrt(squared_drawdowns.mean())
        
        # Pain Index (average drawdown)
        pain_index = abs(drawdowns.mean()) * 100
        
        # Burke Ratio components
        burke_ratio = result.metrics.annual_return / ulcer_index if ulcer_index > 0 else 0
        
        # Martin Ratio (similar to Ulcer Performance Index)
        martin_ratio = result.metrics.annual_return / ulcer_index if ulcer_index > 0 else 0
        
        return RiskMetrics(
            volatility=volatility,
            downside_volatility=downside_volatility,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            max_drawdown=max_drawdown,
            avg_drawdown=avg_drawdown,
            drawdown_duration=avg_drawdown_duration,
            ulcer_index=ulcer_index,
            pain_index=pain_index,
            burke_ratio=burke_ratio,
            martin_ratio=martin_ratio
        )
    
    def _calculate_return_metrics(self, result: BacktestResult) -> ReturnMetrics:
        """Calculate return-based metrics."""
        if result.equity_df.empty:
            return ReturnMetrics()
        
        returns = result.equity_df['returns'].dropna()
        
        if len(returns) == 0:
            return ReturnMetrics()
        
        # Basic return metrics
        total_return = result.metrics.total_return
        annual_return = result.metrics.annual_return
        excess_return = annual_return - self.config.risk_free_rate
        
        # Statistical measures
        geometric_mean = (1 + returns).prod() ** (252 / len(returns)) - 1
        arithmetic_mean = returns.mean() * 252
        median_return = returns.median() * 252
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # Monthly analysis
        monthly_returns = result.monthly_returns
        best_month = max(monthly_returns.returns.values()) if monthly_returns.returns else 0
        worst_month = min(monthly_returns.returns.values()) if monthly_returns.returns else 0
        
        return ReturnMetrics(
            total_return=total_return,
            annual_return=annual_return,
            excess_return=excess_return,
            geometric_mean=geometric_mean,
            arithmetic_mean=arithmetic_mean,
            median_return=median_return,
            skewness=skewness,
            kurtosis=kurtosis,
            best_month=best_month,
            worst_month=worst_month,
            positive_months=monthly_returns.positive_months,
            negative_months=monthly_returns.negative_months
        )
    
    def _calculate_ratio_metrics(self, result: BacktestResult) -> RatioMetrics:
        """Calculate risk-adjusted return ratios."""
        if result.equity_df.empty:
            return RatioMetrics()
        
        returns = result.equity_df['returns'].dropna()
        
        if len(returns) == 0:
            return RatioMetrics()
        
        annual_return = result.metrics.annual_return
        excess_return = annual_return - self.config.risk_free_rate
        volatility = returns.std() * np.sqrt(252)
        
        # Sharpe Ratio
        sharpe_ratio = excess_return / volatility if volatility > 0 else 0
        
        # Sortino Ratio
        negative_returns = returns[returns < 0]
        downside_std = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
        sortino_ratio = excess_return / downside_std if downside_std > 0 else 0
        
        # Calmar Ratio
        max_drawdown = abs(result.equity_df['drawdown'].min())
        calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0
        
        # Sterling Ratio (similar to Calmar but uses average drawdown)
        avg_drawdown = abs(result.equity_df['drawdown'][result.equity_df['drawdown'] < 0].mean())
        sterling_ratio = annual_return / avg_drawdown if avg_drawdown > 0 else 0
        
        # Burke Ratio (using Ulcer Index)
        squared_drawdowns = (result.equity_df['drawdown'] * 100) ** 2
        ulcer_index = np.sqrt(squared_drawdowns.mean())
        burke_ratio = annual_return / ulcer_index if ulcer_index > 0 else 0
        
        # Benchmark-dependent ratios (if benchmark available)
        information_ratio = 0
        treynor_ratio = 0
        jensen_alpha = 0
        beta = 0
        r_squared = 0
        
        if self.benchmark_data is not None:
            benchmark_metrics = self._calculate_benchmark_metrics(result)
            information_ratio = benchmark_metrics.get('information_ratio', 0)
            treynor_ratio = benchmark_metrics.get('treynor_ratio', 0)
            jensen_alpha = benchmark_metrics.get('jensen_alpha', 0)
            beta = benchmark_metrics.get('beta', 0)
            r_squared = benchmark_metrics.get('r_squared', 0)
        
        return RatioMetrics(
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            sterling_ratio=sterling_ratio,
            burke_ratio=burke_ratio,
            information_ratio=information_ratio,
            treynor_ratio=treynor_ratio,
            jensen_alpha=jensen_alpha,
            beta=beta,
            r_squared=r_squared
        )
    
    def _analyze_trades(self, result: BacktestResult) -> Dict[str, Any]:
        """Analyze trade patterns and statistics."""
        if result.trades_df.empty:
            return {}
        
        df = result.trades_df
        
        # Basic trade statistics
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
            'median_trade': df['pnl'].median(),
            'std_trade': df['pnl'].std(),
            'profit_factor': abs(winning_trades['pnl'].sum() / losing_trades['pnl'].sum()) 
                           if len(losing_trades) > 0 and losing_trades['pnl'].sum() != 0 else float('inf'),
            'avg_duration': df['duration'].mean(),
            'median_duration': df['duration'].median()
        }
        
        # Trade distribution analysis
        if len(df) > 0:
            analysis['pnl_distribution'] = {
                'percentiles': {
                    '5%': df['pnl'].quantile(0.05),
                    '25%': df['pnl'].quantile(0.25),
                    '50%': df['pnl'].quantile(0.50),
                    '75%': df['pnl'].quantile(0.75),
                    '95%': df['pnl'].quantile(0.95)
                },
                'skewness': df['pnl'].skew(),
                'kurtosis': df['pnl'].kurtosis()
            }
            
            # Consecutive wins/losses
            pnl_signs = np.sign(df['pnl'])
            consecutive_analysis = self._analyze_consecutive_trades(pnl_signs)
            analysis['consecutive_trades'] = consecutive_analysis
        
        return analysis
    
    def _analyze_consecutive_trades(self, pnl_signs: np.ndarray) -> Dict[str, Any]:
        """Analyze consecutive winning/losing streaks."""
        if len(pnl_signs) == 0:
            return {}
        
        # Find consecutive sequences
        changes = np.diff(np.concatenate(([0], pnl_signs, [0])))
        starts = np.where(changes != 0)[0]
        
        streaks = []
        for i in range(len(starts) - 1):
            start_idx = starts[i]
            end_idx = starts[i + 1]
            length = end_idx - start_idx
            sign = pnl_signs[start_idx]
            streaks.append((sign, length))
        
        if not streaks:
            return {}
        
        # Analyze streaks
        winning_streaks = [length for sign, length in streaks if sign > 0]
        losing_streaks = [length for sign, length in streaks if sign < 0]
        
        return {
            'max_winning_streak': max(winning_streaks) if winning_streaks else 0,
            'max_losing_streak': max(losing_streaks) if losing_streaks else 0,
            'avg_winning_streak': np.mean(winning_streaks) if winning_streaks else 0,
            'avg_losing_streak': np.mean(losing_streaks) if losing_streaks else 0,
            'total_winning_streaks': len(winning_streaks),
            'total_losing_streaks': len(losing_streaks)
        }
    
    def _analyze_drawdowns(self, result: BacktestResult) -> Dict[str, Any]:
        """Analyze drawdown periods in detail."""
        drawdown_periods = result.drawdown_periods
        
        if not drawdown_periods:
            return {}
        
        # Drawdown statistics
        drawdown_pcts = [dd.drawdown_pct for dd in drawdown_periods]
        durations = [dd.duration_days for dd in drawdown_periods]
        recovery_durations = [dd.recovery_duration_days for dd in drawdown_periods 
                            if dd.recovery_duration_days is not None]
        
        analysis = {
            'total_drawdown_periods': len(drawdown_periods),
            'max_drawdown': max(drawdown_pcts) if drawdown_pcts else 0,
            'avg_drawdown': np.mean(drawdown_pcts) if drawdown_pcts else 0,
            'median_drawdown': np.median(drawdown_pcts) if drawdown_pcts else 0,
            'max_drawdown_duration': max(durations) if durations else 0,
            'avg_drawdown_duration': np.mean(durations) if durations else 0,
            'median_drawdown_duration': np.median(durations) if durations else 0,
            'avg_recovery_duration': np.mean(recovery_durations) if recovery_durations else 0,
            'median_recovery_duration': np.median(recovery_durations) if recovery_durations else 0
        }
        
        # Worst drawdown details
        worst_drawdown = max(drawdown_periods, key=lambda x: x.drawdown_pct)
        analysis['worst_drawdown'] = {
            'start_date': worst_drawdown.start_date.strftime('%Y-%m-%d'),
            'end_date': worst_drawdown.end_date.strftime('%Y-%m-%d'),
            'drawdown_pct': worst_drawdown.drawdown_pct,
            'duration_days': worst_drawdown.duration_days,
            'recovery_date': worst_drawdown.recovery_date.strftime('%Y-%m-%d') 
                           if worst_drawdown.recovery_date else None,
            'recovery_duration_days': worst_drawdown.recovery_duration_days
        }
        
        return analysis
    
    def _analyze_monthly_performance(self, result: BacktestResult) -> Dict[str, Any]:
        """Analyze monthly performance patterns."""
        monthly_returns = result.monthly_returns
        
        if not monthly_returns.returns:
            return {}
        
        returns_values = list(monthly_returns.returns.values())
        
        analysis = {
            'total_months': len(returns_values),
            'positive_months': monthly_returns.positive_months,
            'negative_months': monthly_returns.negative_months,
            'monthly_win_rate': monthly_returns.monthly_win_rate,
            'avg_monthly_return': monthly_returns.avg_monthly_return,
            'monthly_volatility': monthly_returns.monthly_volatility,
            'best_month': {
                'date': monthly_returns.best_month[0],
                'return': monthly_returns.best_month[1]
            },
            'worst_month': {
                'date': monthly_returns.worst_month[0],
                'return': monthly_returns.worst_month[1]
            },
            'monthly_percentiles': {
                '5%': np.percentile(returns_values, 5),
                '25%': np.percentile(returns_values, 25),
                '50%': np.percentile(returns_values, 50),
                '75%': np.percentile(returns_values, 75),
                '95%': np.percentile(returns_values, 95)
            }
        }
        
        return analysis
    
    def _calculate_rolling_metrics(self, result: BacktestResult) -> Dict[str, Any]:
        """Calculate rolling performance metrics."""
        if result.equity_df.empty:
            return {}
        
        df = result.equity_df
        window = min(self.config.rolling_window, len(df) // 4)  # At least 4 windows
        
        if window < 30:  # Need minimum data for meaningful rolling metrics
            return {}
        
        # Rolling returns
        rolling_returns = df['returns'].rolling(window=window)
        
        # Rolling metrics
        rolling_sharpe = (rolling_returns.mean() * 252) / (rolling_returns.std() * np.sqrt(252))
        rolling_volatility = rolling_returns.std() * np.sqrt(252)
        rolling_max_dd = df['drawdown'].rolling(window=window).min()
        
        analysis = {
            'window_size': window,
            'rolling_sharpe': {
                'mean': rolling_sharpe.mean(),
                'std': rolling_sharpe.std(),
                'min': rolling_sharpe.min(),
                'max': rolling_sharpe.max()
            },
            'rolling_volatility': {
                'mean': rolling_volatility.mean(),
                'std': rolling_volatility.std(),
                'min': rolling_volatility.min(),
                'max': rolling_volatility.max()
            },
            'rolling_max_drawdown': {
                'mean': rolling_max_dd.mean(),
                'std': rolling_max_dd.std(),
                'min': rolling_max_dd.min(),
                'max': rolling_max_dd.max()
            }
        }
        
        return analysis
    
    def _compare_to_benchmark(self, result: BacktestResult) -> Dict[str, Any]:
        """Compare strategy performance to benchmark."""
        if self.benchmark_data is None or result.equity_df.empty:
            return {}
        
        # Align dates
        strategy_df = result.equity_df.copy()
        benchmark_df = self.benchmark_data.copy()
        
        # Calculate benchmark returns
        benchmark_df['returns'] = benchmark_df['close'].pct_change()
        benchmark_df['cumulative_returns'] = (1 + benchmark_df['returns']).cumprod() - 1
        
        # Align data
        common_dates = strategy_df.index.intersection(benchmark_df.index)
        if len(common_dates) == 0:
            return {}
        
        strategy_aligned = strategy_df.loc[common_dates]
        benchmark_aligned = benchmark_df.loc[common_dates]
        
        # Calculate comparison metrics
        strategy_returns = strategy_aligned['returns'].dropna()
        benchmark_returns = benchmark_aligned['returns'].dropna()
        
        if len(strategy_returns) == 0 or len(benchmark_returns) == 0:
            return {}
        
        # Align returns
        common_return_dates = strategy_returns.index.intersection(benchmark_returns.index)
        strategy_returns = strategy_returns.loc[common_return_dates]
        benchmark_returns = benchmark_returns.loc[common_return_dates]
        
        # Calculate metrics
        excess_returns = strategy_returns - benchmark_returns
        
        # Beta and Alpha
        if len(strategy_returns) > 1 and len(benchmark_returns) > 1:
            beta, alpha, r_value, p_value, std_err = stats.linregress(benchmark_returns, strategy_returns)
            r_squared = r_value ** 2
        else:
            beta = alpha = r_squared = 0
        
        # Information Ratio
        tracking_error = excess_returns.std() * np.sqrt(252)
        information_ratio = (excess_returns.mean() * 252) / tracking_error if tracking_error > 0 else 0
        
        # Treynor Ratio
        strategy_annual_return = strategy_returns.mean() * 252
        treynor_ratio = (strategy_annual_return - self.config.risk_free_rate) / beta if beta != 0 else 0
        
        # Jensen's Alpha (annualized)
        jensen_alpha = alpha * 252
        
        comparison = {
            'beta': beta,
            'alpha': alpha,
            'jensen_alpha': jensen_alpha,
            'r_squared': r_squared,
            'information_ratio': information_ratio,
            'treynor_ratio': treynor_ratio,
            'tracking_error': tracking_error,
            'correlation': strategy_returns.corr(benchmark_returns),
            'strategy_annual_return': strategy_annual_return,
            'benchmark_annual_return': benchmark_returns.mean() * 252,
            'excess_annual_return': excess_returns.mean() * 252,
            'strategy_volatility': strategy_returns.std() * np.sqrt(252),
            'benchmark_volatility': benchmark_returns.std() * np.sqrt(252)
        }
        
        return comparison
    
    def _calculate_benchmark_metrics(self, result: BacktestResult) -> Dict[str, Any]:
        """Calculate benchmark-dependent metrics."""
        comparison = self._compare_to_benchmark(result)
        return {
            'information_ratio': comparison.get('information_ratio', 0),
            'treynor_ratio': comparison.get('treynor_ratio', 0),
            'jensen_alpha': comparison.get('jensen_alpha', 0),
            'beta': comparison.get('beta', 0),
            'r_squared': comparison.get('r_squared', 0)
        }
    
    def create_performance_plots(self, result: BacktestResult, 
                               save_path: Optional[str] = None) -> Dict[str, plt.Figure]:
        """Create comprehensive performance visualization plots."""
        figures = {}
        
        # 1. Equity Curve
        fig1 = self._plot_equity_curve(result)
        figures['equity_curve'] = fig1
        
        # 2. Drawdown Chart
        fig2 = self._plot_drawdown(result)
        figures['drawdown'] = fig2
        
        # 3. Monthly Returns Heatmap
        fig3 = self._plot_monthly_returns_heatmap(result)
        figures['monthly_heatmap'] = fig3
        
        # 4. Trade Analysis
        fig4 = self._plot_trade_analysis(result)
        figures['trade_analysis'] = fig4
        
        # 5. Rolling Metrics
        fig5 = self._plot_rolling_metrics(result)
        figures['rolling_metrics'] = fig5
        
        # 6. Return Distribution
        fig6 = self._plot_return_distribution(result)
        figures['return_distribution'] = fig6
        
        # Save plots if requested
        if save_path and self.config.save_plots:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            for name, fig in figures.items():
                fig.savefig(f"{save_path}/{name}.png", dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved: {save_path}/{name}.png")
        
        return figures
    
    def _plot_equity_curve(self, result: BacktestResult) -> plt.Figure:
        """Plot equity curve with benchmark comparison if available."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.config.figure_size, 
                                      gridspec_kw={'height_ratios': [3, 1]})
        
        if not result.equity_df.empty:
            # Main equity curve
            equity_df = result.equity_df
            ax1.plot(equity_df.index, equity_df['equity'], label='Strategy', linewidth=2)
            
            # Benchmark if available
            if self.benchmark_data is not None:
                benchmark_aligned = self.benchmark_data.reindex(equity_df.index, method='ffill')
                benchmark_normalized = (benchmark_aligned['close'] / benchmark_aligned['close'].iloc[0] * 
                                       result.initial_balance)
                ax1.plot(equity_df.index, benchmark_normalized, 
                        label='Benchmark', alpha=0.7, linewidth=1.5)
            
            ax1.set_title('Equity Curve', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Returns subplot
            ax2.plot(equity_df.index, equity_df['returns'] * 100, alpha=0.7, linewidth=1)
            ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            ax2.set_title('Daily Returns (%)', fontsize=12)
            ax2.set_ylabel('Return (%)', fontsize=10)
            ax2.set_xlabel('Date', fontsize=12)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def _plot_drawdown(self, result: BacktestResult) -> plt.Figure:
        """Plot drawdown chart."""
        fig, ax = plt.subplots(figsize=self.config.figure_size)
        
        if not result.equity_df.empty:
            equity_df = result.equity_df
            ax.fill_between(equity_df.index, equity_df['drawdown'] * 100, 0, 
                          alpha=0.7, color='red', label='Drawdown')
            
            # Mark major drawdown periods
            for dd in result.drawdown_periods:
                if dd.drawdown_pct > 0.05:  # Mark drawdowns > 5%
                    ax.axvspan(dd.start_date, dd.end_date, alpha=0.3, color='darkred')
            
            ax.set_title('Drawdown Analysis', fontsize=14, fontweight='bold')
            ax.set_ylabel('Drawdown (%)', fontsize=12)
            ax.set_xlabel('Date', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def _plot_monthly_returns_heatmap(self, result: BacktestResult) -> plt.Figure:
        """Plot monthly returns heatmap."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        monthly_returns = result.monthly_returns
        if monthly_returns.returns:
            # Convert to DataFrame for heatmap
            data = []
            for date_str, ret in monthly_returns.returns.items():
                year, month = date_str.split('-')
                data.append({'Year': int(year), 'Month': int(month), 'Return': ret * 100})
            
            if data:
                df = pd.DataFrame(data)
                pivot_df = df.pivot(index='Year', columns='Month', values='Return')
                
                # Create heatmap
                sns.heatmap(pivot_df, annot=True, fmt='.1f', cmap='RdYlGn', 
                          center=0, ax=ax, cbar_kws={'label': 'Return (%)'})
                
                ax.set_title('Monthly Returns Heatmap (%)', fontsize=14, fontweight='bold')
                ax.set_xlabel('Month', fontsize=12)
                ax.set_ylabel('Year', fontsize=12)
        
        plt.tight_layout()
        return fig
    
    def _plot_trade_analysis(self, result: BacktestResult) -> plt.Figure:
        """Plot trade analysis charts."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        if not result.trades_df.empty:
            trades_df = result.trades_df
            
            # 1. P&L Distribution
            ax1.hist(trades_df['pnl'], bins=30, alpha=0.7, edgecolor='black')
            ax1.axvline(trades_df['pnl'].mean(), color='red', linestyle='--', 
                       label=f'Mean: ${trades_df["pnl"].mean():.2f}')
            ax1.set_title('Trade P&L Distribution', fontweight='bold')
            ax1.set_xlabel('P&L ($)')
            ax1.set_ylabel('Frequency')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Cumulative P&L
            cumulative_pnl = trades_df['pnl'].cumsum()
            ax2.plot(range(len(cumulative_pnl)), cumulative_pnl, linewidth=2)
            ax2.set_title('Cumulative P&L by Trade', fontweight='bold')
            ax2.set_xlabel('Trade Number')
            ax2.set_ylabel('Cumulative P&L ($)')
            ax2.grid(True, alpha=0.3)
            
            # 3. Trade Duration Distribution
            durations_hours = trades_df['duration'].dt.total_seconds() / 3600
            ax3.hist(durations_hours, bins=30, alpha=0.7, edgecolor='black')
            ax3.set_title('Trade Duration Distribution', fontweight='bold')
            ax3.set_xlabel('Duration (Hours)')
            ax3.set_ylabel('Frequency')
            ax3.grid(True, alpha=0.3)
            
            # 4. Win/Loss by Month
            trades_df['month'] = trades_df.index.month
            monthly_stats = trades_df.groupby('month')['pnl'].agg(['sum', 'count'])
            ax4.bar(monthly_stats.index, monthly_stats['sum'], alpha=0.7)
            ax4.set_title('Monthly P&L', fontweight='bold')
            ax4.set_xlabel('Month')
            ax4.set_ylabel('Total P&L ($)')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def _plot_rolling_metrics(self, result: BacktestResult) -> plt.Figure:
        """Plot rolling performance metrics."""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
        
        if not result.equity_df.empty:
            df = result.equity_df
            window = min(252, len(df) // 4)
            
            if window >= 30:
                # Rolling Sharpe Ratio
                rolling_returns = df['returns'].rolling(window=window)
                rolling_sharpe = (rolling_returns.mean() * 252) / (rolling_returns.std() * np.sqrt(252))
                
                ax1.plot(df.index, rolling_sharpe, linewidth=2)
                ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
                ax1.set_title(f'Rolling Sharpe Ratio ({window} periods)', fontweight='bold')
                ax1.set_ylabel('Sharpe Ratio')
                ax1.grid(True, alpha=0.3)
                
                # Rolling Volatility
                rolling_vol = rolling_returns.std() * np.sqrt(252) * 100
                ax2.plot(df.index, rolling_vol, linewidth=2, color='orange')
                ax2.set_title(f'Rolling Volatility ({window} periods)', fontweight='bold')
                ax2.set_ylabel('Volatility (%)')
                ax2.grid(True, alpha=0.3)
                
                # Rolling Max Drawdown
                rolling_dd = df['drawdown'].rolling(window=window).min() * 100
                ax3.fill_between(df.index, rolling_dd, 0, alpha=0.7, color='red')
                ax3.set_title(f'Rolling Max Drawdown ({window} periods)', fontweight='bold')
                ax3.set_ylabel('Max Drawdown (%)')
                ax3.set_xlabel('Date')
                ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def _plot_return_distribution(self, result: BacktestResult) -> plt.Figure:
        """Plot return distribution analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        if not result.equity_df.empty:
            returns = result.equity_df['returns'].dropna() * 100
            
            # 1. Histogram with normal distribution overlay
            ax1.hist(returns, bins=50, density=True, alpha=0.7, edgecolor='black')
            
            # Fit normal distribution
            mu, sigma = stats.norm.fit(returns)
            x = np.linspace(returns.min(), returns.max(), 100)
            ax1.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, 
                    label=f'Normal (μ={mu:.2f}, σ={sigma:.2f})')
            
            ax1.set_title('Return Distribution', fontweight='bold')
            ax1.set_xlabel('Daily Return (%)')
            ax1.set_ylabel('Density')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Q-Q Plot
            stats.probplot(returns, dist="norm", plot=ax2)
            ax2.set_title('Q-Q Plot (Normal Distribution)', fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            # 3. Box Plot
            ax3.boxplot(returns, vert=True)
            ax3.set_title('Return Distribution Box Plot', fontweight='bold')
            ax3.set_ylabel('Daily Return (%)')
            ax3.grid(True, alpha=0.3)
            
            # 4. Autocorrelation
            from statsmodels.tsa.stattools import acf
            autocorr = acf(returns, nlags=20, fft=True)
            ax4.bar(range(len(autocorr)), autocorr, alpha=0.7)
            ax4.axhline(y=0, color='red', linestyle='-', alpha=0.5)
            ax4.set_title('Return Autocorrelation', fontweight='bold')
            ax4.set_xlabel('Lag')
            ax4.set_ylabel('Autocorrelation')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_comprehensive_report(self, result: BacktestResult) -> str:
        """Generate a comprehensive performance analysis report."""
        analysis = self.analyze_result(result)
        
        lines = [
            "=" * 80,
            "COMPREHENSIVE PERFORMANCE ANALYSIS REPORT",
            "=" * 80,
            "",
            "EXECUTIVE SUMMARY",
            "-" * 40
        ]
        
        # Basic metrics
        basic = analysis['basic_metrics']
        lines.extend([
            f"Period: {basic['start_date']} to {basic['end_date']} ({basic['duration_days']} days)",
            f"Initial Capital: ${basic['initial_balance']:,.2f}",
            f"Final Value: ${basic['final_balance']:,.2f}",
            f"Total Return: {basic['total_return']:.2%}",
            f"Annualized Return: {basic['annual_return']:.2%}",
            f"Total Trades: {basic['total_trades']}",
            f"Win Rate: {basic['win_rate']:.2%}",
            ""
        ])
        
        # Risk metrics
        risk = analysis['risk_metrics']
        lines.extend([
            "RISK ANALYSIS",
            "-" * 40,
            f"Volatility (Annual): {risk.volatility:.2%}",
            f"Maximum Drawdown: {risk.max_drawdown:.2%}",
            f"Value at Risk (95%): {risk.var_95:.2%}",
            f"Conditional VaR (95%): {risk.cvar_95:.2%}",
            f"Ulcer Index: {risk.ulcer_index:.2f}",
            f"Pain Index: {risk.pain_index:.2f}",
            ""
        ])
        
        # Ratio metrics
        ratios = analysis['ratio_metrics']
        lines.extend([
            "RISK-ADJUSTED RETURNS",
            "-" * 40,
            f"Sharpe Ratio: {ratios.sharpe_ratio:.2f}",
            f"Sortino Ratio: {ratios.sortino_ratio:.2f}",
            f"Calmar Ratio: {ratios.calmar_ratio:.2f}",
            f"Burke Ratio: {ratios.burke_ratio:.2f}",
            ""
        ])
        
        # Trade analysis
        trades = analysis['trade_analysis']
        if trades:
            lines.extend([
                "TRADE ANALYSIS",
                "-" * 40,
                f"Average Trade: ${trades['avg_trade']:.2f}",
                f"Average Win: ${trades['avg_win']:.2f}",
                f"Average Loss: ${trades['avg_loss']:.2f}",
                f"Largest Win: ${trades['largest_win']:.2f}",
                f"Largest Loss: ${trades['largest_loss']:.2f}",
                f"Profit Factor: {trades['profit_factor']:.2f}",
                ""
            ])
        
        # Benchmark comparison
        if 'benchmark_comparison' in analysis:
            benchmark = analysis['benchmark_comparison']
            lines.extend([
                "BENCHMARK COMPARISON",
                "-" * 40,
                f"Beta: {benchmark['beta']:.2f}",
                f"Alpha (Annual): {benchmark['jensen_alpha']:.2%}",
                f"Information Ratio: {benchmark['information_ratio']:.2f}",
                f"Correlation: {benchmark['correlation']:.2f}",
                f"Tracking Error: {benchmark['tracking_error']:.2%}",
                ""
            ])
        
        lines.append("=" * 80)
        
        return "\n".join(lines)