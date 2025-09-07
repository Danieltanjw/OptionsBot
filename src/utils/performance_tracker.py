#!/usr/bin/env python3
"""
Performance Tracker

This module provides comprehensive performance tracking and analytics for the options trading bot.
It monitors trading performance, calculates key metrics, and provides detailed reporting.

Features:
- Real-time performance monitoring
- Key performance indicators (KPIs)
- Risk-adjusted returns
- Drawdown analysis
- Trade analytics
- Performance reporting
"""

import logging
import math
import statistics
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json

logger = logging.getLogger(__name__)

class PerformancePeriod(Enum):
    """Performance calculation periods"""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    ALL_TIME = "all_time"

@dataclass
class TradeMetrics:
    """Individual trade metrics"""
    trade_id: str
    symbol: str
    direction: str
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    position_size: float
    pnl: Optional[float]
    pnl_percentage: Optional[float]
    duration: Optional[timedelta]
    is_winner: Optional[bool]
    confidence: float
    signal_strength: str
    risk_reward_ratio: Optional[float]
    max_favorable_excursion: Optional[float]  # MFE
    max_adverse_excursion: Optional[float]    # MAE

@dataclass
class PerformanceMetrics:
    """Performance metrics for a period"""
    period: PerformancePeriod
    start_date: datetime
    end_date: datetime
    
    # Basic metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    
    # P&L metrics
    total_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    net_profit: float = 0.0
    profit_factor: float = 0.0
    
    # Average metrics
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_trade: float = 0.0
    avg_win_rate: float = 0.0
    
    # Risk metrics
    max_drawdown: float = 0.0
    max_drawdown_duration: Optional[timedelta] = None
    current_drawdown: float = 0.0
    recovery_factor: float = 0.0
    
    # Risk-adjusted returns
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    
    # Consistency metrics
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    
    # Timing metrics
    avg_trade_duration: Optional[timedelta] = None
    avg_time_in_market: float = 0.0
    
    # Return metrics
    total_return: float = 0.0
    annualized_return: float = 0.0
    monthly_return: float = 0.0
    daily_return: float = 0.0
    
    # Volatility metrics
    return_volatility: float = 0.0
    downside_volatility: float = 0.0
    
    # Additional metrics
    expectancy: float = 0.0
    kelly_percentage: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0

@dataclass
class DrawdownPeriod:
    """Drawdown period information"""
    start_date: datetime
    end_date: Optional[datetime]
    peak_value: float
    trough_value: float
    drawdown_amount: float
    drawdown_percentage: float
    duration: Optional[timedelta]
    recovery_date: Optional[datetime]
    recovery_duration: Optional[timedelta]
    is_recovered: bool = False

class PerformanceTracker:
    """Comprehensive performance tracking system"""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.peak_balance = initial_balance
        
        # Trade tracking
        self.trades: List[TradeMetrics] = []
        self.active_trades: Dict[str, TradeMetrics] = {}
        
        # Balance history
        self.balance_history: List[Tuple[datetime, float]] = [(datetime.now(), initial_balance)]
        self.daily_returns: List[Tuple[datetime, float]] = []
        
        # Drawdown tracking
        self.drawdown_periods: List[DrawdownPeriod] = []
        self.current_drawdown_period: Optional[DrawdownPeriod] = None
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        
        # Performance cache
        self.performance_cache: Dict[str, PerformanceMetrics] = {}
        self.cache_timestamp = datetime.now()
        self.cache_duration = timedelta(minutes=5)  # Cache for 5 minutes
        
        # Statistics
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.max_consecutive_wins = 0
        self.max_consecutive_losses = 0
        
        logger.info(f"Performance Tracker initialized with balance: {initial_balance}")
    
    def add_trade(
        self,
        trade_id: str,
        symbol: str,
        direction: str,
        entry_time: datetime,
        entry_price: float,
        position_size: float,
        confidence: float = 0.5,
        signal_strength: str = "MEDIUM"
    ):
        """Add a new trade to tracking"""
        trade = TradeMetrics(
            trade_id=trade_id,
            symbol=symbol,
            direction=direction,
            entry_time=entry_time,
            exit_time=None,
            entry_price=entry_price,
            exit_price=None,
            position_size=position_size,
            pnl=None,
            pnl_percentage=None,
            duration=None,
            is_winner=None,
            confidence=confidence,
            signal_strength=signal_strength,
            risk_reward_ratio=None,
            max_favorable_excursion=None,
            max_adverse_excursion=None
        )
        
        self.active_trades[trade_id] = trade
        logger.info(f"Trade added to tracking: {trade_id}")
    
    def close_trade(
        self,
        trade_id: str,
        exit_time: datetime,
        exit_price: float,
        pnl: float
    ):
        """Close a trade and update metrics"""
        if trade_id not in self.active_trades:
            logger.error(f"Trade not found in active trades: {trade_id}")
            return
        
        trade = self.active_trades[trade_id]
        
        # Update trade metrics
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.pnl = pnl
        trade.pnl_percentage = (pnl / trade.position_size) * 100 if trade.position_size > 0 else 0
        trade.duration = exit_time - trade.entry_time
        trade.is_winner = pnl > 0
        
        # Calculate risk-reward ratio
        if trade.exit_price and trade.entry_price:
            price_change = abs(trade.exit_price - trade.entry_price)
            if price_change > 0:
                trade.risk_reward_ratio = abs(pnl) / trade.position_size
        
        # Move to completed trades
        self.trades.append(trade)
        del self.active_trades[trade_id]
        
        # Update balance
        self.current_balance += pnl
        self.balance_history.append((exit_time, self.current_balance))
        
        # Update consecutive wins/losses
        if pnl > 0:
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            self.max_consecutive_wins = max(self.max_consecutive_wins, self.consecutive_wins)
        else:
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            self.max_consecutive_losses = max(self.max_consecutive_losses, self.consecutive_losses)
        
        # Update drawdown
        self._update_drawdown()
        
        # Clear performance cache
        self._clear_cache()
        
        logger.info(f"Trade closed: {trade_id} - P&L: {pnl:.2f}")
    
    def _update_drawdown(self):
        """Update drawdown calculations"""
        # Update peak balance
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance
            
            # End current drawdown period if recovering
            if self.current_drawdown_period and not self.current_drawdown_period.is_recovered:
                self.current_drawdown_period.end_date = datetime.now()
                self.current_drawdown_period.recovery_date = datetime.now()
                self.current_drawdown_period.recovery_duration = (
                    self.current_drawdown_period.recovery_date - self.current_drawdown_period.start_date
                )
                self.current_drawdown_period.is_recovered = True
                self.current_drawdown_period = None
        
        # Calculate current drawdown
        self.current_drawdown = (self.peak_balance - self.current_balance) / self.peak_balance
        self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
        
        # Start new drawdown period if needed
        if self.current_drawdown > 0 and not self.current_drawdown_period:
            self.current_drawdown_period = DrawdownPeriod(
                start_date=datetime.now(),
                end_date=None,
                peak_value=self.peak_balance,
                trough_value=self.current_balance,
                drawdown_amount=self.peak_balance - self.current_balance,
                drawdown_percentage=self.current_drawdown,
                duration=None,
                recovery_date=None,
                recovery_duration=None
            )
            self.drawdown_periods.append(self.current_drawdown_period)
        
        # Update current drawdown period
        elif self.current_drawdown_period and not self.current_drawdown_period.is_recovered:
            self.current_drawdown_period.trough_value = min(
                self.current_drawdown_period.trough_value, self.current_balance
            )
            self.current_drawdown_period.drawdown_amount = (
                self.current_drawdown_period.peak_value - self.current_drawdown_period.trough_value
            )
            self.current_drawdown_period.drawdown_percentage = (
                self.current_drawdown_period.drawdown_amount / self.current_drawdown_period.peak_value
            )
            self.current_drawdown_period.duration = (
                datetime.now() - self.current_drawdown_period.start_date
            )
    
    def _clear_cache(self):
        """Clear performance metrics cache"""
        self.performance_cache.clear()
        self.cache_timestamp = datetime.now()
    
    def get_performance_metrics(self, period: PerformancePeriod = PerformancePeriod.ALL_TIME) -> PerformanceMetrics:
        """Get performance metrics for specified period"""
        cache_key = f"{period.value}_{self.cache_timestamp.isoformat()}"
        
        # Check cache
        if (cache_key in self.performance_cache and 
            datetime.now() - self.cache_timestamp < self.cache_duration):
            return self.performance_cache[cache_key]
        
        # Calculate metrics
        metrics = self._calculate_performance_metrics(period)
        
        # Cache results
        self.performance_cache[cache_key] = metrics
        
        return metrics
    
    def _calculate_performance_metrics(self, period: PerformancePeriod) -> PerformanceMetrics:
        """Calculate performance metrics for specified period"""
        # Get trades for period
        trades = self._get_trades_for_period(period)
        
        if not trades:
            return PerformanceMetrics(
                period=period,
                start_date=datetime.now(),
                end_date=datetime.now()
            )
        
        # Basic calculations
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.is_winner)
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # P&L calculations
        total_pnl = sum(t.pnl for t in trades if t.pnl is not None)
        gross_profit = sum(t.pnl for t in trades if t.pnl and t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in trades if t.pnl and t.pnl < 0))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')
        
        # Average calculations
        avg_win = (gross_profit / winning_trades) if winning_trades > 0 else 0
        avg_loss = (gross_loss / losing_trades) if losing_trades > 0 else 0
        avg_trade = total_pnl / total_trades if total_trades > 0 else 0
        
        # Duration calculations
        durations = [t.duration for t in trades if t.duration]
        avg_trade_duration = statistics.mean(durations) if durations else None
        
        # Return calculations
        start_balance = self._get_balance_at_period_start(period)
        total_return = ((self.current_balance - start_balance) / start_balance * 100) if start_balance > 0 else 0
        
        # Calculate period-specific returns
        period_days = self._get_period_days(period)
        annualized_return = self._annualize_return(total_return, period_days)
        
        # Risk calculations
        returns = self._get_returns_for_period(period)
        return_volatility = statistics.stdev(returns) if len(returns) > 1 else 0
        downside_returns = [r for r in returns if r < 0]
        downside_volatility = statistics.stdev(downside_returns) if len(downside_returns) > 1 else 0
        
        # Risk-adjusted metrics
        sharpe_ratio = self._calculate_sharpe_ratio(returns, return_volatility)
        sortino_ratio = self._calculate_sortino_ratio(returns, downside_volatility)
        calmar_ratio = (annualized_return / (self.max_drawdown * 100)) if self.max_drawdown > 0 else 0
        
        # Additional metrics
        expectancy = (win_rate / 100 * avg_win) - ((100 - win_rate) / 100 * avg_loss)
        kelly_percentage = self._calculate_kelly_percentage(win_rate / 100, avg_win, avg_loss)
        
        # VaR calculations
        var_95 = self._calculate_var(returns, 0.95)
        var_99 = self._calculate_var(returns, 0.99)
        
        return PerformanceMetrics(
            period=period,
            start_date=trades[0].entry_time if trades else datetime.now(),
            end_date=trades[-1].exit_time if trades and trades[-1].exit_time else datetime.now(),
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            total_pnl=total_pnl,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            net_profit=total_pnl,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            avg_trade=avg_trade,
            max_drawdown=self.max_drawdown * 100,
            current_drawdown=self.current_drawdown * 100,
            recovery_factor=total_pnl / (self.max_drawdown * self.initial_balance) if self.max_drawdown > 0 else 0,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            consecutive_wins=self.consecutive_wins,
            consecutive_losses=self.consecutive_losses,
            max_consecutive_wins=self.max_consecutive_wins,
            max_consecutive_losses=self.max_consecutive_losses,
            avg_trade_duration=avg_trade_duration,
            total_return=total_return,
            annualized_return=annualized_return,
            return_volatility=return_volatility * 100,
            downside_volatility=downside_volatility * 100,
            expectancy=expectancy,
            kelly_percentage=kelly_percentage,
            var_95=var_95,
            var_99=var_99
        )
    
    def _get_trades_for_period(self, period: PerformancePeriod) -> List[TradeMetrics]:
        """Get trades for specified period"""
        if period == PerformancePeriod.ALL_TIME:
            return self.trades
        
        now = datetime.now()
        
        if period == PerformancePeriod.DAILY:
            start_date = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif period == PerformancePeriod.WEEKLY:
            start_date = now - timedelta(days=now.weekday())
            start_date = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
        elif period == PerformancePeriod.MONTHLY:
            start_date = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        elif period == PerformancePeriod.QUARTERLY:
            quarter_start_month = ((now.month - 1) // 3) * 3 + 1
            start_date = now.replace(month=quarter_start_month, day=1, hour=0, minute=0, second=0, microsecond=0)
        elif period == PerformancePeriod.YEARLY:
            start_date = now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        else:
            return self.trades
        
        return [t for t in self.trades if t.exit_time and t.exit_time >= start_date]
    
    def _get_balance_at_period_start(self, period: PerformancePeriod) -> float:
        """Get balance at the start of the period"""
        if period == PerformancePeriod.ALL_TIME:
            return self.initial_balance
        
        # Find balance at period start from balance history
        # For simplicity, return initial balance
        return self.initial_balance
    
    def _get_period_days(self, period: PerformancePeriod) -> int:
        """Get number of days in period"""
        if period == PerformancePeriod.DAILY:
            return 1
        elif period == PerformancePeriod.WEEKLY:
            return 7
        elif period == PerformancePeriod.MONTHLY:
            return 30
        elif period == PerformancePeriod.QUARTERLY:
            return 90
        elif period == PerformancePeriod.YEARLY:
            return 365
        else:
            # Calculate actual days for all-time
            if self.trades:
                first_trade = min(self.trades, key=lambda t: t.entry_time)
                return (datetime.now() - first_trade.entry_time).days
            return 1
    
    def _annualize_return(self, total_return: float, period_days: int) -> float:
        """Annualize return based on period"""
        if period_days <= 0:
            return 0
        
        return total_return * (365 / period_days)
    
    def _get_returns_for_period(self, period: PerformancePeriod) -> List[float]:
        """Get returns for specified period"""
        trades = self._get_trades_for_period(period)
        return [t.pnl_percentage / 100 for t in trades if t.pnl_percentage is not None]
    
    def _calculate_sharpe_ratio(self, returns: List[float], volatility: float, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio"""
        if not returns or volatility == 0:
            return 0
        
        avg_return = statistics.mean(returns)
        daily_risk_free = risk_free_rate / 365
        excess_return = avg_return - daily_risk_free
        
        return (excess_return / volatility) * math.sqrt(365) if volatility > 0 else 0
    
    def _calculate_sortino_ratio(self, returns: List[float], downside_volatility: float, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio"""
        if not returns or downside_volatility == 0:
            return 0
        
        avg_return = statistics.mean(returns)
        daily_risk_free = risk_free_rate / 365
        excess_return = avg_return - daily_risk_free
        
        return (excess_return / downside_volatility) * math.sqrt(365) if downside_volatility > 0 else 0
    
    def _calculate_kelly_percentage(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly percentage"""
        if avg_loss == 0:
            return 0
        
        b = avg_win / avg_loss  # Ratio of win to loss
        p = win_rate  # Probability of winning
        q = 1 - win_rate  # Probability of losing
        
        kelly = (b * p - q) / b
        return max(0, min(kelly * 100, 100))  # Clamp between 0 and 100
    
    def _calculate_var(self, returns: List[float], confidence_level: float) -> float:
        """Calculate Value at Risk"""
        if len(returns) < 10:
            return 0
        
        sorted_returns = sorted(returns)
        index = int((1 - confidence_level) * len(sorted_returns))
        var_return = sorted_returns[index] if index < len(sorted_returns) else sorted_returns[-1]
        
        return abs(var_return * self.current_balance)
    
    def get_trade_analysis(self) -> Dict[str, Any]:
        """Get detailed trade analysis"""
        if not self.trades:
            return {}
        
        # Symbol analysis
        symbol_stats = {}
        for trade in self.trades:
            if trade.symbol not in symbol_stats:
                symbol_stats[trade.symbol] = {'trades': 0, 'wins': 0, 'pnl': 0}
            
            symbol_stats[trade.symbol]['trades'] += 1
            if trade.is_winner:
                symbol_stats[trade.symbol]['wins'] += 1
            if trade.pnl:
                symbol_stats[trade.symbol]['pnl'] += trade.pnl
        
        # Direction analysis
        direction_stats = {'BUY': {'trades': 0, 'wins': 0, 'pnl': 0}, 'SELL': {'trades': 0, 'wins': 0, 'pnl': 0}}
        for trade in self.trades:
            direction = trade.direction
            if direction in direction_stats:
                direction_stats[direction]['trades'] += 1
                if trade.is_winner:
                    direction_stats[direction]['wins'] += 1
                if trade.pnl:
                    direction_stats[direction]['pnl'] += trade.pnl
        
        # Time analysis
        hourly_stats = {}
        for trade in self.trades:
            hour = trade.entry_time.hour
            if hour not in hourly_stats:
                hourly_stats[hour] = {'trades': 0, 'wins': 0, 'pnl': 0}
            
            hourly_stats[hour]['trades'] += 1
            if trade.is_winner:
                hourly_stats[hour]['wins'] += 1
            if trade.pnl:
                hourly_stats[hour]['pnl'] += trade.pnl
        
        return {
            'symbol_analysis': symbol_stats,
            'direction_analysis': direction_stats,
            'hourly_analysis': hourly_stats,
            'best_trade': max(self.trades, key=lambda t: t.pnl or 0),
            'worst_trade': min(self.trades, key=lambda t: t.pnl or 0),
            'longest_trade': max(self.trades, key=lambda t: t.duration or timedelta(0)),
            'shortest_trade': min(self.trades, key=lambda t: t.duration or timedelta(days=365))
        }
    
    def get_drawdown_analysis(self) -> Dict[str, Any]:
        """Get detailed drawdown analysis"""
        if not self.drawdown_periods:
            return {}
        
        completed_drawdowns = [dd for dd in self.drawdown_periods if dd.is_recovered]
        
        if not completed_drawdowns:
            return {'current_drawdown': self.current_drawdown * 100}
        
        avg_drawdown = statistics.mean([dd.drawdown_percentage for dd in completed_drawdowns])
        max_drawdown_period = max(completed_drawdowns, key=lambda dd: dd.drawdown_percentage)
        avg_recovery_time = statistics.mean([
            dd.recovery_duration.total_seconds() / 86400  # Convert to days
            for dd in completed_drawdowns if dd.recovery_duration
        ])
        
        return {
            'total_drawdown_periods': len(self.drawdown_periods),
            'completed_drawdowns': len(completed_drawdowns),
            'average_drawdown': avg_drawdown * 100,
            'max_drawdown': self.max_drawdown * 100,
            'current_drawdown': self.current_drawdown * 100,
            'max_drawdown_period': {
                'start_date': max_drawdown_period.start_date.isoformat(),
                'drawdown_percentage': max_drawdown_period.drawdown_percentage * 100,
                'duration_days': max_drawdown_period.duration.total_seconds() / 86400 if max_drawdown_period.duration else 0
            },
            'average_recovery_time_days': avg_recovery_time
        }
    
    def export_performance_report(self) -> Dict[str, Any]:
        """Export comprehensive performance report"""
        all_time_metrics = self.get_performance_metrics(PerformancePeriod.ALL_TIME)
        monthly_metrics = self.get_performance_metrics(PerformancePeriod.MONTHLY)
        weekly_metrics = self.get_performance_metrics(PerformancePeriod.WEEKLY)
        daily_metrics = self.get_performance_metrics(PerformancePeriod.DAILY)
        
        return {
            'timestamp': datetime.now().isoformat(),
            'account_summary': {
                'initial_balance': self.initial_balance,
                'current_balance': self.current_balance,
                'peak_balance': self.peak_balance,
                'total_return': ((self.current_balance - self.initial_balance) / self.initial_balance * 100),
                'total_trades': len(self.trades),
                'active_trades': len(self.active_trades)
            },
            'performance_metrics': {
                'all_time': all_time_metrics.__dict__,
                'monthly': monthly_metrics.__dict__,
                'weekly': weekly_metrics.__dict__,
                'daily': daily_metrics.__dict__
            },
            'trade_analysis': self.get_trade_analysis(),
            'drawdown_analysis': self.get_drawdown_analysis(),
            'recent_trades': [trade.__dict__ for trade in self.trades[-10:]],  # Last 10 trades
            'balance_history': [(dt.isoformat(), balance) for dt, balance in self.balance_history[-100:]]  # Last 100 balance updates
        }
    
    def reset_performance(self, new_initial_balance: Optional[float] = None):
        """Reset performance tracking"""
        if new_initial_balance:
            self.initial_balance = new_initial_balance
            self.current_balance = new_initial_balance
            self.peak_balance = new_initial_balance
        
        self.trades.clear()
        self.active_trades.clear()
        self.balance_history = [(datetime.now(), self.current_balance)]
        self.daily_returns.clear()
        self.drawdown_periods.clear()
        self.current_drawdown_period = None
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.max_consecutive_wins = 0
        self.max_consecutive_losses = 0
        self._clear_cache()
        
        logger.info("Performance tracking reset")