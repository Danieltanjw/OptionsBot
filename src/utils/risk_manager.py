#!/usr/bin/env python3
"""
Risk Manager

This module provides comprehensive risk management functionality for the options trading bot.
It handles position sizing, risk controls, drawdown management, and money management rules.

Features:
- Dynamic position sizing
- Risk-per-trade controls
- Maximum drawdown protection
- Portfolio risk management
- Kelly criterion implementation
- Volatility-based sizing
"""

import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import statistics

logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    """Risk level enumeration"""
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"

class PositionSizingMethod(Enum):
    """Position sizing methods"""
    FIXED = "fixed"
    PERCENTAGE = "percentage"
    KELLY = "kelly"
    VOLATILITY = "volatility"
    ATR = "atr"
    CONFIDENCE = "confidence"

@dataclass
class RiskParameters:
    """Risk management parameters"""
    # Basic risk limits
    max_risk_per_trade: float = 100.0  # Maximum amount per trade
    max_daily_risk: float = 500.0      # Maximum daily risk
    max_weekly_risk: float = 2000.0    # Maximum weekly risk
    max_monthly_risk: float = 5000.0   # Maximum monthly risk
    
    # Portfolio limits
    max_portfolio_risk: float = 0.02   # 2% of portfolio per trade
    max_daily_portfolio_risk: float = 0.1  # 10% of portfolio per day
    max_drawdown: float = 0.2          # 20% maximum drawdown
    
    # Position limits
    max_positions: int = 5             # Maximum concurrent positions
    max_positions_per_symbol: int = 2  # Maximum positions per symbol
    position_size_limit: float = 1000.0  # Maximum position size
    
    # Risk-reward ratios
    min_risk_reward_ratio: float = 1.5  # Minimum risk-reward ratio
    target_win_rate: float = 0.6       # Target win rate for Kelly
    
    # Volatility parameters
    volatility_lookback: int = 20      # Days for volatility calculation
    volatility_multiplier: float = 2.0 # Volatility sizing multiplier
    
    # Kelly criterion parameters
    kelly_fraction: float = 0.25       # Fraction of Kelly to use
    kelly_lookback: int = 50           # Trades for Kelly calculation
    
    # Emergency stops
    emergency_stop_drawdown: float = 0.15  # Emergency stop at 15% drawdown
    daily_loss_limit: float = 0.05     # Stop trading at 5% daily loss
    consecutive_loss_limit: int = 5     # Stop after 5 consecutive losses

@dataclass
class TradeRisk:
    """Individual trade risk assessment"""
    symbol: str
    direction: str
    entry_price: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    position_size: float
    risk_amount: float
    reward_amount: float
    risk_reward_ratio: float
    risk_percentage: float
    confidence: float
    volatility: float
    risk_level: RiskLevel

@dataclass
class PortfolioRisk:
    """Portfolio risk metrics"""
    total_exposure: float
    daily_risk: float
    weekly_risk: float
    monthly_risk: float
    current_drawdown: float
    max_drawdown: float
    var_95: float  # Value at Risk 95%
    var_99: float  # Value at Risk 99%
    sharpe_ratio: float
    sortino_ratio: float
    active_positions: int
    risk_utilization: float  # Percentage of risk budget used

class RiskManager:
    """Comprehensive risk management system"""
    
    def __init__(self, parameters: Optional[RiskParameters] = None):
        self.parameters = parameters or RiskParameters()
        
        # Portfolio tracking
        self.initial_balance = 0.0
        self.current_balance = 0.0
        self.peak_balance = 0.0
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0
        
        # Position tracking
        self.active_positions: Dict[str, float] = {}  # position_id -> risk_amount
        self.daily_risk_used = 0.0
        self.weekly_risk_used = 0.0
        self.monthly_risk_used = 0.0
        
        # Performance tracking
        self.trade_history: List[Dict[str, Any]] = []
        self.daily_pnl: List[float] = []
        self.returns: List[float] = []
        
        # Risk state
        self.is_emergency_stop = False
        self.consecutive_losses = 0
        self.last_reset_date = datetime.now().date()
        
        # Volatility tracking
        self.price_history: Dict[str, List[float]] = {}
        self.volatility_cache: Dict[str, float] = {}
        
        logger.info("Risk Manager initialized")
    
    def update_parameters(self, parameters: RiskParameters):
        """Update risk parameters"""
        self.parameters = parameters
        logger.info("Risk parameters updated")
    
    def update_balance(self, balance: float):
        """Update current balance and calculate drawdown"""
        if self.initial_balance == 0:
            self.initial_balance = balance
            self.peak_balance = balance
        
        self.current_balance = balance
        
        # Update peak balance
        if balance > self.peak_balance:
            self.peak_balance = balance
        
        # Calculate drawdown
        self.current_drawdown = (self.peak_balance - balance) / self.peak_balance
        self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
        
        # Check emergency stop conditions
        self._check_emergency_conditions()
        
        # Reset daily/weekly/monthly counters if needed
        self._check_period_reset()
    
    def _check_emergency_conditions(self):
        """Check for emergency stop conditions"""
        # Check maximum drawdown
        if self.current_drawdown >= self.parameters.emergency_stop_drawdown:
            self.is_emergency_stop = True
            logger.critical(f"Emergency stop triggered: Drawdown {self.current_drawdown:.2%}")
        
        # Check daily loss limit
        daily_loss_pct = self.daily_risk_used / self.current_balance
        if daily_loss_pct >= self.parameters.daily_loss_limit:
            self.is_emergency_stop = True
            logger.critical(f"Emergency stop triggered: Daily loss {daily_loss_pct:.2%}")
        
        # Check consecutive losses
        if self.consecutive_losses >= self.parameters.consecutive_loss_limit:
            self.is_emergency_stop = True
            logger.critical(f"Emergency stop triggered: {self.consecutive_losses} consecutive losses")
    
    def _check_period_reset(self):
        """Check if daily/weekly/monthly counters need reset"""
        current_date = datetime.now().date()
        
        # Daily reset
        if current_date != self.last_reset_date:
            self.daily_risk_used = 0.0
            self.last_reset_date = current_date
        
        # Weekly reset (Monday)
        if current_date.weekday() == 0:  # Monday
            self.weekly_risk_used = 0.0
        
        # Monthly reset
        if current_date.day == 1:
            self.monthly_risk_used = 0.0
    
    def calculate_position_size(
        self, 
        symbol: str, 
        entry_price: float, 
        stop_loss: Optional[float] = None,
        confidence: float = 0.5,
        method: PositionSizingMethod = PositionSizingMethod.PERCENTAGE
    ) -> float:
        """Calculate optimal position size"""
        try:
            if self.is_emergency_stop:
                logger.warning("Emergency stop active - no new positions")
                return 0.0
            
            if method == PositionSizingMethod.FIXED:
                return self._calculate_fixed_size()
            
            elif method == PositionSizingMethod.PERCENTAGE:
                return self._calculate_percentage_size()
            
            elif method == PositionSizingMethod.KELLY:
                return self._calculate_kelly_size(confidence)
            
            elif method == PositionSizingMethod.VOLATILITY:
                return self._calculate_volatility_size(symbol, entry_price)
            
            elif method == PositionSizingMethod.CONFIDENCE:
                return self._calculate_confidence_size(confidence)
            
            else:
                return self._calculate_percentage_size()
                
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0.0
    
    def _calculate_fixed_size(self) -> float:
        """Calculate fixed position size"""
        return min(self.parameters.max_risk_per_trade, self.parameters.position_size_limit)
    
    def _calculate_percentage_size(self) -> float:
        """Calculate percentage-based position size"""
        size = self.current_balance * self.parameters.max_portfolio_risk
        return min(size, self.parameters.position_size_limit)
    
    def _calculate_kelly_size(self, confidence: float) -> float:
        """Calculate Kelly criterion position size"""
        if len(self.trade_history) < self.parameters.kelly_lookback:
            return self._calculate_percentage_size()
        
        # Get recent trades
        recent_trades = self.trade_history[-self.parameters.kelly_lookback:]
        
        # Calculate win rate and average win/loss
        wins = [t for t in recent_trades if t['pnl'] > 0]
        losses = [t for t in recent_trades if t['pnl'] < 0]
        
        if not wins or not losses:
            return self._calculate_percentage_size()
        
        win_rate = len(wins) / len(recent_trades)
        avg_win = statistics.mean([t['pnl'] for t in wins])
        avg_loss = abs(statistics.mean([t['pnl'] for t in losses]))
        
        # Kelly formula: f = (bp - q) / b
        # where b = avg_win/avg_loss, p = win_rate, q = 1-win_rate
        if avg_loss == 0:
            return self._calculate_percentage_size()
        
        b = avg_win / avg_loss
        p = win_rate
        q = 1 - win_rate
        
        kelly_fraction = (b * p - q) / b
        kelly_fraction = max(0, min(kelly_fraction, 1))  # Clamp between 0 and 1
        
        # Apply Kelly fraction and confidence adjustment
        adjusted_kelly = kelly_fraction * self.parameters.kelly_fraction * confidence
        
        size = self.current_balance * adjusted_kelly
        return min(size, self.parameters.position_size_limit)
    
    def _calculate_volatility_size(self, symbol: str, entry_price: float) -> float:
        """Calculate volatility-based position size"""
        volatility = self._get_volatility(symbol)
        
        if volatility == 0:
            return self._calculate_percentage_size()
        
        # Inverse volatility sizing
        base_size = self.current_balance * self.parameters.max_portfolio_risk
        volatility_adjustment = 1 / (1 + volatility * self.parameters.volatility_multiplier)
        
        size = base_size * volatility_adjustment
        return min(size, self.parameters.position_size_limit)
    
    def _calculate_confidence_size(self, confidence: float) -> float:
        """Calculate confidence-based position size"""
        base_size = self.current_balance * self.parameters.max_portfolio_risk
        confidence_adjustment = confidence ** 2  # Square for more conservative scaling
        
        size = base_size * confidence_adjustment
        return min(size, self.parameters.position_size_limit)
    
    def _get_volatility(self, symbol: str) -> float:
        """Get volatility for symbol"""
        if symbol in self.volatility_cache:
            return self.volatility_cache[symbol]
        
        if symbol not in self.price_history or len(self.price_history[symbol]) < 2:
            return 0.1  # Default volatility
        
        prices = self.price_history[symbol][-self.parameters.volatility_lookback:]
        
        if len(prices) < 2:
            return 0.1
        
        # Calculate returns
        returns = [(prices[i] / prices[i-1] - 1) for i in range(1, len(prices))]
        
        if not returns:
            return 0.1
        
        # Calculate volatility (standard deviation of returns)
        volatility = statistics.stdev(returns) if len(returns) > 1 else 0.1
        
        self.volatility_cache[symbol] = volatility
        return volatility
    
    def update_price_history(self, symbol: str, price: float):
        """Update price history for volatility calculation"""
        if symbol not in self.price_history:
            self.price_history[symbol] = []
        
        self.price_history[symbol].append(price)
        
        # Keep only recent prices
        max_history = self.parameters.volatility_lookback * 2
        if len(self.price_history[symbol]) > max_history:
            self.price_history[symbol] = self.price_history[symbol][-max_history:]
        
        # Clear volatility cache for this symbol
        if symbol in self.volatility_cache:
            del self.volatility_cache[symbol]
    
    def validate_trade(
        self, 
        symbol: str, 
        position_size: float, 
        direction: str = "BUY",
        confidence: float = 0.5
    ) -> Tuple[bool, str]:
        """Validate if trade meets risk criteria"""
        try:
            # Check emergency stop
            if self.is_emergency_stop:
                return False, "Emergency stop active"
            
            # Check position size limits
            if position_size > self.parameters.position_size_limit:
                return False, f"Position size exceeds limit: {position_size}"
            
            if position_size > self.parameters.max_risk_per_trade:
                return False, f"Position size exceeds max risk per trade: {position_size}"
            
            # Check portfolio risk
            portfolio_risk_pct = position_size / self.current_balance
            if portfolio_risk_pct > self.parameters.max_portfolio_risk:
                return False, f"Position exceeds portfolio risk limit: {portfolio_risk_pct:.2%}"
            
            # Check daily risk limits
            if self.daily_risk_used + position_size > self.parameters.max_daily_risk:
                return False, "Daily risk limit exceeded"
            
            daily_portfolio_risk = (self.daily_risk_used + position_size) / self.current_balance
            if daily_portfolio_risk > self.parameters.max_daily_portfolio_risk:
                return False, "Daily portfolio risk limit exceeded"
            
            # Check position limits
            if len(self.active_positions) >= self.parameters.max_positions:
                return False, "Maximum positions limit reached"
            
            # Check positions per symbol
            symbol_positions = sum(1 for pos_id in self.active_positions.keys() 
                                 if pos_id.startswith(symbol))
            if symbol_positions >= self.parameters.max_positions_per_symbol:
                return False, f"Maximum positions per symbol reached: {symbol}"
            
            # Check minimum confidence
            if confidence < 0.3:  # Minimum confidence threshold
                return False, f"Confidence too low: {confidence}"
            
            return True, "Trade validated"
            
        except Exception as e:
            logger.error(f"Error validating trade: {e}")
            return False, f"Validation error: {str(e)}"
    
    def add_position(self, position_id: str, risk_amount: float):
        """Add new position to tracking"""
        self.active_positions[position_id] = risk_amount
        self.daily_risk_used += risk_amount
        self.weekly_risk_used += risk_amount
        self.monthly_risk_used += risk_amount
        
        logger.info(f"Position added: {position_id} - Risk: {risk_amount}")
    
    def remove_position(self, position_id: str, pnl: float = 0.0):
        """Remove position from tracking"""
        if position_id in self.active_positions:
            risk_amount = self.active_positions[position_id]
            del self.active_positions[position_id]
            
            # Update trade history
            trade_record = {
                'position_id': position_id,
                'risk_amount': risk_amount,
                'pnl': pnl,
                'timestamp': datetime.now(),
                'is_win': pnl > 0
            }
            self.trade_history.append(trade_record)
            
            # Update consecutive losses
            if pnl <= 0:
                self.consecutive_losses += 1
            else:
                self.consecutive_losses = 0
            
            # Update returns
            if risk_amount > 0:
                return_pct = pnl / risk_amount
                self.returns.append(return_pct)
            
            logger.info(f"Position removed: {position_id} - P&L: {pnl}")
    
    def calculate_var(self, confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk"""
        if len(self.returns) < 10:
            return 0.0
        
        sorted_returns = sorted(self.returns)
        index = int((1 - confidence_level) * len(sorted_returns))
        var_return = sorted_returns[index] if index < len(sorted_returns) else sorted_returns[-1]
        
        return abs(var_return * self.current_balance)
    
    def calculate_sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio"""
        if len(self.returns) < 2:
            return 0.0
        
        avg_return = statistics.mean(self.returns)
        return_std = statistics.stdev(self.returns)
        
        if return_std == 0:
            return 0.0
        
        # Annualized Sharpe ratio
        excess_return = avg_return - (risk_free_rate / 252)  # Daily risk-free rate
        sharpe = excess_return / return_std * math.sqrt(252)  # Annualized
        
        return sharpe
    
    def calculate_sortino_ratio(self, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio"""
        if len(self.returns) < 2:
            return 0.0
        
        avg_return = statistics.mean(self.returns)
        negative_returns = [r for r in self.returns if r < 0]
        
        if not negative_returns:
            return float('inf')
        
        downside_std = statistics.stdev(negative_returns)
        
        if downside_std == 0:
            return 0.0
        
        # Annualized Sortino ratio
        excess_return = avg_return - (risk_free_rate / 252)
        sortino = excess_return / downside_std * math.sqrt(252)
        
        return sortino
    
    def get_portfolio_risk(self) -> PortfolioRisk:
        """Get current portfolio risk metrics"""
        total_exposure = sum(self.active_positions.values())
        risk_utilization = total_exposure / self.parameters.max_daily_risk if self.parameters.max_daily_risk > 0 else 0
        
        return PortfolioRisk(
            total_exposure=total_exposure,
            daily_risk=self.daily_risk_used,
            weekly_risk=self.weekly_risk_used,
            monthly_risk=self.monthly_risk_used,
            current_drawdown=self.current_drawdown,
            max_drawdown=self.max_drawdown,
            var_95=self.calculate_var(0.95),
            var_99=self.calculate_var(0.99),
            sharpe_ratio=self.calculate_sharpe_ratio(),
            sortino_ratio=self.calculate_sortino_ratio(),
            active_positions=len(self.active_positions),
            risk_utilization=risk_utilization
        )
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """Get risk management summary"""
        portfolio_risk = self.get_portfolio_risk()
        
        return {
            'emergency_stop': self.is_emergency_stop,
            'current_balance': self.current_balance,
            'current_drawdown': round(self.current_drawdown * 100, 2),
            'max_drawdown': round(self.max_drawdown * 100, 2),
            'daily_risk_used': round(self.daily_risk_used, 2),
            'daily_risk_limit': self.parameters.max_daily_risk,
            'active_positions': len(self.active_positions),
            'max_positions': self.parameters.max_positions,
            'consecutive_losses': self.consecutive_losses,
            'total_trades': len(self.trade_history),
            'win_rate': self._calculate_win_rate(),
            'sharpe_ratio': round(portfolio_risk.sharpe_ratio, 2),
            'sortino_ratio': round(portfolio_risk.sortino_ratio, 2),
            'var_95': round(portfolio_risk.var_95, 2),
            'risk_utilization': round(portfolio_risk.risk_utilization * 100, 2)
        }
    
    def _calculate_win_rate(self) -> float:
        """Calculate current win rate"""
        if not self.trade_history:
            return 0.0
        
        wins = sum(1 for trade in self.trade_history if trade['is_win'])
        return wins / len(self.trade_history) * 100
    
    def reset_emergency_stop(self):
        """Reset emergency stop (manual override)"""
        self.is_emergency_stop = False
        self.consecutive_losses = 0
        logger.warning("Emergency stop manually reset")
    
    def export_risk_report(self) -> Dict[str, Any]:
        """Export comprehensive risk report"""
        return {
            'timestamp': datetime.now().isoformat(),
            'parameters': self.parameters.__dict__,
            'portfolio_risk': self.get_portfolio_risk().__dict__,
            'risk_summary': self.get_risk_summary(),
            'trade_history': self.trade_history[-50:],  # Last 50 trades
            'active_positions': dict(self.active_positions),
            'performance_metrics': {
                'total_return': (self.current_balance - self.initial_balance) / self.initial_balance if self.initial_balance > 0 else 0,
                'max_drawdown': self.max_drawdown,
                'sharpe_ratio': self.calculate_sharpe_ratio(),
                'sortino_ratio': self.calculate_sortino_ratio(),
                'var_95': self.calculate_var(0.95),
                'var_99': self.calculate_var(0.99)
            }
        }