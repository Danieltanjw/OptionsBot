"""Backtesting engine for strategy simulation and validation.

This module provides the core backtesting functionality for testing trading
strategies against historical data with realistic market conditions.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

from ..signals.signal_generator import TradingSignal, SignalStrength
from ..utils.risk_manager import RiskManager, RiskParameters
from ..utils.performance_tracker import PerformanceTracker, TradeMetrics

logger = logging.getLogger(__name__)

class OrderType(Enum):
    """Order types for backtesting."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"

class OrderStatus(Enum):
    """Order status enumeration."""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"

class PositionSide(Enum):
    """Position side enumeration."""
    LONG = "long"
    SHORT = "short"

@dataclass
class BacktestConfig:
    """Configuration for backtesting parameters."""
    initial_balance: float = 10000.0
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005   # 0.05%
    max_positions: int = 10
    position_size_method: str = "fixed_percent"  # fixed_percent, fixed_amount, risk_based
    position_size: float = 0.02  # 2% of balance or fixed amount
    stop_loss: Optional[float] = 0.02  # 2%
    take_profit: Optional[float] = 0.04  # 4%
    risk_free_rate: float = 0.02  # 2% annual
    enable_short_selling: bool = False
    margin_requirement: float = 1.0  # 100% margin
    interest_rate: float = 0.05  # 5% annual for borrowed funds
    
@dataclass
class Order:
    """Represents a trading order."""
    id: str
    symbol: str
    side: PositionSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    stop_price: Optional[float] = None
    timestamp: Optional[datetime] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_price: Optional[float] = None
    filled_quantity: float = 0.0
    commission: float = 0.0
    
@dataclass
class Position:
    """Represents an open position."""
    symbol: str
    side: PositionSide
    quantity: float
    entry_price: float
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    commission_paid: float = 0.0
    
    def update_price(self, price: float):
        """Update current price and unrealized P&L."""
        self.current_price = price
        if self.side == PositionSide.LONG:
            self.unrealized_pnl = (price - self.entry_price) * self.quantity
        else:
            self.unrealized_pnl = (self.entry_price - price) * self.quantity
            
@dataclass
class Trade:
    """Represents a completed trade."""
    symbol: str
    side: PositionSide
    quantity: float
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    pnl: float
    commission: float
    duration: timedelta
    return_pct: float
    
class BacktestEngine:
    """Main backtesting engine for strategy simulation."""
    
    def __init__(self, config: BacktestConfig):
        """Initialize the backtest engine.
        
        Args:
            config: Backtesting configuration
        """
        self.config = config
        self.balance = config.initial_balance
        self.equity = config.initial_balance
        self.positions: Dict[str, Position] = {}
        self.orders: List[Order] = []
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.current_time: Optional[datetime] = None
        self.order_id_counter = 0
        
        # Initialize risk manager
        risk_params = RiskParameters(
            max_position_size=config.position_size,
            max_daily_loss=0.05,  # 5%
            max_drawdown=0.20,    # 20%
            stop_loss_pct=config.stop_loss or 0.02,
            take_profit_pct=config.take_profit or 0.04
        )
        self.risk_manager = RiskManager(risk_params)
        
        # Initialize performance tracker
        self.performance_tracker = PerformanceTracker()
        
        logger.info(f"Backtest engine initialized with balance: ${config.initial_balance:,.2f}")
    
    def run_backtest(self, strategy, data: pd.DataFrame, 
                    start_date: Optional[datetime] = None,
                    end_date: Optional[datetime] = None) -> 'BacktestResult':
        """Run backtest simulation.
        
        Args:
            strategy: Trading strategy to test
            data: Historical market data
            start_date: Optional start date for backtesting
            end_date: Optional end date for backtesting
            
        Returns:
            BacktestResult with performance metrics
        """
        logger.info("Starting backtest simulation")
        
        # Filter data by date range if specified
        if start_date or end_date:
            data = self._filter_data_by_date(data, start_date, end_date)
        
        # Reset state
        self._reset_state()
        
        # Main simulation loop
        for idx, row in data.iterrows():
            self.current_time = idx if isinstance(idx, datetime) else datetime.now()
            
            # Update positions with current prices
            self._update_positions(row)
            
            # Process pending orders
            self._process_orders(row)
            
            # Generate signals from strategy
            signals = self._get_strategy_signals(strategy, data.loc[:idx])
            
            # Process signals and create orders
            for signal in signals:
                self._process_signal(signal, row)
            
            # Update equity and record
            self._update_equity()
            self.equity_curve.append((self.current_time, self.equity))
            
            # Check risk management rules
            self._check_risk_management()
        
        # Close all remaining positions
        self._close_all_positions(data.iloc[-1])
        
        # Generate results
        result = self._generate_results(data)
        
        logger.info(f"Backtest completed. Final balance: ${self.balance:,.2f}")
        return result
    
    def _filter_data_by_date(self, data: pd.DataFrame, 
                           start_date: Optional[datetime],
                           end_date: Optional[datetime]) -> pd.DataFrame:
        """Filter data by date range."""
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]
        return data
    
    def _reset_state(self):
        """Reset engine state for new backtest."""
        self.balance = self.config.initial_balance
        self.equity = self.config.initial_balance
        self.positions.clear()
        self.orders.clear()
        self.trades.clear()
        self.equity_curve.clear()
        self.order_id_counter = 0
        
        # Reset managers
        self.risk_manager.reset()
        self.performance_tracker.reset()
    
    def _update_positions(self, market_data: pd.Series):
        """Update all positions with current market prices."""
        for symbol, position in self.positions.items():
            if symbol in market_data.index or 'close' in market_data.index:
                current_price = market_data.get('close', market_data.get(symbol, position.current_price))
                position.update_price(current_price)
                
                # Check stop loss and take profit
                self._check_position_exits(position, current_price)
    
    def _check_position_exits(self, position: Position, current_price: float):
        """Check if position should be closed due to stop loss or take profit."""
        should_close = False
        
        if position.side == PositionSide.LONG:
            if position.stop_loss and current_price <= position.stop_loss:
                should_close = True
                logger.debug(f"Stop loss triggered for {position.symbol} at {current_price}")
            elif position.take_profit and current_price >= position.take_profit:
                should_close = True
                logger.debug(f"Take profit triggered for {position.symbol} at {current_price}")
        else:  # SHORT
            if position.stop_loss and current_price >= position.stop_loss:
                should_close = True
                logger.debug(f"Stop loss triggered for {position.symbol} at {current_price}")
            elif position.take_profit and current_price <= position.take_profit:
                should_close = True
                logger.debug(f"Take profit triggered for {position.symbol} at {current_price}")
        
        if should_close:
            self._close_position(position.symbol, current_price)
    
    def _process_orders(self, market_data: pd.Series):
        """Process pending orders."""
        filled_orders = []
        
        for order in self.orders:
            if order.status == OrderStatus.PENDING:
                if self._should_fill_order(order, market_data):
                    self._fill_order(order, market_data)
                    filled_orders.append(order)
        
        # Remove filled orders
        self.orders = [o for o in self.orders if o not in filled_orders]
    
    def _should_fill_order(self, order: Order, market_data: pd.Series) -> bool:
        """Determine if order should be filled."""
        current_price = market_data.get('close', 0)
        
        if order.order_type == OrderType.MARKET:
            return True
        elif order.order_type == OrderType.LIMIT:
            if order.side == PositionSide.LONG:
                return current_price <= order.price
            else:
                return current_price >= order.price
        elif order.order_type == OrderType.STOP:
            if order.side == PositionSide.LONG:
                return current_price >= order.stop_price
            else:
                return current_price <= order.stop_price
        
        return False
    
    def _fill_order(self, order: Order, market_data: pd.Series):
        """Fill an order and create/update position."""
        fill_price = self._calculate_fill_price(order, market_data)
        commission = self._calculate_commission(order.quantity, fill_price)
        
        order.status = OrderStatus.FILLED
        order.filled_price = fill_price
        order.filled_quantity = order.quantity
        order.commission = commission
        
        # Update balance
        total_cost = order.quantity * fill_price + commission
        if order.side == PositionSide.LONG:
            self.balance -= total_cost
        else:
            self.balance += total_cost - commission
        
        # Create or update position
        if order.symbol in self.positions:
            self._update_position(order)
        else:
            self._create_position(order)
        
        logger.debug(f"Order filled: {order.symbol} {order.side.value} {order.quantity} @ {fill_price}")
    
    def _calculate_fill_price(self, order: Order, market_data: pd.Series) -> float:
        """Calculate the fill price including slippage."""
        base_price = market_data.get('close', order.price or 0)
        
        # Apply slippage
        if order.side == PositionSide.LONG:
            slippage_factor = 1 + self.config.slippage
        else:
            slippage_factor = 1 - self.config.slippage
        
        return base_price * slippage_factor
    
    def _calculate_commission(self, quantity: float, price: float) -> float:
        """Calculate commission for trade."""
        return quantity * price * self.config.commission
    
    def _create_position(self, order: Order):
        """Create new position from filled order."""
        position = Position(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            entry_price=order.filled_price,
            entry_time=self.current_time,
            current_price=order.filled_price,
            commission_paid=order.commission
        )
        
        # Set stop loss and take profit
        if self.config.stop_loss:
            if order.side == PositionSide.LONG:
                position.stop_loss = order.filled_price * (1 - self.config.stop_loss)
            else:
                position.stop_loss = order.filled_price * (1 + self.config.stop_loss)
        
        if self.config.take_profit:
            if order.side == PositionSide.LONG:
                position.take_profit = order.filled_price * (1 + self.config.take_profit)
            else:
                position.take_profit = order.filled_price * (1 - self.config.take_profit)
        
        self.positions[order.symbol] = position
    
    def _update_position(self, order: Order):
        """Update existing position with new order."""
        position = self.positions[order.symbol]
        
        # Calculate new average price
        total_quantity = position.quantity + order.quantity
        if total_quantity != 0:
            total_cost = (position.quantity * position.entry_price + 
                         order.quantity * order.filled_price)
            position.entry_price = total_cost / total_quantity
            position.quantity = total_quantity
            position.commission_paid += order.commission
        else:
            # Position closed
            del self.positions[order.symbol]
    
    def _get_strategy_signals(self, strategy, data: pd.DataFrame) -> List[TradingSignal]:
        """Get trading signals from strategy."""
        try:
            if hasattr(strategy, 'generate_signals'):
                return strategy.generate_signals(data)
            elif hasattr(strategy, 'get_signal'):
                signal = strategy.get_signal(data)
                return [signal] if signal else []
            else:
                return []
        except Exception as e:
            logger.error(f"Error getting strategy signals: {e}")
            return []
    
    def _process_signal(self, signal: TradingSignal, market_data: pd.Series):
        """Process trading signal and create order if valid."""
        if not self._validate_signal(signal):
            return
        
        # Calculate position size
        position_size = self._calculate_position_size(signal, market_data)
        if position_size <= 0:
            return
        
        # Create order
        order = Order(
            id=self._generate_order_id(),
            symbol=signal.symbol,
            side=PositionSide.LONG if signal.direction > 0 else PositionSide.SHORT,
            order_type=OrderType.MARKET,
            quantity=position_size,
            timestamp=self.current_time
        )
        
        self.orders.append(order)
        logger.debug(f"Signal processed: {signal.symbol} {signal.direction} strength={signal.strength}")
    
    def _validate_signal(self, signal: TradingSignal) -> bool:
        """Validate trading signal."""
        # Check signal strength threshold
        if signal.strength == SignalStrength.WEAK:
            return False
        
        # Check maximum positions
        if len(self.positions) >= self.config.max_positions:
            return False
        
        # Check if we already have position in this symbol
        if signal.symbol in self.positions:
            return False
        
        return True
    
    def _calculate_position_size(self, signal: TradingSignal, market_data: pd.Series) -> float:
        """Calculate position size based on configuration."""
        current_price = market_data.get('close', 0)
        if current_price <= 0:
            return 0
        
        if self.config.position_size_method == "fixed_percent":
            position_value = self.equity * self.config.position_size
            return position_value / current_price
        elif self.config.position_size_method == "fixed_amount":
            return self.config.position_size / current_price
        elif self.config.position_size_method == "risk_based":
            # Use risk manager for position sizing
            return self.risk_manager.calculate_position_size(
                self.balance, current_price, signal.confidence
            )
        
        return 0
    
    def _close_position(self, symbol: str, exit_price: float):
        """Close a position and record trade."""
        if symbol not in self.positions:
            return
        
        position = self.positions[symbol]
        commission = self._calculate_commission(position.quantity, exit_price)
        
        # Calculate P&L
        if position.side == PositionSide.LONG:
            pnl = (exit_price - position.entry_price) * position.quantity - commission - position.commission_paid
            self.balance += position.quantity * exit_price - commission
        else:
            pnl = (position.entry_price - exit_price) * position.quantity - commission - position.commission_paid
            self.balance += position.quantity * (2 * position.entry_price - exit_price) - commission
        
        # Create trade record
        trade = Trade(
            symbol=symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            entry_time=position.entry_time,
            exit_time=self.current_time,
            pnl=pnl,
            commission=commission + position.commission_paid,
            duration=self.current_time - position.entry_time,
            return_pct=pnl / (position.quantity * position.entry_price)
        )
        
        self.trades.append(trade)
        
        # Update performance tracker
        trade_metrics = TradeMetrics(
            symbol=symbol,
            entry_time=position.entry_time,
            exit_time=self.current_time,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            side=position.side.value,
            pnl=pnl,
            commission=trade.commission,
            duration_minutes=int(trade.duration.total_seconds() / 60)
        )
        self.performance_tracker.add_trade(trade_metrics)
        
        # Remove position
        del self.positions[symbol]
        
        logger.debug(f"Position closed: {symbol} P&L: ${pnl:.2f}")
    
    def _close_all_positions(self, final_data: pd.Series):
        """Close all remaining positions at the end of backtest."""
        symbols_to_close = list(self.positions.keys())
        final_price = final_data.get('close', 0)
        
        for symbol in symbols_to_close:
            self._close_position(symbol, final_price)
    
    def _update_equity(self):
        """Update total equity including unrealized P&L."""
        unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
        self.equity = self.balance + unrealized_pnl
    
    def _check_risk_management(self):
        """Check and enforce risk management rules."""
        # Check maximum drawdown
        if self.equity_curve:
            peak_equity = max(eq[1] for eq in self.equity_curve)
            current_drawdown = (peak_equity - self.equity) / peak_equity
            
            if current_drawdown > 0.20:  # 20% max drawdown
                logger.warning(f"Maximum drawdown exceeded: {current_drawdown:.2%}")
                # Close all positions
                for symbol in list(self.positions.keys()):
                    position = self.positions[symbol]
                    self._close_position(symbol, position.current_price)
    
    def _generate_order_id(self) -> str:
        """Generate unique order ID."""
        self.order_id_counter += 1
        return f"ORDER_{self.order_id_counter:06d}"
    
    def _generate_results(self, data: pd.DataFrame) -> 'BacktestResult':
        """Generate backtest results."""
        from .backtest_result import BacktestResult, BacktestMetrics
        
        # Calculate performance metrics
        metrics = self._calculate_performance_metrics(data)
        
        # Create result object
        result = BacktestResult(
            start_date=data.index[0] if len(data) > 0 else datetime.now(),
            end_date=data.index[-1] if len(data) > 0 else datetime.now(),
            initial_balance=self.config.initial_balance,
            final_balance=self.balance,
            total_trades=len(self.trades),
            winning_trades=len([t for t in self.trades if t.pnl > 0]),
            losing_trades=len([t for t in self.trades if t.pnl < 0]),
            trades=self.trades.copy(),
            equity_curve=self.equity_curve.copy(),
            metrics=metrics,
            config=self.config
        )
        
        return result
    
    def _calculate_performance_metrics(self, data: pd.DataFrame) -> 'BacktestMetrics':
        """Calculate comprehensive performance metrics."""
        from .backtest_result import BacktestMetrics
        
        if not self.trades or not self.equity_curve:
            return BacktestMetrics()
        
        # Basic metrics
        total_return = (self.balance - self.config.initial_balance) / self.config.initial_balance
        
        # Time-based metrics
        days = (data.index[-1] - data.index[0]).days
        annual_return = (1 + total_return) ** (365.25 / max(days, 1)) - 1 if days > 0 else 0
        
        # Trade metrics
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl < 0]
        
        win_rate = len(winning_trades) / len(self.trades) if self.trades else 0
        
        avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0
        
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        
        # Risk metrics
        returns = [eq[1] / self.config.initial_balance - 1 for eq in self.equity_curve]
        
        if len(returns) > 1:
            returns_std = np.std(returns) * np.sqrt(252)  # Annualized
            sharpe_ratio = (annual_return - self.config.risk_free_rate) / returns_std if returns_std > 0 else 0
            
            # Calculate max drawdown
            equity_values = [eq[1] for eq in self.equity_curve]
            peak = equity_values[0]
            max_drawdown = 0
            
            for value in equity_values:
                if value > peak:
                    peak = value
                drawdown = (peak - value) / peak
                max_drawdown = max(max_drawdown, drawdown)
        else:
            sharpe_ratio = 0
            max_drawdown = 0
        
        return BacktestMetrics(
            total_return=total_return,
            annual_return=annual_return,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            total_trades=len(self.trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades)
        )