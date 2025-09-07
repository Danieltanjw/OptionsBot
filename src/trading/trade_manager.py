#!/usr/bin/env python3
"""
Trade Manager

This module provides comprehensive trade management functionality for the options trading bot.
It coordinates trade execution, position management, risk controls, and performance tracking.

Features:
- Trade execution with multiple validation layers
- Position sizing and risk management
- Real-time trade monitoring
- Performance analytics
- Trade history and reporting
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json

from .pocket_option_api import (
    PocketOptionAPI, PocketOptionConfig, TradeRequest, TradeResponse,
    TradeDirection, TradeStatus, AccountInfo
)
from ..signals.signal_generator import TradingSignal, SignalStrength
from ..utils.risk_manager import RiskManager, RiskParameters
from ..utils.performance_tracker import PerformanceTracker, TradeMetrics

logger = logging.getLogger(__name__)

class TradeExecutionStatus(Enum):
    """Trade execution status"""
    SUCCESS = "success"
    FAILED = "failed"
    REJECTED = "rejected"
    PENDING = "pending"
    CANCELLED = "cancelled"

class PositionSizeMethod(Enum):
    """Position sizing methods"""
    FIXED = "fixed"
    PERCENTAGE = "percentage"
    KELLY = "kelly"
    VOLATILITY = "volatility"
    SIGNAL_STRENGTH = "signal_strength"

@dataclass
class TradeConfig:
    """Trade configuration"""
    min_trade_amount: float = 1.0
    max_trade_amount: float = 100.0
    default_trade_amount: float = 10.0
    position_size_method: PositionSizeMethod = PositionSizeMethod.PERCENTAGE
    position_size_percentage: float = 2.0  # % of balance
    max_daily_trades: int = 50
    max_concurrent_trades: int = 5
    default_expiry_minutes: int = 5
    allowed_expiry_times: List[int] = field(default_factory=lambda: [60, 300, 900, 1800, 3600])
    enable_auto_trading: bool = False
    enable_risk_management: bool = True
    enable_signal_filtering: bool = True
    min_signal_confidence: float = 0.6
    min_signal_strength: SignalStrength = SignalStrength.MEDIUM

@dataclass
class TradeExecution:
    """Trade execution record"""
    execution_id: str
    signal: TradingSignal
    trade_request: TradeRequest
    trade_response: Optional[TradeResponse]
    status: TradeExecutionStatus
    execution_time: datetime
    rejection_reason: Optional[str] = None
    profit_loss: Optional[float] = None
    execution_price: Optional[float] = None
    close_time: Optional[datetime] = None

@dataclass
class PositionInfo:
    """Position information"""
    symbol: str
    direction: TradeDirection
    amount: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    expiry_time: datetime
    time_to_expiry: int  # seconds
    win_probability: float

class TradeManager:
    """Comprehensive trade management system"""
    
    def __init__(self, api_config: PocketOptionConfig, trade_config: TradeConfig):
        self.api_config = api_config
        self.trade_config = trade_config
        self.api: Optional[PocketOptionAPI] = None
        self.risk_manager = RiskManager()
        self.performance_tracker = PerformanceTracker()
        
        # Trade tracking
        self.active_trades: Dict[str, TradeExecution] = {}
        self.trade_history: List[TradeExecution] = []
        self.daily_trade_count = 0
        self.last_trade_date = datetime.now().date()
        
        # Performance metrics
        self.total_trades = 0
        self.winning_trades = 0
        self.total_profit_loss = 0.0
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        
        # State management
        self.is_trading_enabled = False
        self.is_connected = False
        self.last_balance_update = None
        
        logger.info("Trade Manager initialized")
    
    async def initialize(self) -> bool:
        """Initialize the trade manager"""
        try:
            logger.info("Initializing Trade Manager...")
            
            # Initialize API connection
            self.api = PocketOptionAPI(self.api_config)
            if not await self.api.connect():
                logger.error("Failed to connect to Pocket Option API")
                return False
            
            self.is_connected = True
            
            # Initialize risk manager
            account_info = self.api.account_info
            if account_info:
                risk_params = RiskParameters(
                    max_risk_per_trade=self.trade_config.max_trade_amount,
                    max_daily_risk=account_info.balance * 0.1,  # 10% of balance
                    max_drawdown=account_info.balance * 0.2,   # 20% of balance
                    position_size_limit=self.trade_config.max_concurrent_trades
                )
                self.risk_manager.update_parameters(risk_params)
            
            # Reset daily counters if new day
            self._check_daily_reset()
            
            logger.info("Trade Manager initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Trade Manager: {e}")
            return False
    
    def _check_daily_reset(self):
        """Check if daily counters need to be reset"""
        current_date = datetime.now().date()
        if current_date != self.last_trade_date:
            self.daily_trade_count = 0
            self.last_trade_date = current_date
            logger.info("Daily trade counters reset")
    
    async def execute_signal(self, signal: TradingSignal) -> TradeExecution:
        """Execute a trading signal"""
        execution_id = f"exec_{int(datetime.now().timestamp() * 1000)}"
        
        try:
            logger.info(f"Executing signal: {signal.symbol} {signal.direction} (confidence: {signal.confidence:.2f})")
            
            # Validate signal
            if not self._validate_signal(signal):
                return TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=None,
                    trade_response=None,
                    status=TradeExecutionStatus.REJECTED,
                    execution_time=datetime.now(),
                    rejection_reason="Signal validation failed"
                )
            
            # Check trading conditions
            if not self._check_trading_conditions():
                return TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=None,
                    trade_response=None,
                    status=TradeExecutionStatus.REJECTED,
                    execution_time=datetime.now(),
                    rejection_reason="Trading conditions not met"
                )
            
            # Calculate position size
            position_size = self._calculate_position_size(signal)
            if position_size <= 0:
                return TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=None,
                    trade_response=None,
                    status=TradeExecutionStatus.REJECTED,
                    execution_time=datetime.now(),
                    rejection_reason="Invalid position size"
                )
            
            # Create trade request
            trade_request = TradeRequest(
                symbol=signal.symbol,
                direction=TradeDirection.CALL if signal.direction == "BUY" else TradeDirection.PUT,
                amount=position_size,
                expiry_time=self._get_expiry_time(signal),
                entry_price=signal.entry_price
            )
            
            # Risk management check
            if not self.risk_manager.validate_trade(trade_request.amount):
                return TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=trade_request,
                    trade_response=None,
                    status=TradeExecutionStatus.REJECTED,
                    execution_time=datetime.now(),
                    rejection_reason="Risk management rejection"
                )
            
            # Execute trade
            trade_response = await self.api.place_trade(trade_request)
            
            if trade_response:
                # Trade successful
                execution = TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=trade_request,
                    trade_response=trade_response,
                    status=TradeExecutionStatus.SUCCESS,
                    execution_time=datetime.now(),
                    execution_price=trade_response.entry_price
                )
                
                # Update tracking
                self.active_trades[trade_response.trade_id] = execution
                self.daily_trade_count += 1
                self.total_trades += 1
                
                # Update risk manager
                self.risk_manager.add_position(trade_request.amount)
                
                logger.info(f"Trade executed successfully: {trade_response.trade_id}")
                return execution
            else:
                # Trade failed
                return TradeExecution(
                    execution_id=execution_id,
                    signal=signal,
                    trade_request=trade_request,
                    trade_response=None,
                    status=TradeExecutionStatus.FAILED,
                    execution_time=datetime.now(),
                    rejection_reason="API execution failed"
                )
                
        except Exception as e:
            logger.error(f"Error executing signal: {e}")
            return TradeExecution(
                execution_id=execution_id,
                signal=signal,
                trade_request=None,
                trade_response=None,
                status=TradeExecutionStatus.FAILED,
                execution_time=datetime.now(),
                rejection_reason=f"Execution error: {str(e)}"
            )
    
    def _validate_signal(self, signal: TradingSignal) -> bool:
        """Validate trading signal"""
        if not self.trade_config.enable_signal_filtering:
            return True
        
        # Check confidence threshold
        if signal.confidence < self.trade_config.min_signal_confidence:
            logger.debug(f"Signal confidence too low: {signal.confidence}")
            return False
        
        # Check signal strength
        strength_values = {
            SignalStrength.WEAK: 1,
            SignalStrength.MEDIUM: 2,
            SignalStrength.STRONG: 3
        }
        
        if strength_values.get(signal.strength, 0) < strength_values.get(self.trade_config.min_signal_strength, 0):
            logger.debug(f"Signal strength too low: {signal.strength}")
            return False
        
        # Check if symbol is supported
        if self.api and signal.symbol not in self.api.assets:
            logger.debug(f"Symbol not supported: {signal.symbol}")
            return False
        
        return True
    
    def _check_trading_conditions(self) -> bool:
        """Check if trading conditions are met"""
        # Check if trading is enabled
        if not self.trade_config.enable_auto_trading:
            logger.debug("Auto trading is disabled")
            return False
        
        # Check if connected
        if not self.is_connected or not self.api or not self.api.is_connected:
            logger.debug("Not connected to API")
            return False
        
        # Check daily trade limit
        if self.daily_trade_count >= self.trade_config.max_daily_trades:
            logger.debug("Daily trade limit reached")
            return False
        
        # Check concurrent trades limit
        active_count = len([t for t in self.active_trades.values() 
                           if t.trade_response and t.trade_response.status == TradeStatus.ACTIVE])
        if active_count >= self.trade_config.max_concurrent_trades:
            logger.debug("Concurrent trades limit reached")
            return False
        
        # Check account balance
        if self.api.account_info and self.api.account_info.balance < self.trade_config.min_trade_amount:
            logger.debug("Insufficient account balance")
            return False
        
        return True
    
    def _calculate_position_size(self, signal: TradingSignal) -> float:
        """Calculate position size based on configuration"""
        try:
            if not self.api or not self.api.account_info:
                return self.trade_config.default_trade_amount
            
            balance = self.api.account_info.balance
            
            if self.trade_config.position_size_method == PositionSizeMethod.FIXED:
                size = self.trade_config.default_trade_amount
            
            elif self.trade_config.position_size_method == PositionSizeMethod.PERCENTAGE:
                size = balance * (self.trade_config.position_size_percentage / 100)
            
            elif self.trade_config.position_size_method == PositionSizeMethod.SIGNAL_STRENGTH:
                base_size = balance * (self.trade_config.position_size_percentage / 100)
                strength_multiplier = {
                    SignalStrength.WEAK: 0.5,
                    SignalStrength.MEDIUM: 1.0,
                    SignalStrength.STRONG: 1.5
                }.get(signal.strength, 1.0)
                
                confidence_multiplier = signal.confidence
                size = base_size * strength_multiplier * confidence_multiplier
            
            else:
                size = self.trade_config.default_trade_amount
            
            # Apply limits
            size = max(self.trade_config.min_trade_amount, size)
            size = min(self.trade_config.max_trade_amount, size)
            size = min(balance * 0.1, size)  # Max 10% of balance per trade
            
            return round(size, 2)
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return self.trade_config.default_trade_amount
    
    def _get_expiry_time(self, signal: TradingSignal) -> int:
        """Get expiry time for the trade"""
        # Use signal's recommended timeframe or default
        if hasattr(signal, 'timeframe') and signal.timeframe:
            timeframe_to_expiry = {
                '1m': 60,
                '5m': 300,
                '15m': 900,
                '30m': 1800,
                '1h': 3600
            }
            expiry = timeframe_to_expiry.get(signal.timeframe, self.trade_config.default_expiry_minutes * 60)
        else:
            expiry = self.trade_config.default_expiry_minutes * 60
        
        # Ensure expiry is in allowed list
        if expiry not in self.trade_config.allowed_expiry_times:
            # Find closest allowed expiry
            expiry = min(self.trade_config.allowed_expiry_times, 
                        key=lambda x: abs(x - expiry))
        
        return expiry
    
    async def close_trade(self, trade_id: str, reason: str = "Manual close") -> bool:
        """Close an active trade"""
        try:
            if trade_id not in self.active_trades:
                logger.error(f"Trade not found: {trade_id}")
                return False
            
            execution = self.active_trades[trade_id]
            if not execution.trade_response:
                logger.error(f"No trade response for: {trade_id}")
                return False
            
            # Close via API
            success = await self.api.close_trade(trade_id)
            
            if success:
                # Update execution record
                execution.status = TradeExecutionStatus.CANCELLED
                execution.close_time = datetime.now()
                
                # Move to history
                self.trade_history.append(execution)
                del self.active_trades[trade_id]
                
                # Update risk manager
                self.risk_manager.remove_position(execution.trade_request.amount)
                
                logger.info(f"Trade closed: {trade_id} - {reason}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error closing trade: {e}")
            return False
    
    async def close_all_trades(self, reason: str = "Close all") -> int:
        """Close all active trades"""
        closed_count = 0
        trade_ids = list(self.active_trades.keys())
        
        for trade_id in trade_ids:
            if await self.close_trade(trade_id, reason):
                closed_count += 1
        
        logger.info(f"Closed {closed_count} trades")
        return closed_count
    
    async def update_trade_status(self):
        """Update status of active trades"""
        try:
            if not self.api:
                return
            
            # Get updated trade information from API
            for trade_id, execution in list(self.active_trades.items()):
                if execution.trade_response:
                    # Check if trade is still active in API
                    api_trades = await self.api.get_active_trades()
                    api_trade = next((t for t in api_trades if t.trade_id == trade_id), None)
                    
                    if not api_trade or api_trade.status != TradeStatus.ACTIVE:
                        # Trade has closed
                        if api_trade:
                            execution.trade_response.status = api_trade.status
                            execution.trade_response.profit_loss = api_trade.profit_loss
                            execution.trade_response.close_price = api_trade.close_price
                            execution.trade_response.close_time = api_trade.close_time
                            execution.profit_loss = api_trade.profit_loss
                        
                        execution.close_time = datetime.now()
                        execution.status = TradeExecutionStatus.SUCCESS
                        
                        # Update performance tracking
                        if execution.profit_loss and execution.profit_loss > 0:
                            self.winning_trades += 1
                        
                        if execution.profit_loss:
                            self.total_profit_loss += execution.profit_loss
                        
                        # Move to history
                        self.trade_history.append(execution)
                        del self.active_trades[trade_id]
                        
                        # Update risk manager
                        self.risk_manager.remove_position(execution.trade_request.amount)
                        
                        logger.info(f"Trade completed: {trade_id} - P&L: {execution.profit_loss}")
                        
        except Exception as e:
            logger.error(f"Error updating trade status: {e}")
    
    def get_active_positions(self) -> List[PositionInfo]:
        """Get information about active positions"""
        positions = []
        
        for execution in self.active_trades.values():
            if execution.trade_response and execution.trade_response.status == TradeStatus.ACTIVE:
                trade = execution.trade_response
                
                # Calculate time to expiry
                expiry_time = datetime.fromtimestamp(trade.timestamp.timestamp() + trade.expiry_time)
                time_to_expiry = max(0, int((expiry_time - datetime.now()).total_seconds()))
                
                position = PositionInfo(
                    symbol=trade.symbol,
                    direction=trade.direction,
                    amount=trade.amount,
                    entry_price=trade.entry_price,
                    current_price=trade.entry_price,  # Would need real-time price feed
                    unrealized_pnl=0.0,  # Would need current price calculation
                    expiry_time=expiry_time,
                    time_to_expiry=time_to_expiry,
                    win_probability=execution.signal.confidence
                )
                
                positions.append(position)
        
        return positions
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary"""
        win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.total_trades - self.winning_trades,
            'win_rate': round(win_rate, 2),
            'total_profit_loss': round(self.total_profit_loss, 2),
            'daily_trades': self.daily_trade_count,
            'active_trades': len(self.active_trades),
            'max_drawdown': round(self.max_drawdown, 2),
            'current_drawdown': round(self.current_drawdown, 2),
            'account_balance': self.api.account_info.balance if self.api and self.api.account_info else 0
        }
    
    def enable_trading(self):
        """Enable automatic trading"""
        self.trade_config.enable_auto_trading = True
        self.is_trading_enabled = True
        logger.info("Trading enabled")
    
    def disable_trading(self):
        """Disable automatic trading"""
        self.trade_config.enable_auto_trading = False
        self.is_trading_enabled = False
        logger.info("Trading disabled")
    
    async def shutdown(self):
        """Shutdown the trade manager"""
        logger.info("Shutting down Trade Manager...")
        
        # Disable trading
        self.disable_trading()
        
        # Close all active trades
        await self.close_all_trades("System shutdown")
        
        # Disconnect API
        if self.api:
            await self.api.disconnect()
        
        self.is_connected = False
        logger.info("Trade Manager shutdown complete")