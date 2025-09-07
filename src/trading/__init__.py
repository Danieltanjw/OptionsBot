#!/usr/bin/env python3
"""
Trading Module

This module handles trade execution and broker integration for binary options trading.
It provides interfaces for connecting to various brokers and executing trades based
on generated signals.

Components:
- PocketOptionAPI: Main API client for Pocket Option broker
- TradeManager: Manages trade execution and monitoring
- OrderManager: Handles order placement and management
- PositionManager: Tracks open positions and P&L
- RiskManager: Implements risk management rules

Author: OptionsBot Team
Version: 1.0.0
"""

from .pocket_option_api import PocketOptionAPI, PocketOptionConfig
from .trade_manager import TradeManager, TradeResult, TradeStatus
from .order_manager import OrderManager, Order, OrderType, OrderStatus
from .position_manager import PositionManager, Position, PositionStatus
from .risk_manager import RiskManager, RiskParameters, RiskCheck

__version__ = "1.0.0"
__author__ = "OptionsBot Team"
__description__ = "Trading module for binary options execution"

# Supported brokers
SUPPORTED_BROKERS = [
    "pocket_option",
    # Future brokers can be added here
]

# Default trading configuration
DEFAULT_CONFIG = {
    "broker": "pocket_option",
    "demo_mode": True,
    "max_trades_per_day": 50,
    "max_trade_amount": 100,
    "min_trade_amount": 1,
    "default_expiry": 60,  # seconds
    "risk_per_trade": 0.02,  # 2% of balance
    "max_daily_loss": 0.10,  # 10% of balance
    "timeout": 30,  # API timeout in seconds
}

# Trading session configuration
TRADING_SESSIONS = {
    "london": {"start": "08:00", "end": "17:00", "timezone": "Europe/London"},
    "new_york": {"start": "13:00", "end": "22:00", "timezone": "America/New_York"},
    "tokyo": {"start": "00:00", "end": "09:00", "timezone": "Asia/Tokyo"},
    "sydney": {"start": "22:00", "end": "07:00", "timezone": "Australia/Sydney"}
}

def create_trade_manager(config: dict) -> TradeManager:
    """Factory function to create a trade manager"""
    broker = config.get("broker", "pocket_option")
    
    if broker == "pocket_option":
        api = PocketOptionAPI(config)
        return TradeManager(api, config)
    else:
        raise ValueError(f"Unsupported broker: {broker}")

def validate_trade_config(config: dict) -> bool:
    """Validate trading configuration"""
    required_fields = ["broker", "demo_mode", "max_trade_amount", "min_trade_amount"]
    
    for field in required_fields:
        if field not in config:
            return False
    
    # Validate broker
    if config["broker"] not in SUPPORTED_BROKERS:
        return False
    
    # Validate amounts
    if config["max_trade_amount"] <= config["min_trade_amount"]:
        return False
    
    return True

def get_trading_hours(session: str = "london") -> dict:
    """Get trading hours for a specific session"""
    return TRADING_SESSIONS.get(session, TRADING_SESSIONS["london"])

def is_market_open(session: str = "london") -> bool:
    """Check if market is open for a specific session"""
    from datetime import datetime
    import pytz
    
    session_config = get_trading_hours(session)
    tz = pytz.timezone(session_config["timezone"])
    now = datetime.now(tz)
    
    start_time = datetime.strptime(session_config["start"], "%H:%M").time()
    end_time = datetime.strptime(session_config["end"], "%H:%M").time()
    
    current_time = now.time()
    
    if start_time <= end_time:
        return start_time <= current_time <= end_time
    else:  # Overnight session
        return current_time >= start_time or current_time <= end_time