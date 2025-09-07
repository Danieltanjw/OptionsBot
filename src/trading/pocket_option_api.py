#!/usr/bin/env python3
"""
Pocket Option API Client

This module provides a comprehensive API client for interacting with the Pocket Option
binary options broker. It handles authentication, trade execution, account management,
and real-time data streaming.

Features:
- WebSocket connection for real-time data
- Trade execution (CALL/PUT options)
- Account balance and position monitoring
- Historical data retrieval
- Demo and live trading support
"""

import asyncio
import json
import logging
import time
import hmac
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from enum import Enum

import aiohttp
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

logger = logging.getLogger(__name__)

class TradeDirection(Enum):
    """Trade direction enumeration"""
    CALL = "call"
    PUT = "put"

class TradeStatus(Enum):
    """Trade status enumeration"""
    PENDING = "pending"
    ACTIVE = "active"
    CLOSED = "closed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"

class AccountType(Enum):
    """Account type enumeration"""
    DEMO = "demo"
    REAL = "real"

@dataclass
class PocketOptionConfig:
    """Configuration for Pocket Option API"""
    email: str
    password: str
    demo_mode: bool = True
    api_url: str = "https://po.trade"
    ws_url: str = "wss://ws.po.trade/socket.io/"
    timeout: int = 30
    max_retries: int = 3
    retry_delay: int = 5
    heartbeat_interval: int = 30

@dataclass
class TradeRequest:
    """Trade request data structure"""
    symbol: str
    direction: TradeDirection
    amount: float
    expiry_time: int  # in seconds
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

@dataclass
class TradeResponse:
    """Trade response data structure"""
    trade_id: str
    symbol: str
    direction: TradeDirection
    amount: float
    entry_price: float
    expiry_time: int
    status: TradeStatus
    timestamp: datetime
    profit_loss: Optional[float] = None
    close_price: Optional[float] = None
    close_time: Optional[datetime] = None

@dataclass
class AccountInfo:
    """Account information data structure"""
    account_id: str
    balance: float
    currency: str
    account_type: AccountType
    equity: float
    margin: float
    free_margin: float
    margin_level: float
    open_positions: int

@dataclass
class AssetInfo:
    """Asset information data structure"""
    symbol: str
    name: str
    category: str
    is_active: bool
    min_amount: float
    max_amount: float
    profit_percentage: float
    expiry_times: List[int]

class PocketOptionAPI:
    """Pocket Option API client"""
    
    def __init__(self, config: PocketOptionConfig):
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
        self.ws: Optional[websockets.WebSocketServerProtocol] = None
        self.is_connected = False
        self.is_authenticated = False
        self.session_token: Optional[str] = None
        self.account_info: Optional[AccountInfo] = None
        self.assets: Dict[str, AssetInfo] = {}
        self.active_trades: Dict[str, TradeResponse] = {}
        self.message_handlers: Dict[str, Callable] = {}
        self.heartbeat_task: Optional[asyncio.Task] = None
        
        # Set up message handlers
        self._setup_message_handlers()
    
    def _setup_message_handlers(self):
        """Setup WebSocket message handlers"""
        self.message_handlers = {
            'auth_response': self._handle_auth_response,
            'trade_response': self._handle_trade_response,
            'balance_update': self._handle_balance_update,
            'price_update': self._handle_price_update,
            'trade_result': self._handle_trade_result,
            'error': self._handle_error,
            'heartbeat': self._handle_heartbeat
        }
    
    async def connect(self) -> bool:
        """Connect to Pocket Option API"""
        try:
            logger.info("Connecting to Pocket Option API...")
            
            # Create HTTP session
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.timeout)
            )
            
            # Connect to WebSocket
            await self._connect_websocket()
            
            # Authenticate
            if await self._authenticate():
                logger.info("Successfully connected and authenticated")
                
                # Start heartbeat
                self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
                
                # Load account info and assets
                await self._load_account_info()
                await self._load_assets()
                
                self.is_connected = True
                return True
            else:
                logger.error("Authentication failed")
                await self.disconnect()
                return False
                
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            await self.disconnect()
            return False
    
    async def _connect_websocket(self):
        """Connect to WebSocket"""
        try:
            self.ws = await websockets.connect(
                self.config.ws_url,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=10
            )
            
            # Start message handling task
            asyncio.create_task(self._message_handler_loop())
            
        except Exception as e:
            logger.error(f"WebSocket connection failed: {e}")
            raise
    
    async def _authenticate(self) -> bool:
        """Authenticate with the API"""
        try:
            auth_data = {
                'email': self.config.email,
                'password': self.config.password,
                'demo': self.config.demo_mode
            }
            
            # Send authentication request
            await self._send_message('auth', auth_data)
            
            # Wait for authentication response
            for _ in range(50):  # Wait up to 5 seconds
                if self.is_authenticated:
                    return True
                await asyncio.sleep(0.1)
            
            return False
            
        except Exception as e:
            logger.error(f"Authentication error: {e}")
            return False
    
    async def _send_message(self, message_type: str, data: Dict[str, Any]):
        """Send message via WebSocket"""
        if not self.ws:
            raise ConnectionError("WebSocket not connected")
        
        message = {
            'type': message_type,
            'data': data,
            'timestamp': int(time.time() * 1000)
        }
        
        await self.ws.send(json.dumps(message))
    
    async def _message_handler_loop(self):
        """Handle incoming WebSocket messages"""
        try:
            async for message in self.ws:
                try:
                    data = json.loads(message)
                    message_type = data.get('type')
                    
                    if message_type in self.message_handlers:
                        await self.message_handlers[message_type](data.get('data', {}))
                    else:
                        logger.debug(f"Unhandled message type: {message_type}")
                        
                except json.JSONDecodeError:
                    logger.error(f"Invalid JSON message: {message}")
                except Exception as e:
                    logger.error(f"Error handling message: {e}")
                    
        except ConnectionClosed:
            logger.warning("WebSocket connection closed")
            self.is_connected = False
        except WebSocketException as e:
            logger.error(f"WebSocket error: {e}")
            self.is_connected = False
        except Exception as e:
            logger.error(f"Unexpected error in message handler: {e}")
            self.is_connected = False
    
    async def _handle_auth_response(self, data: Dict[str, Any]):
        """Handle authentication response"""
        if data.get('success'):
            self.is_authenticated = True
            self.session_token = data.get('token')
            logger.info("Authentication successful")
        else:
            logger.error(f"Authentication failed: {data.get('error', 'Unknown error')}")
    
    async def _handle_trade_response(self, data: Dict[str, Any]):
        """Handle trade response"""
        trade_id = data.get('trade_id')
        if trade_id:
            trade = TradeResponse(
                trade_id=trade_id,
                symbol=data.get('symbol'),
                direction=TradeDirection(data.get('direction')),
                amount=data.get('amount'),
                entry_price=data.get('entry_price'),
                expiry_time=data.get('expiry_time'),
                status=TradeStatus(data.get('status')),
                timestamp=datetime.fromtimestamp(data.get('timestamp', time.time()))
            )
            
            self.active_trades[trade_id] = trade
            logger.info(f"Trade opened: {trade_id} - {trade.symbol} {trade.direction.value}")
    
    async def _handle_balance_update(self, data: Dict[str, Any]):
        """Handle balance update"""
        if self.account_info:
            self.account_info.balance = data.get('balance', self.account_info.balance)
            self.account_info.equity = data.get('equity', self.account_info.equity)
            logger.debug(f"Balance updated: {self.account_info.balance}")
    
    async def _handle_price_update(self, data: Dict[str, Any]):
        """Handle price update"""
        symbol = data.get('symbol')
        price = data.get('price')
        if symbol and price:
            logger.debug(f"Price update: {symbol} = {price}")
    
    async def _handle_trade_result(self, data: Dict[str, Any]):
        """Handle trade result"""
        trade_id = data.get('trade_id')
        if trade_id in self.active_trades:
            trade = self.active_trades[trade_id]
            trade.status = TradeStatus(data.get('status'))
            trade.profit_loss = data.get('profit_loss')
            trade.close_price = data.get('close_price')
            trade.close_time = datetime.fromtimestamp(data.get('close_time', time.time()))
            
            logger.info(f"Trade closed: {trade_id} - P&L: {trade.profit_loss}")
    
    async def _handle_error(self, data: Dict[str, Any]):
        """Handle error message"""
        error_code = data.get('code')
        error_message = data.get('message')
        logger.error(f"API Error {error_code}: {error_message}")
    
    async def _handle_heartbeat(self, data: Dict[str, Any]):
        """Handle heartbeat message"""
        logger.debug("Heartbeat received")
    
    async def _heartbeat_loop(self):
        """Send periodic heartbeat messages"""
        while self.is_connected:
            try:
                await self._send_message('heartbeat', {})
                await asyncio.sleep(self.config.heartbeat_interval)
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
                break
    
    async def _load_account_info(self):
        """Load account information"""
        try:
            await self._send_message('get_account_info', {})
            # Account info will be updated via message handler
        except Exception as e:
            logger.error(f"Failed to load account info: {e}")
    
    async def _load_assets(self):
        """Load available assets"""
        try:
            await self._send_message('get_assets', {})
            # Assets will be updated via message handler
        except Exception as e:
            logger.error(f"Failed to load assets: {e}")
    
    async def place_trade(self, trade_request: TradeRequest) -> Optional[TradeResponse]:
        """Place a binary options trade"""
        try:
            if not self.is_connected or not self.is_authenticated:
                raise ConnectionError("Not connected or authenticated")
            
            # Validate trade request
            if not self._validate_trade_request(trade_request):
                raise ValueError("Invalid trade request")
            
            trade_data = {
                'symbol': trade_request.symbol,
                'direction': trade_request.direction.value,
                'amount': trade_request.amount,
                'expiry_time': trade_request.expiry_time,
                'entry_price': trade_request.entry_price
            }
            
            await self._send_message('place_trade', trade_data)
            
            # Wait for trade response
            for _ in range(100):  # Wait up to 10 seconds
                await asyncio.sleep(0.1)
                # Check if new trade was added
                for trade in self.active_trades.values():
                    if (trade.symbol == trade_request.symbol and 
                        trade.direction == trade_request.direction and
                        trade.amount == trade_request.amount):
                        return trade
            
            logger.error("Trade placement timeout")
            return None
            
        except Exception as e:
            logger.error(f"Failed to place trade: {e}")
            return None
    
    def _validate_trade_request(self, trade_request: TradeRequest) -> bool:
        """Validate trade request"""
        # Check if symbol is available
        if trade_request.symbol not in self.assets:
            logger.error(f"Symbol not available: {trade_request.symbol}")
            return False
        
        asset = self.assets[trade_request.symbol]
        
        # Check if asset is active
        if not asset.is_active:
            logger.error(f"Asset not active: {trade_request.symbol}")
            return False
        
        # Check amount limits
        if trade_request.amount < asset.min_amount or trade_request.amount > asset.max_amount:
            logger.error(f"Amount out of range: {trade_request.amount}")
            return False
        
        # Check expiry time
        if trade_request.expiry_time not in asset.expiry_times:
            logger.error(f"Invalid expiry time: {trade_request.expiry_time}")
            return False
        
        return True
    
    async def close_trade(self, trade_id: str) -> bool:
        """Close an active trade"""
        try:
            if trade_id not in self.active_trades:
                logger.error(f"Trade not found: {trade_id}")
                return False
            
            await self._send_message('close_trade', {'trade_id': trade_id})
            return True
            
        except Exception as e:
            logger.error(f"Failed to close trade: {e}")
            return False
    
    async def get_balance(self) -> Optional[float]:
        """Get current account balance"""
        if self.account_info:
            return self.account_info.balance
        return None
    
    async def get_active_trades(self) -> List[TradeResponse]:
        """Get list of active trades"""
        return [trade for trade in self.active_trades.values() 
                if trade.status == TradeStatus.ACTIVE]
    
    async def get_trade_history(self, limit: int = 100) -> List[TradeResponse]:
        """Get trade history"""
        try:
            await self._send_message('get_trade_history', {'limit': limit})
            # History will be received via message handler
            # For now, return closed trades from active_trades
            return [trade for trade in self.active_trades.values() 
                    if trade.status == TradeStatus.CLOSED]
        except Exception as e:
            logger.error(f"Failed to get trade history: {e}")
            return []
    
    async def disconnect(self):
        """Disconnect from the API"""
        logger.info("Disconnecting from Pocket Option API...")
        
        self.is_connected = False
        self.is_authenticated = False
        
        # Cancel heartbeat task
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass
        
        # Close WebSocket
        if self.ws:
            await self.ws.close()
            self.ws = None
        
        # Close HTTP session
        if self.session:
            await self.session.close()
            self.session = None
        
        logger.info("Disconnected from Pocket Option API")
    
    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.disconnect()