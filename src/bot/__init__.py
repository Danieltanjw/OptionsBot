"""Telegram bot module for automated binary options trading.

This module provides the Telegram bot interface for the trading system,
including command handlers, inline keyboards, message formatting,
and user interaction management.

Classes:
    TelegramBot: Main bot class with command handlers
    BotConfig: Configuration management for the bot
    MessageFormatter: Utility for formatting messages
    UserManager: User session and permission management
    NotificationManager: Alert and notification system
    ChartGenerator: Chart and visualization generation
    CommandHandler: Command processing and routing
    InlineKeyboard: Interactive button management

Functions:
    create_bot: Factory function to create configured bot instance
    setup_handlers: Setup all command and callback handlers
    format_signal: Format trading signal for display
    format_stats: Format trading statistics
    generate_chart: Generate trading charts

Constants:
    BOT_VERSION: Current bot version
    SUPPORTED_COMMANDS: List of available commands
    DEFAULT_CONFIG: Default bot configuration

Author: Financial Trading Bot
Version: 1.0.0
"""

from .telegram_bot import TelegramBot, BotConfig
from .message_formatter import MessageFormatter
from .user_manager import UserManager
from .notification_manager import NotificationManager
from .chart_generator import ChartGenerator
from .command_handler import CommandHandler
from .inline_keyboard import InlineKeyboard

# Version and metadata
BOT_VERSION = "1.0.0"
AUTHOR = "Financial Trading Bot"
DESCRIPTION = "Telegram bot for automated binary options trading"

# Supported commands
SUPPORTED_COMMANDS = [
    '/start', '/help', '/status', '/signals', '/stats',
    '/balance', '/trades', '/settings', '/chart', '/backtest',
    '/risk', '/stop', '/resume', '/alerts', '/history'
]

# Default configuration
DEFAULT_CONFIG = {
    'bot_token': None,
    'admin_users': [],
    'allowed_users': [],
    'max_users': 100,
    'rate_limit': 30,  # messages per minute
    'chart_timeout': 300,  # seconds
    'notification_timeout': 60,  # seconds
    'session_timeout': 3600,  # seconds
    'auto_delete_messages': True,
    'delete_timeout': 300,  # seconds
    'enable_logging': True,
    'log_level': 'INFO',
    'enable_analytics': True,
    'enable_charts': True,
    'enable_notifications': True,
    'enable_backtesting': True,
    'max_chart_history': 1000,
    'max_trade_history': 500,
    'timezone': 'UTC'
}

# Export all classes and functions
__all__ = [
    'TelegramBot',
    'BotConfig', 
    'MessageFormatter',
    'UserManager',
    'NotificationManager',
    'ChartGenerator',
    'CommandHandler',
    'InlineKeyboard',
    'BOT_VERSION',
    'AUTHOR',
    'DESCRIPTION',
    'SUPPORTED_COMMANDS',
    'DEFAULT_CONFIG'
]


def create_bot(config: dict) -> TelegramBot:
    """Create a configured TelegramBot instance.
    
    Args:
        config: Bot configuration dictionary
        
    Returns:
        Configured TelegramBot instance
    """
    bot_config = BotConfig(config)
    return TelegramBot(bot_config)


def setup_handlers(bot: TelegramBot):
    """Setup all command and callback handlers for the bot.
    
    Args:
        bot: TelegramBot instance to configure
    """
    bot.setup_handlers()


def format_signal(signal_data: dict) -> str:
    """Format trading signal for display.
    
    Args:
        signal_data: Signal data dictionary
        
    Returns:
        Formatted signal message
    """
    formatter = MessageFormatter()
    return formatter.format_signal(signal_data)


def format_stats(stats_data: dict) -> str:
    """Format trading statistics for display.
    
    Args:
        stats_data: Statistics data dictionary
        
    Returns:
        Formatted statistics message
    """
    formatter = MessageFormatter()
    return formatter.format_stats(stats_data)


def generate_chart(chart_data: dict) -> bytes:
    """Generate trading chart.
    
    Args:
        chart_data: Chart data dictionary
        
    Returns:
        Chart image as bytes
    """
    generator = ChartGenerator()
    return generator.generate_chart(chart_data)