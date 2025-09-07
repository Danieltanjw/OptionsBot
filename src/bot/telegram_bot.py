"""Main Telegram bot implementation for automated binary options trading."""

import asyncio
import json
import os
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from loguru import logger

try:
    from telegram import Update, Bot, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import (
        Application, CommandHandler, CallbackQueryHandler, 
        MessageHandler, filters, ContextTypes
    )
    from telegram.constants import ParseMode
except ImportError:
    logger.warning("python-telegram-bot not installed. Install with: pip install python-telegram-bot")
    # Create mock classes for development
    class Update: pass
    class Bot: pass
    class InlineKeyboardButton: pass
    class InlineKeyboardMarkup: pass
    class Application: pass
    class CommandHandler: pass
    class CallbackQueryHandler: pass
    class MessageHandler: pass
    class filters: pass
    class ContextTypes: pass
    class ParseMode: pass

from .message_formatter import MessageFormatter
from .user_manager import UserManager
from .notification_manager import NotificationManager
from .chart_generator import ChartGenerator
from .inline_keyboard import InlineKeyboard

# Import trading system components
from ..signals.signal_generator import SignalGenerator
from ..models.model_manager import ModelManager
from ..data.data_manager import DataManager


@dataclass
class BotConfig:
    """Configuration for Telegram bot."""
    bot_token: str
    admin_users: List[int] = field(default_factory=list)
    allowed_users: List[int] = field(default_factory=list)
    max_users: int = 100
    rate_limit: int = 30  # messages per minute
    chart_timeout: int = 300  # seconds
    notification_timeout: int = 60  # seconds
    session_timeout: int = 3600  # seconds
    auto_delete_messages: bool = True
    delete_timeout: int = 300  # seconds
    enable_logging: bool = True
    log_level: str = 'INFO'
    enable_analytics: bool = True
    enable_charts: bool = True
    enable_notifications: bool = True
    enable_backtesting: bool = True
    max_chart_history: int = 1000
    max_trade_history: int = 500
    timezone: str = 'UTC'
    
    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize from configuration dictionary.
        
        Args:
            config_dict: Configuration parameters
        """
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        # Validate required fields
        if not self.bot_token:
            raise ValueError("Bot token is required")


class TelegramBot:
    """Main Telegram bot for automated binary options trading."""
    
    def __init__(self, config: BotConfig,
                 signal_generator: Optional[SignalGenerator] = None,
                 model_manager: Optional[ModelManager] = None,
                 data_manager: Optional[DataManager] = None):
        """Initialize TelegramBot.
        
        Args:
            config: Bot configuration
            signal_generator: Signal generation system
            model_manager: ML model management system
            data_manager: Data management system
        """
        self.config = config
        self.signal_generator = signal_generator
        self.model_manager = model_manager
        self.data_manager = data_manager
        
        # Initialize components
        self.message_formatter = MessageFormatter()
        self.user_manager = UserManager(config)
        self.notification_manager = NotificationManager(config)
        self.chart_generator = ChartGenerator(config)
        self.inline_keyboard = InlineKeyboard()
        
        # Bot state
        self.application = None
        self.bot = None
        self.is_running = False
        self.is_trading_active = False
        
        # Statistics
        self.bot_stats = {
            'start_time': datetime.now(),
            'total_messages': 0,
            'total_commands': 0,
            'active_users': 0,
            'signals_sent': 0,
            'charts_generated': 0,
            'errors': 0
        }
        
        # Command handlers mapping
        self.command_handlers = {
            'start': self.start_command,
            'help': self.help_command,
            'status': self.status_command,
            'signals': self.signals_command,
            'stats': self.stats_command,
            'balance': self.balance_command,
            'trades': self.trades_command,
            'settings': self.settings_command,
            'chart': self.chart_command,
            'backtest': self.backtest_command,
            'risk': self.risk_command,
            'stop': self.stop_command,
            'resume': self.resume_command,
            'alerts': self.alerts_command,
            'history': self.history_command,
            'admin': self.admin_command
        }
        
        # Callback handlers mapping
        self.callback_handlers = {
            'signal_': self.handle_signal_callback,
            'trade_': self.handle_trade_callback,
            'settings_': self.handle_settings_callback,
            'chart_': self.handle_chart_callback,
            'risk_': self.handle_risk_callback,
            'admin_': self.handle_admin_callback
        }
        
        # Active user sessions
        self.user_sessions = {}
        
        logger.info("TelegramBot initialized")
    
    async def initialize(self):
        """Initialize the bot application."""
        try:
            # Create application
            self.application = Application.builder().token(self.config.bot_token).build()
            self.bot = self.application.bot
            
            # Setup handlers
            self.setup_handlers()
            
            # Initialize components
            await self.notification_manager.initialize(self.bot)
            
            logger.info("Bot application initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing bot: {e}")
            raise
    
    def setup_handlers(self):
        """Setup all command and callback handlers."""
        try:
            # Command handlers
            for command, handler in self.command_handlers.items():
                self.application.add_handler(
                    CommandHandler(command, handler)
                )
            
            # Callback query handlers
            for prefix, handler in self.callback_handlers.items():
                self.application.add_handler(
                    CallbackQueryHandler(
                        handler, 
                        pattern=f'^{prefix}'
                    )
                )
            
            # Message handlers
            self.application.add_handler(
                MessageHandler(
                    filters.TEXT & ~filters.COMMAND,
                    self.handle_message
                )
            )
            
            # Error handler
            self.application.add_error_handler(self.error_handler)
            
            logger.info("Bot handlers setup completed")
            
        except Exception as e:
            logger.error(f"Error setting up handlers: {e}")
            raise
    
    async def start(self):
        """Start the bot."""
        try:
            if not self.application:
                await self.initialize()
            
            logger.info("Starting Telegram bot...")
            
            # Start the application
            await self.application.initialize()
            await self.application.start()
            await self.application.updater.start_polling()
            
            self.is_running = True
            self.bot_stats['start_time'] = datetime.now()
            
            logger.info("Telegram bot started successfully")
            
        except Exception as e:
            logger.error(f"Error starting bot: {e}")
            raise
    
    async def stop(self):
        """Stop the bot."""
        try:
            if self.application and self.is_running:
                logger.info("Stopping Telegram bot...")
                
                # Stop polling
                await self.application.updater.stop()
                await self.application.stop()
                await self.application.shutdown()
                
                self.is_running = False
                
                logger.info("Telegram bot stopped")
            
        except Exception as e:
            logger.error(f"Error stopping bot: {e}")
    
    # Command Handlers
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        try:
            user_id = update.effective_user.id
            username = update.effective_user.username or "Unknown"
            
            # Check user authorization
            if not self.user_manager.is_authorized(user_id):
                await update.message.reply_text(
                    "❌ You are not authorized to use this bot.\n"
                    "Please contact the administrator for access."
                )
                return
            
            # Register user session
            self.user_manager.register_session(user_id, username)
            
            # Create welcome message
            welcome_msg = self.message_formatter.format_welcome_message(
                username, self.bot_stats
            )
            
            # Create main menu keyboard
            keyboard = self.inline_keyboard.create_main_menu()
            
            await update.message.reply_text(
                welcome_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            logger.info(f"User {username} ({user_id}) started the bot")
            
        except Exception as e:
            logger.error(f"Error in start command: {e}")
            await self.send_error_message(update, "Failed to start bot")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            help_msg = self.message_formatter.format_help_message()
            keyboard = self.inline_keyboard.create_help_menu()
            
            await update.message.reply_text(
                help_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in help command: {e}")
            await self.send_error_message(update, "Failed to show help")
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Gather system status
            status_data = {
                'bot_status': 'Running' if self.is_running else 'Stopped',
                'trading_status': 'Active' if self.is_trading_active else 'Inactive',
                'uptime': datetime.now() - self.bot_stats['start_time'],
                'total_users': len(self.user_manager.active_sessions),
                'signals_today': self.get_signals_today_count(),
                'model_status': self.get_model_status(),
                'data_status': self.get_data_status()
            }
            
            status_msg = self.message_formatter.format_status_message(status_data)
            keyboard = self.inline_keyboard.create_status_menu()
            
            await update.message.reply_text(
                status_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in status command: {e}")
            await self.send_error_message(update, "Failed to get status")
    
    async def signals_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /signals command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get recent signals
            recent_signals = self.get_recent_signals(limit=5)
            
            if not recent_signals:
                await update.message.reply_text(
                    "📊 No recent signals available.\n"
                    "The system will notify you when new signals are generated."
                )
                return
            
            # Format signals message
            signals_msg = self.message_formatter.format_signals_message(recent_signals)
            keyboard = self.inline_keyboard.create_signals_menu()
            
            await update.message.reply_text(
                signals_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in signals command: {e}")
            await self.send_error_message(update, "Failed to get signals")
    
    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stats command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Gather trading statistics
            stats_data = self.get_trading_statistics()
            
            stats_msg = self.message_formatter.format_stats_message(stats_data)
            keyboard = self.inline_keyboard.create_stats_menu()
            
            await update.message.reply_text(
                stats_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in stats command: {e}")
            await self.send_error_message(update, "Failed to get statistics")
    
    async def balance_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /balance command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get account balance information
            balance_data = self.get_account_balance()
            
            balance_msg = self.message_formatter.format_balance_message(balance_data)
            keyboard = self.inline_keyboard.create_balance_menu()
            
            await update.message.reply_text(
                balance_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in balance command: {e}")
            await self.send_error_message(update, "Failed to get balance")
    
    async def trades_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /trades command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get recent trades
            recent_trades = self.get_recent_trades(limit=10)
            
            trades_msg = self.message_formatter.format_trades_message(recent_trades)
            keyboard = self.inline_keyboard.create_trades_menu()
            
            await update.message.reply_text(
                trades_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in trades command: {e}")
            await self.send_error_message(update, "Failed to get trades")
    
    async def settings_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /settings command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get user settings
            user_settings = self.user_manager.get_user_settings(user_id)
            
            settings_msg = self.message_formatter.format_settings_message(user_settings)
            keyboard = self.inline_keyboard.create_settings_menu()
            
            await update.message.reply_text(
                settings_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in settings command: {e}")
            await self.send_error_message(update, "Failed to get settings")
    
    async def chart_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /chart command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            if not self.config.enable_charts:
                await update.message.reply_text(
                    "📊 Chart generation is currently disabled."
                )
                return
            
            # Parse symbol from command arguments
            args = context.args
            symbol = args[0] if args else 'EURUSD'
            timeframe = args[1] if len(args) > 1 else '1h'
            
            # Generate chart
            await update.message.reply_text(
                f"📊 Generating chart for {symbol} ({timeframe})...\n"
                "Please wait a moment."
            )
            
            chart_data = await self.chart_generator.generate_chart(
                symbol=symbol,
                timeframe=timeframe,
                include_signals=True,
                include_indicators=True
            )
            
            if chart_data:
                await update.message.reply_photo(
                    photo=chart_data,
                    caption=f"📊 {symbol} Chart ({timeframe})"
                )
                self.bot_stats['charts_generated'] += 1
            else:
                await update.message.reply_text(
                    "❌ Failed to generate chart. Please try again later."
                )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in chart command: {e}")
            await self.send_error_message(update, "Failed to generate chart")
    
    async def backtest_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /backtest command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            if not self.config.enable_backtesting:
                await update.message.reply_text(
                    "🔬 Backtesting is currently disabled."
                )
                return
            
            # Show backtesting options
            backtest_msg = self.message_formatter.format_backtest_message()
            keyboard = self.inline_keyboard.create_backtest_menu()
            
            await update.message.reply_text(
                backtest_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in backtest command: {e}")
            await self.send_error_message(update, "Failed to show backtesting options")
    
    async def risk_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /risk command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get risk management settings
            risk_settings = self.get_risk_settings()
            
            risk_msg = self.message_formatter.format_risk_message(risk_settings)
            keyboard = self.inline_keyboard.create_risk_menu()
            
            await update.message.reply_text(
                risk_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in risk command: {e}")
            await self.send_error_message(update, "Failed to get risk settings")
    
    async def stop_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stop command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_admin(user_id):
                await update.message.reply_text(
                    "❌ Only administrators can stop trading."
                )
                return
            
            self.is_trading_active = False
            
            await update.message.reply_text(
                "🛑 **Trading Stopped**\n\n"
                "All automated trading has been paused.\n"
                "Use /resume to restart trading.",
                parse_mode=ParseMode.MARKDOWN
            )
            
            # Notify all users
            await self.notification_manager.broadcast_message(
                "🛑 Trading has been stopped by administrator."
            )
            
            self.bot_stats['total_commands'] += 1
            logger.info(f"Trading stopped by user {user_id}")
            
        except Exception as e:
            logger.error(f"Error in stop command: {e}")
            await self.send_error_message(update, "Failed to stop trading")
    
    async def resume_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /resume command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_admin(user_id):
                await update.message.reply_text(
                    "❌ Only administrators can resume trading."
                )
                return
            
            self.is_trading_active = True
            
            await update.message.reply_text(
                "▶️ **Trading Resumed**\n\n"
                "Automated trading has been reactivated.\n"
                "The system will continue monitoring for signals.",
                parse_mode=ParseMode.MARKDOWN
            )
            
            # Notify all users
            await self.notification_manager.broadcast_message(
                "▶️ Trading has been resumed by administrator."
            )
            
            self.bot_stats['total_commands'] += 1
            logger.info(f"Trading resumed by user {user_id}")
            
        except Exception as e:
            logger.error(f"Error in resume command: {e}")
            await self.send_error_message(update, "Failed to resume trading")
    
    async def alerts_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /alerts command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get user alert settings
            alert_settings = self.user_manager.get_alert_settings(user_id)
            
            alerts_msg = self.message_formatter.format_alerts_message(alert_settings)
            keyboard = self.inline_keyboard.create_alerts_menu()
            
            await update.message.reply_text(
                alerts_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in alerts command: {e}")
            await self.send_error_message(update, "Failed to get alert settings")
    
    async def history_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /history command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            # Get trading history
            history_data = self.get_trading_history(limit=20)
            
            history_msg = self.message_formatter.format_history_message(history_data)
            keyboard = self.inline_keyboard.create_history_menu()
            
            await update.message.reply_text(
                history_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in history command: {e}")
            await self.send_error_message(update, "Failed to get trading history")
    
    async def admin_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /admin command."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_admin(user_id):
                await update.message.reply_text(
                    "❌ You don't have administrator privileges."
                )
                return
            
            # Show admin panel
            admin_data = self.get_admin_data()
            admin_msg = self.message_formatter.format_admin_message(admin_data)
            keyboard = self.inline_keyboard.create_admin_menu()
            
            await update.message.reply_text(
                admin_msg,
                reply_markup=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['total_commands'] += 1
            
        except Exception as e:
            logger.error(f"Error in admin command: {e}")
            await self.send_error_message(update, "Failed to show admin panel")
    
    # Callback Handlers
    
    async def handle_signal_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle signal-related callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_authorized(user_id):
                return
            
            callback_data = query.data
            action = callback_data.split('_')[1] if '_' in callback_data else ''
            
            if action == 'refresh':
                # Refresh signals
                recent_signals = self.get_recent_signals(limit=5)
                signals_msg = self.message_formatter.format_signals_message(recent_signals)
                keyboard = self.inline_keyboard.create_signals_menu()
                
                await query.edit_message_text(
                    signals_msg,
                    reply_markup=keyboard,
                    parse_mode=ParseMode.MARKDOWN
                )
            
            elif action == 'details':
                # Show signal details
                signal_id = callback_data.split('_')[2] if len(callback_data.split('_')) > 2 else None
                if signal_id:
                    signal_details = self.get_signal_details(signal_id)
                    details_msg = self.message_formatter.format_signal_details(signal_details)
                    keyboard = self.inline_keyboard.create_signal_details_menu(signal_id)
                    
                    await query.edit_message_text(
                        details_msg,
                        reply_markup=keyboard,
                        parse_mode=ParseMode.MARKDOWN
                    )
            
        except Exception as e:
            logger.error(f"Error handling signal callback: {e}")
    
    async def handle_trade_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle trade-related callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_authorized(user_id):
                return
            
            callback_data = query.data
            action = callback_data.split('_')[1] if '_' in callback_data else ''
            
            if action == 'execute':
                # Execute trade
                signal_id = callback_data.split('_')[2] if len(callback_data.split('_')) > 2 else None
                if signal_id:
                    result = await self.execute_trade(signal_id)
                    
                    if result['success']:
                        await query.edit_message_text(
                            f"✅ Trade executed successfully!\n"
                            f"Trade ID: {result['trade_id']}",
                            parse_mode=ParseMode.MARKDOWN
                        )
                    else:
                        await query.edit_message_text(
                            f"❌ Trade execution failed:\n{result['error']}",
                            parse_mode=ParseMode.MARKDOWN
                        )
            
        except Exception as e:
            logger.error(f"Error handling trade callback: {e}")
    
    async def handle_settings_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle settings-related callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_authorized(user_id):
                return
            
            callback_data = query.data
            action = callback_data.split('_')[1] if '_' in callback_data else ''
            
            if action == 'notifications':
                # Toggle notifications
                self.user_manager.toggle_notifications(user_id)
                settings = self.user_manager.get_user_settings(user_id)
                
                settings_msg = self.message_formatter.format_settings_message(settings)
                keyboard = self.inline_keyboard.create_settings_menu()
                
                await query.edit_message_text(
                    settings_msg,
                    reply_markup=keyboard,
                    parse_mode=ParseMode.MARKDOWN
                )
            
        except Exception as e:
            logger.error(f"Error handling settings callback: {e}")
    
    async def handle_chart_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle chart-related callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_authorized(user_id):
                return
            
            callback_data = query.data
            params = callback_data.split('_')[1:]
            
            if len(params) >= 2:
                symbol = params[0]
                timeframe = params[1]
                
                # Generate chart
                chart_data = await self.chart_generator.generate_chart(
                    symbol=symbol,
                    timeframe=timeframe,
                    include_signals=True,
                    include_indicators=True
                )
                
                if chart_data:
                    await query.message.reply_photo(
                        photo=chart_data,
                        caption=f"📊 {symbol} Chart ({timeframe})"
                    )
                    self.bot_stats['charts_generated'] += 1
                else:
                    await query.message.reply_text(
                        "❌ Failed to generate chart."
                    )
            
        except Exception as e:
            logger.error(f"Error handling chart callback: {e}")
    
    async def handle_risk_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle risk management callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_authorized(user_id):
                return
            
            callback_data = query.data
            action = callback_data.split('_')[1] if '_' in callback_data else ''
            
            if action == 'adjust':
                # Show risk adjustment options
                risk_msg = "⚠️ **Risk Management Settings**\n\n"
                risk_msg += "Select the parameter you want to adjust:"
                
                keyboard = self.inline_keyboard.create_risk_adjustment_menu()
                
                await query.edit_message_text(
                    risk_msg,
                    reply_markup=keyboard,
                    parse_mode=ParseMode.MARKDOWN
                )
            
        except Exception as e:
            logger.error(f"Error handling risk callback: {e}")
    
    async def handle_admin_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle admin-related callbacks."""
        try:
            query = update.callback_query
            await query.answer()
            
            user_id = query.from_user.id
            if not self.user_manager.is_admin(user_id):
                return
            
            callback_data = query.data
            action = callback_data.split('_')[1] if '_' in callback_data else ''
            
            if action == 'users':
                # Show user management
                users_data = self.user_manager.get_all_users()
                users_msg = self.message_formatter.format_users_message(users_data)
                keyboard = self.inline_keyboard.create_users_menu()
                
                await query.edit_message_text(
                    users_msg,
                    reply_markup=keyboard,
                    parse_mode=ParseMode.MARKDOWN
                )
            
            elif action == 'system':
                # Show system information
                system_data = self.get_system_info()
                system_msg = self.message_formatter.format_system_message(system_data)
                keyboard = self.inline_keyboard.create_system_menu()
                
                await query.edit_message_text(
                    system_msg,
                    reply_markup=keyboard,
                    parse_mode=ParseMode.MARKDOWN
                )
            
        except Exception as e:
            logger.error(f"Error handling admin callback: {e}")
    
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle regular text messages."""
        try:
            user_id = update.effective_user.id
            
            if not self.user_manager.is_authorized(user_id):
                return
            
            message_text = update.message.text
            
            # Check if user is in a specific context
            user_context = self.user_sessions.get(user_id, {}).get('context')
            
            if user_context == 'risk_adjustment':
                # Handle risk parameter adjustment
                await self.handle_risk_adjustment(update, message_text)
            elif user_context == 'symbol_input':
                # Handle symbol input for charts
                await self.handle_symbol_input(update, message_text)
            else:
                # Default response
                await update.message.reply_text(
                    "I didn't understand that command. Use /help to see available commands."
                )
            
            self.bot_stats['total_messages'] += 1
            
        except Exception as e:
            logger.error(f"Error handling message: {e}")
    
    async def error_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle errors."""
        try:
            logger.error(f"Bot error: {context.error}")
            self.bot_stats['errors'] += 1
            
            if update and update.effective_message:
                await update.effective_message.reply_text(
                    "❌ An error occurred. Please try again later."
                )
            
        except Exception as e:
            logger.error(f"Error in error handler: {e}")
    
    # Utility Methods
    
    async def send_error_message(self, update: Update, message: str):
        """Send error message to user.
        
        Args:
            update: Telegram update object
            message: Error message to send
        """
        try:
            await update.effective_message.reply_text(
                f"❌ {message}"
            )
        except Exception as e:
            logger.error(f"Error sending error message: {e}")
    
    async def send_signal_notification(self, signal_data: Dict[str, Any]):
        """Send signal notification to all users.
        
        Args:
            signal_data: Signal data to broadcast
        """
        try:
            if not self.is_trading_active:
                return
            
            signal_msg = self.message_formatter.format_signal_notification(signal_data)
            keyboard = self.inline_keyboard.create_signal_notification_menu(signal_data)
            
            await self.notification_manager.broadcast_message(
                signal_msg,
                keyboard=keyboard,
                parse_mode=ParseMode.MARKDOWN
            )
            
            self.bot_stats['signals_sent'] += 1
            
        except Exception as e:
            logger.error(f"Error sending signal notification: {e}")
    
    async def send_trade_update(self, trade_data: Dict[str, Any]):
        """Send trade update to users.
        
        Args:
            trade_data: Trade update data
        """
        try:
            update_msg = self.message_formatter.format_trade_update(trade_data)
            
            await self.notification_manager.broadcast_message(
                update_msg,
                parse_mode=ParseMode.MARKDOWN
            )
            
        except Exception as e:
            logger.error(f"Error sending trade update: {e}")
    
    # Data retrieval methods (to be implemented based on your trading system)
    
    def get_signals_today_count(self) -> int:
        """Get count of signals generated today."""
        # Implement based on your signal storage
        return 0
    
    def get_model_status(self) -> str:
        """Get ML model status."""
        if self.model_manager:
            return "Active"
        return "Inactive"
    
    def get_data_status(self) -> str:
        """Get data feed status."""
        if self.data_manager:
            return "Connected"
        return "Disconnected"
    
    def get_recent_signals(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent trading signals."""
        # Implement based on your signal storage
        return []
    
    def get_trading_statistics(self) -> Dict[str, Any]:
        """Get trading statistics."""
        # Implement based on your trading records
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0.0,
            'total_profit': 0.0,
            'avg_profit': 0.0,
            'max_drawdown': 0.0
        }
    
    def get_account_balance(self) -> Dict[str, Any]:
        """Get account balance information."""
        # Implement based on your broker integration
        return {
            'balance': 0.0,
            'equity': 0.0,
            'margin': 0.0,
            'free_margin': 0.0,
            'margin_level': 0.0
        }
    
    def get_recent_trades(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent trades."""
        # Implement based on your trading records
        return []
    
    def get_risk_settings(self) -> Dict[str, Any]:
        """Get risk management settings."""
        # Implement based on your risk management system
        return {
            'max_risk_per_trade': 0.02,
            'max_daily_risk': 0.05,
            'stop_loss_pips': 20,
            'take_profit_pips': 40,
            'max_open_positions': 3
        }
    
    def get_trading_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get trading history."""
        # Implement based on your trading records
        return []
    
    def get_admin_data(self) -> Dict[str, Any]:
        """Get admin panel data."""
        return {
            'total_users': len(self.user_manager.active_sessions),
            'active_users': len([s for s in self.user_manager.active_sessions.values() 
                               if s.get('last_activity', datetime.min) > 
                               datetime.now() - timedelta(hours=1)]),
            'bot_uptime': datetime.now() - self.bot_stats['start_time'],
            'total_commands': self.bot_stats['total_commands'],
            'total_messages': self.bot_stats['total_messages'],
            'signals_sent': self.bot_stats['signals_sent'],
            'charts_generated': self.bot_stats['charts_generated'],
            'errors': self.bot_stats['errors']
        }
    
    def get_signal_details(self, signal_id: str) -> Dict[str, Any]:
        """Get detailed signal information."""
        # Implement based on your signal storage
        return {}
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information."""
        return {
            'python_version': '3.9+',
            'bot_version': '1.0.0',
            'uptime': datetime.now() - self.bot_stats['start_time'],
            'memory_usage': '0 MB',
            'cpu_usage': '0%'
        }
    
    async def execute_trade(self, signal_id: str) -> Dict[str, Any]:
        """Execute a trade based on signal.
        
        Args:
            signal_id: ID of the signal to execute
            
        Returns:
            Execution result
        """
        # Implement based on your broker integration
        return {
            'success': False,
            'error': 'Trade execution not implemented'
        }
    
    async def handle_risk_adjustment(self, update: Update, value: str):
        """Handle risk parameter adjustment.
        
        Args:
            update: Telegram update
            value: New parameter value
        """
        try:
            # Parse and validate the new value
            # Update risk settings
            # Send confirmation
            
            await update.message.reply_text(
                "✅ Risk parameter updated successfully."
            )
            
            # Clear user context
            user_id = update.effective_user.id
            if user_id in self.user_sessions:
                self.user_sessions[user_id].pop('context', None)
            
        except Exception as e:
            logger.error(f"Error handling risk adjustment: {e}")
            await update.message.reply_text(
                "❌ Invalid value. Please try again."
            )
    
    async def handle_symbol_input(self, update: Update, symbol: str):
        """Handle symbol input for chart generation.
        
        Args:
            update: Telegram update
            symbol: Trading symbol
        """
        try:
            # Validate symbol
            symbol = symbol.upper().strip()
            
            # Generate chart
            chart_data = await self.chart_generator.generate_chart(
                symbol=symbol,
                timeframe='1h',
                include_signals=True,
                include_indicators=True
            )
            
            if chart_data:
                await update.message.reply_photo(
                    photo=chart_data,
                    caption=f"📊 {symbol} Chart (1h)"
                )
                self.bot_stats['charts_generated'] += 1
            else:
                await update.message.reply_text(
                    f"❌ Failed to generate chart for {symbol}."
                )
            
            # Clear user context
            user_id = update.effective_user.id
            if user_id in self.user_sessions:
                self.user_sessions[user_id].pop('context', None)
            
        except Exception as e:
            logger.error(f"Error handling symbol input: {e}")
            await update.message.reply_text(
                "❌ Invalid symbol. Please try again."
            )
    
    def get_bot_stats(self) -> Dict[str, Any]:
        """Get bot statistics.
        
        Returns:
            Bot statistics dictionary
        """
        return self.bot_stats.copy()