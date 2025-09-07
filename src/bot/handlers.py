#!/usr/bin/env python3
"""
Telegram Bot Handlers Module

This module contains all the command and callback handlers for the Telegram bot.
It provides handlers for user commands, inline keyboards, and message processing.
"""

import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ContextTypes, ConversationHandler
from telegram.constants import ParseMode

from ..signals.signal_generator import SignalGenerator, TradingSignal
from ..models.model_manager import ModelManager
from ..data.market_data import MarketDataCollector
from ..config.settings import Settings

logger = logging.getLogger(__name__)

# Conversation states
SETTING_SYMBOL, SETTING_TIMEFRAME, SETTING_RISK = range(3)

class BotHandlers:
    """Telegram bot command and callback handlers"""
    
    def __init__(self, signal_generator: SignalGenerator, model_manager: ModelManager, 
                 market_data: MarketDataCollector, settings: Settings):
        self.signal_generator = signal_generator
        self.model_manager = model_manager
        self.market_data = market_data
        self.settings = settings
        self.user_sessions: Dict[int, Dict] = {}
        
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /start command"""
        user_id = update.effective_user.id
        username = update.effective_user.username or "User"
        
        # Initialize user session
        self.user_sessions[user_id] = {
            'username': username,
            'symbols': ['EURUSD', 'GBPUSD', 'USDJPY'],
            'timeframe': '1h',
            'risk_level': 'medium',
            'notifications': True,
            'last_activity': datetime.now()
        }
        
        welcome_text = f"""
🤖 **Welcome to OptionsBot, {username}!**

I'm your AI-powered trading assistant for binary options. Here's what I can do:

📊 **Market Analysis**
• Real-time price predictions using ML models
• Technical indicator analysis
• Support/resistance level identification
• Pattern recognition

🎯 **Trading Signals**
• High-probability trade setups
• Entry points and expiry times
• Risk assessment and confidence levels
• Multi-timeframe analysis

⚙️ **Features**
• Customizable watchlists
• Risk management tools
• Performance tracking
• Real-time notifications

**Quick Start:**
• Use /signals to get current trading opportunities
• Use /status to check system health
• Use /settings to customize your preferences
• Use /help for detailed command list

*Ready to start trading smarter? Let's go!* 🚀
        """
        
        keyboard = [
            [InlineKeyboardButton("📊 Get Signals", callback_data="get_signals")],
            [InlineKeyboardButton("⚙️ Settings", callback_data="settings"),
             InlineKeyboardButton("📈 Status", callback_data="status")],
            [InlineKeyboardButton("❓ Help", callback_data="help")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            welcome_text,
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=reply_markup
        )
        
        logger.info(f"User {user_id} ({username}) started the bot")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /help command"""
        help_text = """
🤖 **OptionsBot Commands**

**📊 Trading Commands:**
• `/signals` - Get current trading signals
• `/analyze [SYMBOL]` - Analyze specific currency pair
• `/watchlist` - Manage your watchlist
• `/performance` - View trading performance

**⚙️ Configuration:**
• `/settings` - Configure bot preferences
• `/symbols` - Set trading symbols
• `/timeframe` - Set analysis timeframe
• `/risk` - Set risk management level

**📈 Information:**
• `/status` - Check system status
• `/stats` - View system statistics
• `/models` - Check ML model status
• `/market` - Current market overview

**🔧 Utility:**
• `/start` - Restart the bot
• `/help` - Show this help message
• `/about` - About OptionsBot

**💡 Tips:**
• Use inline buttons for quick actions
• Set up notifications for important signals
• Regularly check model performance
• Adjust risk settings based on market conditions

*Need more help? Contact support!*
        """
        
        await update.message.reply_text(
            help_text,
            parse_mode=ParseMode.MARKDOWN
        )
    
    async def signals_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /signals command"""
        user_id = update.effective_user.id
        
        if user_id not in self.user_sessions:
            await update.message.reply_text(
                "Please start the bot first with /start"
            )
            return
        
        # Show loading message
        loading_msg = await update.message.reply_text(
            "🔄 Analyzing markets and generating signals..."
        )
        
        try:
            user_symbols = self.user_sessions[user_id]['symbols']
            timeframe = self.user_sessions[user_id]['timeframe']
            
            signals_text = "📊 **Current Trading Signals**\n\n"
            
            for symbol in user_symbols:
                try:
                    # Get market data
                    data = await self.market_data.get_data(symbol, timeframe, limit=100)
                    
                    if data is not None and len(data) > 0:
                        # Generate signal
                        signal = await self.signal_generator.generate_signal(
                            symbol, data, timeframe
                        )
                        
                        if signal:
                            signals_text += self._format_signal(signal)
                        else:
                            signals_text += f"❌ **{symbol}**: No clear signal\n\n"
                    else:
                        signals_text += f"⚠️ **{symbol}**: Data unavailable\n\n"
                        
                except Exception as e:
                    logger.error(f"Error generating signal for {symbol}: {e}")
                    signals_text += f"❌ **{symbol}**: Analysis error\n\n"
            
            # Add timestamp
            signals_text += f"🕐 *Updated: {datetime.now().strftime('%H:%M:%S')}*"
            
            # Create refresh button
            keyboard = [
                [InlineKeyboardButton("🔄 Refresh", callback_data="refresh_signals")],
                [InlineKeyboardButton("⚙️ Settings", callback_data="settings")]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            await loading_msg.edit_text(
                signals_text,
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup
            )
            
        except Exception as e:
            logger.error(f"Error in signals command: {e}")
            await loading_msg.edit_text(
                "❌ Error generating signals. Please try again later."
            )
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /status command"""
        try:
            # Check system components
            model_status = await self.model_manager.health_check()
            data_status = self.market_data.is_connected()
            
            status_text = "📈 **System Status**\n\n"
            
            # Model Manager Status
            if model_status['healthy']:
                status_text += "✅ **ML Models**: Operational\n"
                status_text += f"   • LSTM: {'✅' if model_status['models']['lstm'] else '❌'}\n"
                status_text += f"   • Random Forest: {'✅' if model_status['models']['random_forest'] else '❌'}\n"
                status_text += f"   • Gradient Boosting: {'✅' if model_status['models']['gradient_boosting'] else '❌'}\n"
            else:
                status_text += "❌ **ML Models**: Issues detected\n"
            
            # Data Connection Status
            status_text += f"{'✅' if data_status else '❌'} **Market Data**: {'Connected' if data_status else 'Disconnected'}\n"
            
            # Signal Generator Status
            status_text += "✅ **Signal Generator**: Active\n"
            
            # System Performance
            status_text += "\n📊 **Performance Metrics**\n"
            if model_status['healthy']:
                performance = model_status.get('performance', {})
                status_text += f"• Prediction Accuracy: {performance.get('accuracy', 'N/A')}\n"
                status_text += f"• Last Training: {performance.get('last_training', 'N/A')}\n"
            
            # Active Users
            active_users = len([u for u in self.user_sessions.values() 
                              if (datetime.now() - u['last_activity']).seconds < 3600])
            status_text += f"• Active Users: {active_users}\n"
            
            status_text += f"\n🕐 *Last Updated: {datetime.now().strftime('%H:%M:%S')}*"
            
            keyboard = [
                [InlineKeyboardButton("🔄 Refresh", callback_data="refresh_status")]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            await update.message.reply_text(
                status_text,
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup
            )
            
        except Exception as e:
            logger.error(f"Error in status command: {e}")
            await update.message.reply_text(
                "❌ Error checking system status. Please try again later."
            )
    
    async def settings_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /settings command"""
        user_id = update.effective_user.id
        
        if user_id not in self.user_sessions:
            await update.message.reply_text(
                "Please start the bot first with /start"
            )
            return
        
        user_settings = self.user_sessions[user_id]
        
        settings_text = f"""
⚙️ **Your Settings**

📊 **Trading Symbols**: {', '.join(user_settings['symbols'])}
⏰ **Timeframe**: {user_settings['timeframe']}
🎯 **Risk Level**: {user_settings['risk_level'].title()}
🔔 **Notifications**: {'Enabled' if user_settings['notifications'] else 'Disabled'}

*Click below to modify settings:*
        """
        
        keyboard = [
            [InlineKeyboardButton("📊 Change Symbols", callback_data="set_symbols")],
            [InlineKeyboardButton("⏰ Change Timeframe", callback_data="set_timeframe")],
            [InlineKeyboardButton("🎯 Change Risk Level", callback_data="set_risk")],
            [InlineKeyboardButton("🔔 Toggle Notifications", callback_data="toggle_notifications")],
            [InlineKeyboardButton("🔙 Back to Menu", callback_data="main_menu")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            settings_text,
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=reply_markup
        )
    
    async def analyze_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle /analyze command"""
        if not context.args:
            await update.message.reply_text(
                "Please specify a symbol. Example: `/analyze EURUSD`",
                parse_mode=ParseMode.MARKDOWN
            )
            return
        
        symbol = context.args[0].upper()
        
        loading_msg = await update.message.reply_text(
            f"🔍 Analyzing {symbol}..."
        )
        
        try:
            # Get market data
            data = await self.market_data.get_data(symbol, '1h', limit=200)
            
            if data is None or len(data) == 0:
                await loading_msg.edit_text(
                    f"❌ No data available for {symbol}"
                )
                return
            
            # Generate detailed analysis
            signal = await self.signal_generator.generate_signal(symbol, data, '1h')
            
            if signal:
                analysis_text = self._format_detailed_analysis(signal, symbol)
            else:
                analysis_text = f"❌ Unable to analyze {symbol} at this time"
            
            await loading_msg.edit_text(
                analysis_text,
                parse_mode=ParseMode.MARKDOWN
            )
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
            await loading_msg.edit_text(
                f"❌ Error analyzing {symbol}. Please try again later."
            )
    
    async def button_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle inline keyboard button callbacks"""
        query = update.callback_query
        await query.answer()
        
        user_id = query.from_user.id
        data = query.data
        
        # Update user activity
        if user_id in self.user_sessions:
            self.user_sessions[user_id]['last_activity'] = datetime.now()
        
        if data == "get_signals":
            await self._handle_get_signals_callback(query)
        elif data == "refresh_signals":
            await self._handle_refresh_signals_callback(query)
        elif data == "status":
            await self._handle_status_callback(query)
        elif data == "refresh_status":
            await self._handle_refresh_status_callback(query)
        elif data == "settings":
            await self._handle_settings_callback(query)
        elif data == "help":
            await self._handle_help_callback(query)
        elif data == "main_menu":
            await self._handle_main_menu_callback(query)
        elif data.startswith("set_"):
            await self._handle_setting_change_callback(query, data)
        elif data == "toggle_notifications":
            await self._handle_toggle_notifications_callback(query)
    
    def _format_signal(self, signal: TradingSignal) -> str:
        """Format a trading signal for display"""
        direction_emoji = "🟢" if signal.direction == "CALL" else "🔴"
        confidence_bar = "█" * int(signal.confidence * 10) + "░" * (10 - int(signal.confidence * 10))
        
        signal_text = f"""
{direction_emoji} **{signal.symbol}**
📈 Direction: **{signal.direction}**
🎯 Entry: **{signal.entry_price:.5f}**
⏰ Expiry: **{signal.expiry_time} min**
📊 Confidence: **{signal.confidence:.1%}** {confidence_bar}
🔥 Strength: **{signal.strength.value.title()}**
💰 Expected Return: **{signal.expected_return:.1%}**

📋 **Reasoning:**
{signal.reasoning}

"""
        return signal_text
    
    def _format_detailed_analysis(self, signal: TradingSignal, symbol: str) -> str:
        """Format detailed analysis for a symbol"""
        direction_emoji = "🟢" if signal.direction == "CALL" else "🔴"
        
        analysis_text = f"""
🔍 **Detailed Analysis: {symbol}**

{direction_emoji} **Signal**: {signal.direction}
🎯 **Entry Price**: {signal.entry_price:.5f}
⏰ **Recommended Expiry**: {signal.expiry_time} minutes
📊 **Confidence Level**: {signal.confidence:.1%}
🔥 **Signal Strength**: {signal.strength.value.title()}
💰 **Expected Return**: {signal.expected_return:.1%}
⚠️ **Risk Level**: {signal.risk_level}

📈 **Technical Analysis**:
{signal.reasoning}

🕐 *Analysis Time: {datetime.now().strftime('%H:%M:%S')}*
        """
        
        return analysis_text
    
    async def _handle_get_signals_callback(self, query) -> None:
        """Handle get signals callback"""
        # Simulate the signals command
        fake_update = type('obj', (object,), {
            'message': query.message,
            'effective_user': query.from_user
        })
        fake_context = type('obj', (object,), {})
        
        await self.signals_command(fake_update, fake_context)
    
    async def _handle_refresh_signals_callback(self, query) -> None:
        """Handle refresh signals callback"""
        await query.edit_message_text(
            "🔄 Refreshing signals..."
        )
        await self._handle_get_signals_callback(query)
    
    async def _handle_status_callback(self, query) -> None:
        """Handle status callback"""
        fake_update = type('obj', (object,), {
            'message': query.message,
            'effective_user': query.from_user
        })
        fake_context = type('obj', (object,), {})
        
        await self.status_command(fake_update, fake_context)
    
    async def _handle_refresh_status_callback(self, query) -> None:
        """Handle refresh status callback"""
        await query.edit_message_text(
            "🔄 Refreshing status..."
        )
        await self._handle_status_callback(query)
    
    async def _handle_settings_callback(self, query) -> None:
        """Handle settings callback"""
        fake_update = type('obj', (object,), {
            'message': query.message,
            'effective_user': query.from_user
        })
        fake_context = type('obj', (object,), {})
        
        await self.settings_command(fake_update, fake_context)
    
    async def _handle_help_callback(self, query) -> None:
        """Handle help callback"""
        fake_update = type('obj', (object,), {
            'message': query.message,
            'effective_user': query.from_user
        })
        fake_context = type('obj', (object,), {})
        
        await self.help_command(fake_update, fake_context)
    
    async def _handle_main_menu_callback(self, query) -> None:
        """Handle main menu callback"""
        keyboard = [
            [InlineKeyboardButton("📊 Get Signals", callback_data="get_signals")],
            [InlineKeyboardButton("⚙️ Settings", callback_data="settings"),
             InlineKeyboardButton("📈 Status", callback_data="status")],
            [InlineKeyboardButton("❓ Help", callback_data="help")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await query.edit_message_text(
            "🤖 **OptionsBot Main Menu**\n\nChoose an option:",
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=reply_markup
        )
    
    async def _handle_setting_change_callback(self, query, data: str) -> None:
        """Handle setting change callbacks"""
        user_id = query.from_user.id
        
        if data == "set_symbols":
            keyboard = [
                [InlineKeyboardButton("EURUSD", callback_data="symbol_EURUSD"),
                 InlineKeyboardButton("GBPUSD", callback_data="symbol_GBPUSD")],
                [InlineKeyboardButton("USDJPY", callback_data="symbol_USDJPY"),
                 InlineKeyboardButton("AUDUSD", callback_data="symbol_AUDUSD")],
                [InlineKeyboardButton("USDCAD", callback_data="symbol_USDCAD"),
                 InlineKeyboardButton("NZDUSD", callback_data="symbol_NZDUSD")],
                [InlineKeyboardButton("🔙 Back", callback_data="settings")]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            await query.edit_message_text(
                "📊 **Select Trading Symbols**\n\nChoose symbols to monitor:",
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup
            )
        
        elif data == "set_timeframe":
            keyboard = [
                [InlineKeyboardButton("1 Minute", callback_data="timeframe_1m"),
                 InlineKeyboardButton("5 Minutes", callback_data="timeframe_5m")],
                [InlineKeyboardButton("15 Minutes", callback_data="timeframe_15m"),
                 InlineKeyboardButton("1 Hour", callback_data="timeframe_1h")],
                [InlineKeyboardButton("4 Hours", callback_data="timeframe_4h"),
                 InlineKeyboardButton("1 Day", callback_data="timeframe_1d")],
                [InlineKeyboardButton("🔙 Back", callback_data="settings")]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            await query.edit_message_text(
                "⏰ **Select Timeframe**\n\nChoose analysis timeframe:",
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup
            )
        
        elif data == "set_risk":
            keyboard = [
                [InlineKeyboardButton("🟢 Low Risk", callback_data="risk_low")],
                [InlineKeyboardButton("🟡 Medium Risk", callback_data="risk_medium")],
                [InlineKeyboardButton("🔴 High Risk", callback_data="risk_high")],
                [InlineKeyboardButton("🔙 Back", callback_data="settings")]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            await query.edit_message_text(
                "🎯 **Select Risk Level**\n\nChoose your risk tolerance:",
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup
            )
    
    async def _handle_toggle_notifications_callback(self, query) -> None:
        """Handle toggle notifications callback"""
        user_id = query.from_user.id
        
        if user_id in self.user_sessions:
            current_state = self.user_sessions[user_id]['notifications']
            self.user_sessions[user_id]['notifications'] = not current_state
            
            status = "enabled" if not current_state else "disabled"
            await query.edit_message_text(
                f"🔔 Notifications have been **{status}**",
                parse_mode=ParseMode.MARKDOWN
            )
            
            # Return to settings after 2 seconds
            await asyncio.sleep(2)
            await self._handle_settings_callback(query)
    
    async def error_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle errors"""
        logger.error(f"Update {update} caused error {context.error}")
        
        if update and update.effective_message:
            await update.effective_message.reply_text(
                "❌ An error occurred. Please try again later."
            )