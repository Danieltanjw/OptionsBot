#!/usr/bin/env python3
"""
Telegram Bot Utilities Module

This module provides utility functions for the Telegram bot including
message formatting, chart generation, data visualization, and helper functions.
"""

import io
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np

from ..signals.signal_generator import TradingSignal, SignalStrength
from ..models.model_manager import PredictionResult, ModelStatus
from ..indicators.technical_indicators import TechnicalIndicators

logger = logging.getLogger(__name__)

class BotUtils:
    """Utility functions for the Telegram bot"""
    
    @staticmethod
    def format_signal_message(signal: TradingSignal) -> str:
        """Format a trading signal into a readable message"""
        direction_emoji = "🟢" if signal.direction == "CALL" else "🔴"
        strength_emoji = {
            SignalStrength.WEAK: "🔸",
            SignalStrength.MODERATE: "🔶",
            SignalStrength.STRONG: "🔥",
            SignalStrength.VERY_STRONG: "⚡"
        }
        
        confidence_bar = "█" * int(signal.confidence * 10) + "░" * (10 - int(signal.confidence * 10))
        
        message = f"""
{direction_emoji} **{signal.symbol}** {strength_emoji.get(signal.strength, "🔸")}

📈 **Direction**: {signal.direction}
🎯 **Entry Price**: {signal.entry_price:.5f}
⏰ **Expiry Time**: {signal.expiry_time} minutes
📊 **Confidence**: {signal.confidence:.1%} {confidence_bar}
🔥 **Strength**: {signal.strength.value.title()}
💰 **Expected Return**: {signal.expected_return:.1%}
⚠️ **Risk Level**: {signal.risk_level.title()}

📋 **Analysis**:
{signal.reasoning}

🕐 *Generated at {signal.timestamp.strftime('%H:%M:%S')}*
        """
        
        return message
    
    @staticmethod
    def format_signals_summary(signals: List[TradingSignal]) -> str:
        """Format multiple signals into a summary message"""
        if not signals:
            return "❌ No trading signals available at the moment."
        
        summary = "📊 **Trading Signals Summary**\n\n"
        
        for i, signal in enumerate(signals, 1):
            direction_emoji = "🟢" if signal.direction == "CALL" else "🔴"
            summary += f"{i}. {direction_emoji} **{signal.symbol}** - {signal.direction} ({signal.confidence:.0%})\n"
        
        summary += f"\n🕐 *Updated: {datetime.now().strftime('%H:%M:%S')}*"
        return summary
    
    @staticmethod
    def format_model_status(status: Dict[str, Any]) -> str:
        """Format model status information"""
        status_text = "🤖 **ML Models Status**\n\n"
        
        if status.get('healthy', False):
            status_text += "✅ **Overall Status**: Healthy\n\n"
            
            models = status.get('models', {})
            for model_name, model_status in models.items():
                emoji = "✅" if model_status else "❌"
                status_text += f"{emoji} **{model_name.replace('_', ' ').title()}**: {'Active' if model_status else 'Inactive'}\n"
            
            performance = status.get('performance', {})
            if performance:
                status_text += "\n📈 **Performance Metrics**:\n"
                if 'accuracy' in performance:
                    status_text += f"• Accuracy: {performance['accuracy']}\n"
                if 'last_training' in performance:
                    status_text += f"• Last Training: {performance['last_training']}\n"
                if 'predictions_today' in performance:
                    status_text += f"• Predictions Today: {performance['predictions_today']}\n"
        else:
            status_text += "❌ **Overall Status**: Issues Detected\n\n"
            status_text += "Please check system logs for details."
        
        return status_text
    
    @staticmethod
    def format_market_overview(market_data: Dict[str, Any]) -> str:
        """Format market overview information"""
        overview = "🌍 **Market Overview**\n\n"
        
        if 'symbols' in market_data:
            for symbol, data in market_data['symbols'].items():
                price = data.get('price', 'N/A')
                change = data.get('change', 0)
                change_pct = data.get('change_percent', 0)
                
                trend_emoji = "📈" if change > 0 else "📉" if change < 0 else "➡️"
                
                overview += f"{trend_emoji} **{symbol}**: {price} ({change_pct:+.2f}%)\n"
        
        overview += f"\n🕐 *Last Updated: {datetime.now().strftime('%H:%M:%S')}*"
        return overview
    
    @staticmethod
    def format_performance_stats(stats: Dict[str, Any]) -> str:
        """Format performance statistics"""
        stats_text = "📊 **Performance Statistics**\n\n"
        
        if 'total_signals' in stats:
            stats_text += f"📈 **Total Signals**: {stats['total_signals']}\n"
        
        if 'accuracy' in stats:
            stats_text += f"🎯 **Accuracy**: {stats['accuracy']:.1%}\n"
        
        if 'win_rate' in stats:
            stats_text += f"🏆 **Win Rate**: {stats['win_rate']:.1%}\n"
        
        if 'avg_return' in stats:
            stats_text += f"💰 **Average Return**: {stats['avg_return']:.1%}\n"
        
        if 'best_pair' in stats:
            stats_text += f"⭐ **Best Performing Pair**: {stats['best_pair']}\n"
        
        if 'signals_today' in stats:
            stats_text += f"📅 **Signals Today**: {stats['signals_today']}\n"
        
        return stats_text
    
    @staticmethod
    def generate_price_chart(data: pd.DataFrame, symbol: str, 
                           signals: Optional[List[TradingSignal]] = None) -> io.BytesIO:
        """Generate a price chart with optional trading signals"""
        try:
            # Set up the plot style
            plt.style.use('dark_background')
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                         gridspec_kw={'height_ratios': [3, 1]})
            
            # Ensure data has datetime index
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # Plot candlestick chart
            BotUtils._plot_candlesticks(ax1, data)
            
            # Add technical indicators
            BotUtils._add_technical_indicators(ax1, data)
            
            # Add trading signals if provided
            if signals:
                BotUtils._add_signal_markers(ax1, data, signals)
            
            # Plot volume
            BotUtils._plot_volume(ax2, data)
            
            # Formatting
            ax1.set_title(f'{symbol} Price Chart', fontsize=16, fontweight='bold')
            ax1.set_ylabel('Price', fontsize=12)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc='upper left')
            
            ax2.set_ylabel('Volume', fontsize=12)
            ax2.set_xlabel('Time', fontsize=12)
            ax2.grid(True, alpha=0.3)
            
            # Format x-axis
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax2.xaxis.set_major_locator(mdates.HourLocator(interval=2))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            
            # Save to BytesIO
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            plt.close(fig)
            
            return img_buffer
            
        except Exception as e:
            logger.error(f"Error generating chart: {e}")
            plt.close('all')
            return None
    
    @staticmethod
    def _plot_candlesticks(ax, data: pd.DataFrame):
        """Plot candlestick chart"""
        # Calculate colors for candles
        colors = ['green' if close >= open_price else 'red' 
                 for close, open_price in zip(data['close'], data['open'])]
        
        # Plot wicks
        for i, (idx, row) in enumerate(data.iterrows()):
            ax.plot([idx, idx], [row['low'], row['high']], 
                   color='white', linewidth=0.5, alpha=0.8)
        
        # Plot candle bodies
        for i, (idx, row) in enumerate(data.iterrows()):
            body_height = abs(row['close'] - row['open'])
            bottom = min(row['close'], row['open'])
            
            ax.bar(idx, body_height, bottom=bottom, 
                  color=colors[i], alpha=0.8, width=0.6)
        
        # Plot closing price line
        ax.plot(data.index, data['close'], color='yellow', 
               linewidth=1, alpha=0.7, label='Close Price')
    
    @staticmethod
    def _add_technical_indicators(ax, data: pd.DataFrame):
        """Add technical indicators to the chart"""
        try:
            # Calculate moving averages
            if len(data) >= 20:
                ma20 = data['close'].rolling(window=20).mean()
                ax.plot(data.index, ma20, color='blue', 
                       linewidth=1, alpha=0.7, label='MA20')
            
            if len(data) >= 50:
                ma50 = data['close'].rolling(window=50).mean()
                ax.plot(data.index, ma50, color='orange', 
                       linewidth=1, alpha=0.7, label='MA50')
            
            # Calculate Bollinger Bands
            if len(data) >= 20:
                bb_period = 20
                bb_std = 2
                
                sma = data['close'].rolling(window=bb_period).mean()
                std = data['close'].rolling(window=bb_period).std()
                
                upper_band = sma + (std * bb_std)
                lower_band = sma - (std * bb_std)
                
                ax.plot(data.index, upper_band, color='purple', 
                       linewidth=1, alpha=0.5, linestyle='--', label='BB Upper')
                ax.plot(data.index, lower_band, color='purple', 
                       linewidth=1, alpha=0.5, linestyle='--', label='BB Lower')
                
                # Fill between bands
                ax.fill_between(data.index, upper_band, lower_band, 
                              color='purple', alpha=0.1)
        
        except Exception as e:
            logger.error(f"Error adding technical indicators: {e}")
    
    @staticmethod
    def _add_signal_markers(ax, data: pd.DataFrame, signals: List[TradingSignal]):
        """Add trading signal markers to the chart"""
        try:
            for signal in signals:
                # Find the closest timestamp in data
                signal_time = signal.timestamp
                closest_idx = data.index[data.index.get_indexer([signal_time], method='nearest')[0]]
                signal_price = signal.entry_price
                
                if signal.direction == "CALL":
                    ax.scatter(closest_idx, signal_price, color='green', 
                             marker='^', s=100, alpha=0.8, 
                             label='CALL Signal' if 'CALL Signal' not in [t.get_text() for t in ax.get_legend().get_texts()] else "")
                else:
                    ax.scatter(closest_idx, signal_price, color='red', 
                             marker='v', s=100, alpha=0.8,
                             label='PUT Signal' if 'PUT Signal' not in [t.get_text() for t in ax.get_legend().get_texts()] else "")
        
        except Exception as e:
            logger.error(f"Error adding signal markers: {e}")
    
    @staticmethod
    def _plot_volume(ax, data: pd.DataFrame):
        """Plot volume chart"""
        try:
            if 'volume' in data.columns:
                colors = ['green' if close >= open_price else 'red' 
                         for close, open_price in zip(data['close'], data['open'])]
                
                ax.bar(data.index, data['volume'], color=colors, alpha=0.6)
            else:
                # If no volume data, create a dummy volume chart
                dummy_volume = np.random.randint(1000, 10000, len(data))
                ax.bar(data.index, dummy_volume, color='gray', alpha=0.3)
                ax.text(0.5, 0.5, 'Volume data not available', 
                       transform=ax.transAxes, ha='center', va='center',
                       fontsize=12, alpha=0.7)
        
        except Exception as e:
            logger.error(f"Error plotting volume: {e}")
    
    @staticmethod
    def format_user_settings(settings: Dict[str, Any]) -> str:
        """Format user settings for display"""
        settings_text = "⚙️ **Your Current Settings**\n\n"
        
        if 'symbols' in settings:
            symbols_list = ', '.join(settings['symbols'])
            settings_text += f"📊 **Trading Symbols**: {symbols_list}\n"
        
        if 'timeframe' in settings:
            settings_text += f"⏰ **Timeframe**: {settings['timeframe']}\n"
        
        if 'risk_level' in settings:
            risk_emoji = {
                'low': '🟢',
                'medium': '🟡', 
                'high': '🔴'
            }
            emoji = risk_emoji.get(settings['risk_level'], '🟡')
            settings_text += f"🎯 **Risk Level**: {emoji} {settings['risk_level'].title()}\n"
        
        if 'notifications' in settings:
            notif_status = "🔔 Enabled" if settings['notifications'] else "🔕 Disabled"
            settings_text += f"📢 **Notifications**: {notif_status}\n"
        
        if 'last_activity' in settings:
            last_active = settings['last_activity'].strftime('%Y-%m-%d %H:%M:%S')
            settings_text += f"🕐 **Last Activity**: {last_active}\n"
        
        return settings_text
    
    @staticmethod
    def create_quick_reply_keyboard(options: List[Tuple[str, str]]) -> List[List[Dict]]:
        """Create a quick reply keyboard layout"""
        keyboard = []
        row = []
        
        for i, (text, callback_data) in enumerate(options):
            row.append({"text": text, "callback_data": callback_data})
            
            # Create new row every 2 buttons
            if (i + 1) % 2 == 0 or i == len(options) - 1:
                keyboard.append(row)
                row = []
        
        return keyboard
    
    @staticmethod
    def validate_symbol(symbol: str) -> bool:
        """Validate if a trading symbol is supported"""
        supported_symbols = [
            'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'NZDUSD',
            'EURGBP', 'EURJPY', 'GBPJPY', 'AUDJPY', 'CADJPY', 'NZDJPY',
            'EURCHF', 'GBPCHF', 'USDCHF', 'AUDCHF', 'CADCHF', 'NZDCHF'
        ]
        return symbol.upper() in supported_symbols
    
    @staticmethod
    def validate_timeframe(timeframe: str) -> bool:
        """Validate if a timeframe is supported"""
        supported_timeframes = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']
        return timeframe.lower() in supported_timeframes
    
    @staticmethod
    def format_error_message(error: Exception, context: str = "") -> str:
        """Format error messages for user display"""
        error_messages = {
            'ConnectionError': "🔌 Connection error. Please check your internet connection.",
            'TimeoutError': "⏰ Request timed out. Please try again later.",
            'ValueError': "❌ Invalid input provided. Please check your parameters.",
            'KeyError': "🔑 Required data not found. Please try again.",
            'FileNotFoundError': "📁 Required file not found. Please contact support."
        }
        
        error_type = type(error).__name__
        user_message = error_messages.get(error_type, "❌ An unexpected error occurred.")
        
        if context:
            user_message += f" Context: {context}"
        
        logger.error(f"Error in {context}: {error}")
        return user_message
    
    @staticmethod
    def calculate_signal_score(signal: TradingSignal) -> float:
        """Calculate a composite score for signal quality"""
        # Base score from confidence
        score = signal.confidence * 100
        
        # Adjust based on strength
        strength_multipliers = {
            SignalStrength.WEAK: 0.8,
            SignalStrength.MODERATE: 1.0,
            SignalStrength.STRONG: 1.2,
            SignalStrength.VERY_STRONG: 1.4
        }
        
        score *= strength_multipliers.get(signal.strength, 1.0)
        
        # Adjust based on expected return
        if signal.expected_return > 0.8:  # 80%+ return
            score *= 1.1
        elif signal.expected_return < 0.6:  # Less than 60% return
            score *= 0.9
        
        return min(score, 100)  # Cap at 100
    
    @staticmethod
    def get_risk_emoji(risk_level: str) -> str:
        """Get emoji for risk level"""
        risk_emojis = {
            'low': '🟢',
            'medium': '🟡',
            'high': '🔴',
            'very_high': '🚨'
        }
        return risk_emojis.get(risk_level.lower(), '🟡')
    
    @staticmethod
    def format_timestamp(timestamp: datetime) -> str:
        """Format timestamp for display"""
        now = datetime.now()
        diff = now - timestamp
        
        if diff.total_seconds() < 60:
            return "Just now"
        elif diff.total_seconds() < 3600:
            minutes = int(diff.total_seconds() / 60)
            return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
        elif diff.total_seconds() < 86400:
            hours = int(diff.total_seconds() / 3600)
            return f"{hours} hour{'s' if hours != 1 else ''} ago"
        else:
            return timestamp.strftime('%Y-%m-%d %H:%M')