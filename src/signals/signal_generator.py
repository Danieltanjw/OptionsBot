"""Signal generator combining ML predictions with technical indicators."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta
from loguru import logger

from ..models.model_manager import ModelManager, PredictionResult
from ..indicators.technical_indicators import TechnicalIndicators, IndicatorResult
from ..indicators.pattern_recognition import PatternRecognition, PatternResult
from ..indicators.support_resistance import SupportResistance, SRAnalysis


class SignalStrength(Enum):
    """Signal strength levels."""
    VERY_WEAK = 1
    WEAK = 2
    MODERATE = 3
    STRONG = 4
    VERY_STRONG = 5


@dataclass
class TradingSignal:
    """Container for trading signal with metadata."""
    signal: str  # 'BUY', 'SELL', 'HOLD'
    confidence: float  # 0.0 to 1.0
    strength: SignalStrength
    probability: Dict[str, float]  # {'BUY': 0.x, 'SELL': 0.y, 'HOLD': 0.z}
    
    # Component signals
    ml_prediction: Optional[PredictionResult] = None
    technical_indicators: Optional[IndicatorResult] = None
    pattern_analysis: Optional[PatternResult] = None
    support_resistance: Optional[SRAnalysis] = None
    
    # Signal details
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    expiry_time: Optional[datetime] = None
    risk_reward_ratio: Optional[float] = None
    
    # Metadata
    timestamp: datetime = None
    timeframe: str = '1h'
    symbol: str = 'EURUSD'
    reasoning: List[str] = None
    warnings: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.reasoning is None:
            self.reasoning = []
        if self.warnings is None:
            self.warnings = []
        if self.metadata is None:
            self.metadata = {}


class SignalGenerator:
    """Generator for trading signals combining multiple analysis methods."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize SignalGenerator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default configuration
        self.default_config = {
            # Signal generation
            'signal_threshold': 0.6,  # Minimum confidence for signal
            'ml_weight': 0.4,  # Weight for ML predictions
            'technical_weight': 0.3,  # Weight for technical indicators
            'pattern_weight': 0.2,  # Weight for pattern recognition
            'sr_weight': 0.1,  # Weight for support/resistance
            
            # Signal filtering
            'min_confluence': 2,  # Minimum number of agreeing signals
            'max_conflicting_signals': 1,  # Maximum conflicting signals allowed
            'trend_confirmation_required': True,
            'volume_confirmation_required': False,
            
            # Risk management
            'default_stop_loss_pct': 0.02,  # 2% stop loss
            'default_take_profit_pct': 0.04,  # 4% take profit (2:1 RR)
            'min_risk_reward_ratio': 1.5,
            'max_risk_per_trade': 0.02,  # 2% of account
            
            # Timeframes
            'primary_timeframe': '1h',
            'confirmation_timeframes': ['15m', '4h'],
            'signal_expiry_minutes': 60,
            
            # Market conditions
            'avoid_news_events': True,
            'news_buffer_minutes': 30,
            'market_hours_only': False,
            'volatility_filter': True,
            'max_spread_pips': 3,
            
            # Signal strength calculation
            'strength_thresholds': {
                'very_weak': 0.3,
                'weak': 0.5,
                'moderate': 0.65,
                'strong': 0.8,
                'very_strong': 0.9
            },
            
            # Advanced features
            'adaptive_thresholds': True,
            'market_regime_detection': True,
            'correlation_analysis': True,
            'sentiment_analysis': False,
            'multi_timeframe_analysis': True,
            'signal_persistence_check': True,
            'false_signal_learning': True
        }
        
        # Merge with provided config
        for key, value in self.default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        # Initialize components
        self.model_manager = None  # Will be set externally
        self.technical_indicators = TechnicalIndicators()
        self.pattern_recognition = PatternRecognition()
        self.support_resistance = SupportResistance()
        
        # State tracking
        self.signal_history = []
        self.performance_metrics = {
            'total_signals': 0,
            'correct_signals': 0,
            'false_signals': 0,
            'accuracy': 0.0,
            'avg_confidence': 0.0,
            'strength_distribution': {strength: 0 for strength in SignalStrength}
        }
        
        # Market regime tracking
        self.current_market_regime = 'normal'  # 'trending', 'ranging', 'volatile', 'normal'
        self.regime_confidence = 0.5
        
        logger.info("SignalGenerator initialized")
    
    def set_model_manager(self, model_manager: ModelManager):
        """Set the model manager for ML predictions.
        
        Args:
            model_manager: ModelManager instance
        """
        self.model_manager = model_manager
        logger.info("Model manager set for signal generation")
    
    def generate_signal(self, market_data: pd.DataFrame, symbol: str = 'EURUSD') -> TradingSignal:
        """Generate trading signal from market data.
        
        Args:
            market_data: Market data DataFrame with OHLCV
            symbol: Trading symbol
            
        Returns:
            TradingSignal with analysis results
        """
        try:
            logger.debug(f"Generating signal for {symbol}")
            
            if market_data.empty or len(market_data) < 50:
                logger.warning("Insufficient market data for signal generation")
                return self._create_hold_signal(symbol, "Insufficient data")
            
            # Get current price
            current_price = float(market_data['close'].iloc[-1])
            
            # 1. Get ML prediction
            ml_prediction = None
            if self.model_manager:
                try:
                    ml_prediction = self.model_manager.predict(market_data)
                except Exception as e:
                    logger.error(f"Error getting ML prediction: {e}")
            
            # 2. Calculate technical indicators
            technical_result = self.technical_indicators.calculate_all(market_data)
            
            # 3. Perform pattern recognition
            pattern_result = self.pattern_recognition.analyze_patterns(market_data)
            
            # 4. Analyze support/resistance
            sr_analysis = self.support_resistance.analyze(market_data)
            
            # 5. Detect market regime
            self._update_market_regime(market_data, technical_result)
            
            # 6. Combine signals
            combined_signal = self._combine_signals(
                ml_prediction=ml_prediction,
                technical_indicators=technical_result,
                pattern_analysis=pattern_result,
                support_resistance=sr_analysis,
                current_price=current_price
            )
            
            # 7. Apply filters and validation
            validated_signal = self._validate_signal(
                combined_signal, market_data, current_price
            )
            
            # 8. Calculate risk management levels
            validated_signal = self._calculate_risk_levels(
                validated_signal, current_price, sr_analysis
            )
            
            # 9. Set expiry time
            validated_signal.expiry_time = datetime.now() + timedelta(
                minutes=self.config['signal_expiry_minutes']
            )
            
            # 10. Store signal in history
            self.signal_history.append(validated_signal)
            
            # Limit history size
            if len(self.signal_history) > 1000:
                self.signal_history = self.signal_history[-1000:]
            
            # Update performance metrics
            self._update_performance_metrics(validated_signal)
            
            logger.info(f"Generated {validated_signal.signal} signal for {symbol} "
                       f"(confidence: {validated_signal.confidence:.3f}, "
                       f"strength: {validated_signal.strength.name})")
            
            return validated_signal
            
        except Exception as e:
            logger.error(f"Error generating signal: {e}")
            return self._create_hold_signal(symbol, f"Error: {str(e)}")
    
    def _combine_signals(self, ml_prediction: Optional[PredictionResult],
                        technical_indicators: IndicatorResult,
                        pattern_analysis: PatternResult,
                        support_resistance: SRAnalysis,
                        current_price: float) -> TradingSignal:
        """Combine signals from different analysis methods.
        
        Args:
            ml_prediction: ML model prediction
            technical_indicators: Technical indicator results
            pattern_analysis: Pattern recognition results
            support_resistance: Support/resistance analysis
            current_price: Current market price
            
        Returns:
            Combined TradingSignal
        """
        try:
            # Initialize signal components
            signals = []
            confidences = []
            weights = []
            reasoning = []
            warnings = []
            
            # 1. ML Prediction Signal
            if ml_prediction and ml_prediction.confidence > 0.3:
                ml_signal = ml_prediction.signal
                ml_confidence = ml_prediction.confidence
                
                signals.append(ml_signal)
                confidences.append(ml_confidence)
                weights.append(self.config['ml_weight'])
                
                reasoning.append(f"ML model predicts {ml_signal} with {ml_confidence:.3f} confidence")
                
                if ml_confidence < 0.5:
                    warnings.append("ML prediction confidence is low")
            
            # 2. Technical Indicators Signal
            if technical_indicators:
                tech_signal = technical_indicators.overall_signal
                tech_confidence = technical_indicators.signal_strength
                
                if tech_confidence > 0.3:
                    signals.append(tech_signal)
                    confidences.append(tech_confidence)
                    weights.append(self.config['technical_weight'])
                    
                    reasoning.append(f"Technical indicators suggest {tech_signal} "
                                   f"(strength: {tech_confidence:.3f})")
                    
                    # Add specific indicator reasoning
                    strong_indicators = []
                    for indicator, value in technical_indicators.signals.items():
                        if abs(value) > 0.6:
                            direction = 'bullish' if value > 0 else 'bearish'
                            strong_indicators.append(f"{indicator} is {direction}")
                    
                    if strong_indicators:
                        reasoning.extend(strong_indicators[:3])  # Limit to top 3
            
            # 3. Pattern Recognition Signal
            if pattern_analysis and pattern_analysis.patterns:
                # Get strongest pattern
                strongest_pattern = max(pattern_analysis.patterns, 
                                      key=lambda p: p.confidence)
                
                if strongest_pattern.confidence > 0.4:
                    pattern_signal = strongest_pattern.signal
                    pattern_confidence = strongest_pattern.confidence
                    
                    signals.append(pattern_signal)
                    confidences.append(pattern_confidence)
                    weights.append(self.config['pattern_weight'])
                    
                    reasoning.append(f"Pattern: {strongest_pattern.pattern_type} "
                                   f"suggests {pattern_signal} "
                                   f"(confidence: {pattern_confidence:.3f})")
            
            # 4. Support/Resistance Signal
            if support_resistance and support_resistance.signal:
                sr_signal = support_resistance.signal
                sr_confidence = support_resistance.confidence
                
                if sr_confidence > 0.3:
                    signals.append(sr_signal)
                    confidences.append(sr_confidence)
                    weights.append(self.config['sr_weight'])
                    
                    reasoning.append(f"Price near {support_resistance.signal_reason}, "
                                   f"suggesting {sr_signal}")
                    
                    # Add risk/reward context
                    if support_resistance.risk_reward_ratio:
                        reasoning.append(f"Risk/Reward ratio: "
                                       f"{support_resistance.risk_reward_ratio:.2f}")
            
            # Check for minimum confluence
            if len(signals) < self.config['min_confluence']:
                reasoning.append(f"Insufficient signal confluence ({len(signals)} signals)")
                return self._create_hold_signal(
                    reasoning=reasoning,
                    ml_prediction=ml_prediction,
                    technical_indicators=technical_indicators,
                    pattern_analysis=pattern_analysis,
                    support_resistance=support_resistance
                )
            
            # Calculate weighted signal
            signal_scores = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
            total_weight = 0.0
            
            for signal, confidence, weight in zip(signals, confidences, weights):
                weighted_confidence = confidence * weight
                signal_scores[signal] += weighted_confidence
                total_weight += weight
            
            # Normalize scores
            if total_weight > 0:
                for signal in signal_scores:
                    signal_scores[signal] /= total_weight
            
            # Determine final signal
            final_signal = max(signal_scores, key=signal_scores.get)
            final_confidence = signal_scores[final_signal]
            
            # Check for conflicting signals
            conflicting_count = sum(1 for s in signals if s != final_signal and s != 'HOLD')
            if conflicting_count > self.config['max_conflicting_signals']:
                warnings.append(f"High signal conflict detected ({conflicting_count} conflicting)")
                final_confidence *= 0.7  # Reduce confidence due to conflict
            
            # Apply signal threshold
            if final_confidence < self.config['signal_threshold']:
                final_signal = 'HOLD'
                reasoning.append(f"Signal confidence {final_confidence:.3f} below threshold "
                               f"{self.config['signal_threshold']}")
            
            # Calculate signal strength
            strength = self._calculate_signal_strength(final_confidence)
            
            # Create probability distribution
            probability = {
                'BUY': signal_scores['BUY'],
                'SELL': signal_scores['SELL'],
                'HOLD': signal_scores['HOLD']
            }
            
            # Normalize probabilities
            total_prob = sum(probability.values())
            if total_prob > 0:
                probability = {k: v / total_prob for k, v in probability.items()}
            else:
                probability = {'BUY': 0.33, 'SELL': 0.33, 'HOLD': 0.34}
            
            return TradingSignal(
                signal=final_signal,
                confidence=final_confidence,
                strength=strength,
                probability=probability,
                ml_prediction=ml_prediction,
                technical_indicators=technical_indicators,
                pattern_analysis=pattern_analysis,
                support_resistance=support_resistance,
                reasoning=reasoning,
                warnings=warnings,
                metadata={
                    'signal_count': len(signals),
                    'conflicting_signals': conflicting_count,
                    'market_regime': self.current_market_regime,
                    'regime_confidence': self.regime_confidence
                }
            )
            
        except Exception as e:
            logger.error(f"Error combining signals: {e}")
            return self._create_hold_signal(reasoning=[f"Error combining signals: {str(e)}"])
    
    def _validate_signal(self, signal: TradingSignal, market_data: pd.DataFrame, 
                        current_price: float) -> TradingSignal:
        """Validate and filter the generated signal.
        
        Args:
            signal: Generated trading signal
            market_data: Market data for validation
            current_price: Current market price
            
        Returns:
            Validated trading signal
        """
        try:
            # 1. Trend confirmation
            if self.config['trend_confirmation_required'] and signal.signal != 'HOLD':
                trend_confirmed = self._check_trend_confirmation(
                    signal, market_data, signal.technical_indicators
                )
                
                if not trend_confirmed:
                    signal.warnings.append("Signal against major trend")
                    signal.confidence *= 0.8
                    
                    if signal.confidence < self.config['signal_threshold']:
                        signal.signal = 'HOLD'
                        signal.reasoning.append("Signal invalidated due to trend conflict")
            
            # 2. Volume confirmation
            if self.config['volume_confirmation_required'] and signal.signal != 'HOLD':
                volume_confirmed = self._check_volume_confirmation(signal, market_data)
                
                if not volume_confirmed:
                    signal.warnings.append("Insufficient volume confirmation")
                    signal.confidence *= 0.9
            
            # 3. Volatility filter
            if self.config['volatility_filter']:
                volatility_ok = self._check_volatility_filter(market_data)
                
                if not volatility_ok:
                    signal.warnings.append("High volatility detected")
                    signal.confidence *= 0.85
            
            # 4. Market hours check
            if self.config['market_hours_only']:
                in_market_hours = self._check_market_hours()
                
                if not in_market_hours:
                    signal.warnings.append("Outside market hours")
                    signal.signal = 'HOLD'
                    signal.reasoning.append("Trading outside market hours")
            
            # 5. News events check
            if self.config['avoid_news_events']:
                near_news = self._check_news_events()
                
                if near_news:
                    signal.warnings.append("Near high-impact news event")
                    signal.confidence *= 0.7
                    
                    if signal.confidence < self.config['signal_threshold']:
                        signal.signal = 'HOLD'
                        signal.reasoning.append("Signal avoided due to news event")
            
            # 6. Signal persistence check
            if self.config['signal_persistence_check']:
                persistent = self._check_signal_persistence(signal)
                
                if not persistent:
                    signal.warnings.append("Signal lacks persistence")
                    signal.confidence *= 0.9
            
            # 7. Recalculate strength after validation
            signal.strength = self._calculate_signal_strength(signal.confidence)
            
            return signal
            
        except Exception as e:
            logger.error(f"Error validating signal: {e}")
            signal.warnings.append(f"Validation error: {str(e)}")
            return signal
    
    def _calculate_risk_levels(self, signal: TradingSignal, current_price: float,
                              sr_analysis: Optional[SRAnalysis]) -> TradingSignal:
        """Calculate stop loss and take profit levels.
        
        Args:
            signal: Trading signal
            current_price: Current market price
            sr_analysis: Support/resistance analysis
            
        Returns:
            Signal with risk levels set
        """
        try:
            if signal.signal == 'HOLD':
                return signal
            
            signal.entry_price = current_price
            
            # Use support/resistance levels if available
            if sr_analysis and sr_analysis.key_levels:
                if signal.signal == 'BUY':
                    # Find nearest support for stop loss
                    supports = [level for level in sr_analysis.key_levels 
                              if level.level < current_price and level.level_type == 'support']
                    
                    if supports:
                        nearest_support = max(supports, key=lambda x: x.level)
                        signal.stop_loss = nearest_support.level
                    
                    # Find nearest resistance for take profit
                    resistances = [level for level in sr_analysis.key_levels 
                                 if level.level > current_price and level.level_type == 'resistance']
                    
                    if resistances:
                        nearest_resistance = min(resistances, key=lambda x: x.level)
                        signal.take_profit = nearest_resistance.level
                
                elif signal.signal == 'SELL':
                    # Find nearest resistance for stop loss
                    resistances = [level for level in sr_analysis.key_levels 
                                 if level.level > current_price and level.level_type == 'resistance']
                    
                    if resistances:
                        nearest_resistance = min(resistances, key=lambda x: x.level)
                        signal.stop_loss = nearest_resistance.level
                    
                    # Find nearest support for take profit
                    supports = [level for level in sr_analysis.key_levels 
                              if level.level < current_price and level.level_type == 'support']
                    
                    if supports:
                        nearest_support = max(supports, key=lambda x: x.level)
                        signal.take_profit = nearest_support.level
            
            # Fallback to percentage-based levels
            if signal.stop_loss is None:
                if signal.signal == 'BUY':
                    signal.stop_loss = current_price * (1 - self.config['default_stop_loss_pct'])
                else:  # SELL
                    signal.stop_loss = current_price * (1 + self.config['default_stop_loss_pct'])
            
            if signal.take_profit is None:
                if signal.signal == 'BUY':
                    signal.take_profit = current_price * (1 + self.config['default_take_profit_pct'])
                else:  # SELL
                    signal.take_profit = current_price * (1 - self.config['default_take_profit_pct'])
            
            # Calculate risk/reward ratio
            if signal.stop_loss and signal.take_profit:
                if signal.signal == 'BUY':
                    risk = abs(current_price - signal.stop_loss)
                    reward = abs(signal.take_profit - current_price)
                else:  # SELL
                    risk = abs(signal.stop_loss - current_price)
                    reward = abs(current_price - signal.take_profit)
                
                if risk > 0:
                    signal.risk_reward_ratio = reward / risk
                    
                    # Check minimum risk/reward ratio
                    if signal.risk_reward_ratio < self.config['min_risk_reward_ratio']:
                        signal.warnings.append(
                            f"Poor risk/reward ratio: {signal.risk_reward_ratio:.2f}"
                        )
                        signal.confidence *= 0.8
            
            return signal
            
        except Exception as e:
            logger.error(f"Error calculating risk levels: {e}")
            return signal
    
    def _calculate_signal_strength(self, confidence: float) -> SignalStrength:
        """Calculate signal strength based on confidence.
        
        Args:
            confidence: Signal confidence (0.0 to 1.0)
            
        Returns:
            SignalStrength enum value
        """
        thresholds = self.config['strength_thresholds']
        
        if confidence >= thresholds['very_strong']:
            return SignalStrength.VERY_STRONG
        elif confidence >= thresholds['strong']:
            return SignalStrength.STRONG
        elif confidence >= thresholds['moderate']:
            return SignalStrength.MODERATE
        elif confidence >= thresholds['weak']:
            return SignalStrength.WEAK
        else:
            return SignalStrength.VERY_WEAK
    
    def _update_market_regime(self, market_data: pd.DataFrame, 
                             technical_indicators: IndicatorResult):
        """Update current market regime detection.
        
        Args:
            market_data: Market data
            technical_indicators: Technical indicator results
        """
        try:
            if not self.config['market_regime_detection']:
                return
            
            # Simple regime detection based on volatility and trend
            if len(market_data) < 20:
                return
            
            # Calculate volatility (ATR-based)
            high_low = market_data['high'] - market_data['low']
            high_close = abs(market_data['high'] - market_data['close'].shift(1))
            low_close = abs(market_data['low'] - market_data['close'].shift(1))
            
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr = true_range.rolling(14).mean().iloc[-1]
            
            # Calculate trend strength
            if technical_indicators and 'trend_strength' in technical_indicators.values:
                trend_strength = abs(technical_indicators.values['trend_strength'])
            else:
                # Fallback: use price momentum
                price_change = (market_data['close'].iloc[-1] - market_data['close'].iloc[-20]) / market_data['close'].iloc[-20]
                trend_strength = abs(price_change)
            
            # Determine regime
            volatility_threshold = market_data['close'].iloc[-1] * 0.02  # 2% of price
            trend_threshold = 0.05  # 5% trend strength
            
            if atr > volatility_threshold:
                if trend_strength > trend_threshold:
                    self.current_market_regime = 'volatile_trending'
                    self.regime_confidence = 0.8
                else:
                    self.current_market_regime = 'volatile'
                    self.regime_confidence = 0.7
            else:
                if trend_strength > trend_threshold:
                    self.current_market_regime = 'trending'
                    self.regime_confidence = 0.8
                else:
                    self.current_market_regime = 'ranging'
                    self.regime_confidence = 0.7
            
        except Exception as e:
            logger.error(f"Error updating market regime: {e}")
            self.current_market_regime = 'normal'
            self.regime_confidence = 0.5
    
    def _check_trend_confirmation(self, signal: TradingSignal, market_data: pd.DataFrame,
                                 technical_indicators: Optional[IndicatorResult]) -> bool:
        """Check if signal aligns with major trend.
        
        Args:
            signal: Trading signal to check
            market_data: Market data
            technical_indicators: Technical indicator results
            
        Returns:
            True if trend is confirmed
        """
        try:
            if not technical_indicators:
                return True  # No trend data available
            
            # Check multiple trend indicators
            trend_signals = []
            
            # EMA trend
            if 'ema_20' in technical_indicators.values and 'ema_50' in technical_indicators.values:
                ema_20 = technical_indicators.values['ema_20']
                ema_50 = technical_indicators.values['ema_50']
                
                if ema_20 > ema_50:
                    trend_signals.append('BUY')
                elif ema_20 < ema_50:
                    trend_signals.append('SELL')
            
            # MACD trend
            if 'macd' in technical_indicators.signals:
                macd_signal = technical_indicators.signals['macd']
                if macd_signal > 0.3:
                    trend_signals.append('BUY')
                elif macd_signal < -0.3:
                    trend_signals.append('SELL')
            
            # ADX trend strength
            if 'adx' in technical_indicators.values:
                adx = technical_indicators.values['adx']
                if adx < 25:  # Weak trend
                    return True  # Allow signals in weak trend
            
            # Check if signal aligns with trend
            if trend_signals:
                trend_agreement = sum(1 for ts in trend_signals if ts == signal.signal)
                trend_disagreement = sum(1 for ts in trend_signals if ts != signal.signal and ts != 'HOLD')
                
                return trend_agreement >= trend_disagreement
            
            return True  # No clear trend data
            
        except Exception as e:
            logger.error(f"Error checking trend confirmation: {e}")
            return True
    
    def _check_volume_confirmation(self, signal: TradingSignal, market_data: pd.DataFrame) -> bool:
        """Check volume confirmation for signal.
        
        Args:
            signal: Trading signal
            market_data: Market data with volume
            
        Returns:
            True if volume confirms signal
        """
        try:
            if 'volume' not in market_data.columns:
                return True  # No volume data available
            
            # Check if recent volume is above average
            recent_volume = market_data['volume'].iloc[-3:].mean()
            avg_volume = market_data['volume'].iloc[-20:].mean()
            
            volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1
            
            # Require higher volume for stronger signals
            if signal.strength in [SignalStrength.STRONG, SignalStrength.VERY_STRONG]:
                return volume_ratio > 1.2  # 20% above average
            else:
                return volume_ratio > 0.8  # Not significantly below average
            
        except Exception as e:
            logger.error(f"Error checking volume confirmation: {e}")
            return True
    
    def _check_volatility_filter(self, market_data: pd.DataFrame) -> bool:
        """Check if volatility is within acceptable range.
        
        Args:
            market_data: Market data
            
        Returns:
            True if volatility is acceptable
        """
        try:
            if len(market_data) < 20:
                return True
            
            # Calculate recent volatility
            returns = market_data['close'].pct_change().dropna()
            recent_vol = returns.iloc[-10:].std()
            avg_vol = returns.iloc[-50:].std()
            
            vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1
            
            # Avoid trading in extremely high volatility
            return vol_ratio < 2.0
            
        except Exception as e:
            logger.error(f"Error checking volatility filter: {e}")
            return True
    
    def _check_market_hours(self) -> bool:
        """Check if current time is within market hours.
        
        Returns:
            True if within market hours
        """
        try:
            # For forex, market is open 24/5
            # This is a simplified check
            current_time = datetime.now()
            weekday = current_time.weekday()
            
            # Avoid weekends
            if weekday >= 5:  # Saturday = 5, Sunday = 6
                return False
            
            # Avoid Friday evening to Sunday evening
            if weekday == 4 and current_time.hour >= 17:  # Friday after 5 PM
                return False
            
            if weekday == 6:  # Sunday
                return current_time.hour >= 17  # After 5 PM
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking market hours: {e}")
            return True
    
    def _check_news_events(self) -> bool:
        """Check if there are upcoming high-impact news events.
        
        Returns:
            True if near news event
        """
        # This would integrate with a news calendar API
        # For now, return False (no news events)
        return False
    
    def _check_signal_persistence(self, signal: TradingSignal) -> bool:
        """Check if signal has persistence across recent history.
        
        Args:
            signal: Current signal
            
        Returns:
            True if signal is persistent
        """
        try:
            if len(self.signal_history) < 3:
                return True  # Not enough history
            
            # Check last 3 signals
            recent_signals = self.signal_history[-3:]
            same_direction = sum(1 for s in recent_signals 
                               if s.signal == signal.signal and s.signal != 'HOLD')
            
            # Signal is persistent if at least 2 of last 3 are same direction
            return same_direction >= 2 or signal.signal == 'HOLD'
            
        except Exception as e:
            logger.error(f"Error checking signal persistence: {e}")
            return True
    
    def _create_hold_signal(self, symbol: str = 'EURUSD', reason: str = None,
                           reasoning: List[str] = None, **kwargs) -> TradingSignal:
        """Create a HOLD signal with given reason.
        
        Args:
            symbol: Trading symbol
            reason: Reason for HOLD signal
            reasoning: List of reasoning strings
            **kwargs: Additional signal components
            
        Returns:
            TradingSignal with HOLD signal
        """
        if reasoning is None:
            reasoning = []
        
        if reason:
            reasoning.append(reason)
        
        return TradingSignal(
            signal='HOLD',
            confidence=0.0,
            strength=SignalStrength.VERY_WEAK,
            probability={'BUY': 0.33, 'SELL': 0.33, 'HOLD': 0.34},
            symbol=symbol,
            reasoning=reasoning,
            **kwargs
        )
    
    def _update_performance_metrics(self, signal: TradingSignal):
        """Update performance tracking metrics.
        
        Args:
            signal: Generated signal
        """
        try:
            self.performance_metrics['total_signals'] += 1
            self.performance_metrics['avg_confidence'] = (
                (self.performance_metrics['avg_confidence'] * 
                 (self.performance_metrics['total_signals'] - 1) + signal.confidence) /
                self.performance_metrics['total_signals']
            )
            
            self.performance_metrics['strength_distribution'][signal.strength] += 1
            
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get signal generation performance metrics.
        
        Returns:
            Dictionary with performance metrics
        """
        return self.performance_metrics.copy()
    
    def get_signal_history(self, limit: int = 100) -> List[TradingSignal]:
        """Get recent signal history.
        
        Args:
            limit: Maximum number of signals to return
            
        Returns:
            List of recent signals
        """
        return self.signal_history[-limit:]
    
    def clear_history(self):
        """Clear signal history and reset metrics."""
        self.signal_history.clear()
        self.performance_metrics = {
            'total_signals': 0,
            'correct_signals': 0,
            'false_signals': 0,
            'accuracy': 0.0,
            'avg_confidence': 0.0,
            'strength_distribution': {strength: 0 for strength in SignalStrength}
        }
        logger.info("Signal history and metrics cleared")