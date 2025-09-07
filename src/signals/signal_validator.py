"""Signal validator for trading signal validation and filtering."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
from loguru import logger

from .signal_generator import TradingSignal, SignalStrength
from .signal_aggregator import AggregatedSignal


class ValidationResult(Enum):
    """Signal validation results."""
    VALID = "valid"
    REJECTED = "rejected"
    WARNING = "warning"
    MODIFIED = "modified"


class ValidationReason(Enum):
    """Reasons for validation results."""
    # Rejection reasons
    LOW_CONFIDENCE = "low_confidence"
    INSUFFICIENT_DATA = "insufficient_data"
    HIGH_VOLATILITY = "high_volatility"
    NEWS_EVENT = "news_event"
    MARKET_CLOSED = "market_closed"
    POOR_RISK_REWARD = "poor_risk_reward"
    CONFLICTING_SIGNALS = "conflicting_signals"
    TECHNICAL_DIVERGENCE = "technical_divergence"
    VOLUME_INSUFFICIENT = "volume_insufficient"
    SPREAD_TOO_WIDE = "spread_too_wide"
    
    # Warning reasons
    MODERATE_CONFIDENCE = "moderate_confidence"
    TREND_UNCERTAINTY = "trend_uncertainty"
    VOLATILITY_SPIKE = "volatility_spike"
    LOW_VOLUME = "low_volume"
    WEEKEND_TRADING = "weekend_trading"
    CORRELATION_RISK = "correlation_risk"
    
    # Modification reasons
    RISK_ADJUSTED = "risk_adjusted"
    CONFIDENCE_ADJUSTED = "confidence_adjusted"
    TIMING_ADJUSTED = "timing_adjusted"
    SIZE_ADJUSTED = "size_adjusted"


@dataclass
class ValidationReport:
    """Comprehensive validation report for a trading signal."""
    result: ValidationResult
    original_signal: Union[TradingSignal, AggregatedSignal]
    validated_signal: Optional[Union[TradingSignal, AggregatedSignal]] = None
    
    # Validation details
    reasons: List[ValidationReason] = field(default_factory=list)
    confidence_score: float = 0.0  # Overall validation confidence
    risk_score: float = 0.0  # Risk assessment score
    quality_score: float = 0.0  # Signal quality score
    
    # Specific checks
    technical_checks: Dict[str, bool] = field(default_factory=dict)
    risk_checks: Dict[str, bool] = field(default_factory=dict)
    market_checks: Dict[str, bool] = field(default_factory=dict)
    timing_checks: Dict[str, bool] = field(default_factory=dict)
    
    # Recommendations
    recommendations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    modifications: List[str] = field(default_factory=list)
    
    # Metadata
    validation_timestamp: datetime = None
    validator_version: str = "1.0"
    processing_time_ms: float = 0.0
    
    def __post_init__(self):
        if self.validation_timestamp is None:
            self.validation_timestamp = datetime.now()


class SignalValidator:
    """Comprehensive validator for trading signals."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize SignalValidator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default configuration
        self.default_config = {
            # Confidence thresholds
            'min_confidence_threshold': 0.6,
            'warning_confidence_threshold': 0.7,
            'strong_confidence_threshold': 0.8,
            
            # Risk management
            'max_risk_per_trade': 0.02,  # 2% of account
            'min_risk_reward_ratio': 1.5,
            'max_risk_reward_ratio': 10.0,
            'max_position_correlation': 0.7,
            
            # Market conditions
            'max_spread_pips': 3.0,
            'min_volume_ratio': 0.5,  # Relative to average
            'max_volatility_ratio': 2.0,  # Relative to average
            'avoid_news_events': True,
            'news_buffer_minutes': 30,
            
            # Technical validation
            'require_trend_confirmation': True,
            'require_volume_confirmation': False,
            'max_technical_divergence': 0.3,
            'min_signal_persistence': 2,  # Number of consistent signals
            
            # Timing validation
            'market_hours_only': False,
            'avoid_weekends': True,
            'avoid_holidays': True,
            'min_time_between_signals': 15,  # Minutes
            
            # Signal quality
            'min_data_points': 50,
            'max_signal_age_minutes': 30,
            'require_multiple_timeframes': False,
            'min_confluence_score': 0.6,
            
            # Adaptive features
            'enable_adaptive_thresholds': True,
            'market_regime_adjustment': True,
            'volatility_adjustment': True,
            'performance_based_adjustment': True,
            
            # Validation strictness
            'validation_mode': 'balanced',  # 'strict', 'balanced', 'permissive'
            'auto_adjust_parameters': True,
            'learning_enabled': True,
            
            # Emergency stops
            'max_consecutive_losses': 5,
            'max_daily_trades': 20,
            'max_open_positions': 3,
            'emergency_stop_loss': 0.05,  # 5% account loss
        }
        
        # Merge with provided config
        for key, value in self.default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        # Validation statistics
        self.validation_stats = {
            'total_validations': 0,
            'valid_signals': 0,
            'rejected_signals': 0,
            'warning_signals': 0,
            'modified_signals': 0,
            'avg_confidence_score': 0.0,
            'avg_risk_score': 0.0,
            'avg_quality_score': 0.0,
            'rejection_reasons': {},
            'warning_reasons': {},
            'modification_reasons': {}
        }
        
        # Recent signal history for persistence checking
        self.recent_signals = []
        self.validation_history = []
        
        # Market state tracking
        self.current_market_state = {
            'volatility_level': 'normal',
            'trend_strength': 0.5,
            'volume_level': 'normal',
            'spread_level': 'normal',
            'news_impact': 'none'
        }
        
        # Performance tracking
        self.performance_tracker = {
            'successful_validations': 0,
            'failed_validations': 0,
            'accuracy': 0.0,
            'last_update': datetime.now()
        }
        
        logger.info("SignalValidator initialized")
    
    def validate_signal(self, signal: Union[TradingSignal, AggregatedSignal],
                       market_data: Optional[pd.DataFrame] = None,
                       account_info: Optional[Dict[str, Any]] = None) -> ValidationReport:
        """Validate a trading signal comprehensively.
        
        Args:
            signal: Trading signal to validate
            market_data: Current market data for validation
            account_info: Account information for risk checks
            
        Returns:
            ValidationReport with validation results
        """
        start_time = datetime.now()
        
        try:
            logger.debug(f"Validating {signal.signal} signal for {signal.symbol}")
            
            # Initialize validation report
            report = ValidationReport(
                result=ValidationResult.VALID,
                original_signal=signal,
                validated_signal=signal
            )
            
            # Perform validation checks
            self._validate_basic_requirements(signal, report)
            self._validate_confidence_levels(signal, report)
            self._validate_risk_management(signal, report, account_info)
            self._validate_market_conditions(signal, report, market_data)
            self._validate_technical_conditions(signal, report, market_data)
            self._validate_timing_conditions(signal, report)
            self._validate_signal_quality(signal, report, market_data)
            
            # Apply adaptive adjustments
            if self.config['enable_adaptive_thresholds']:
                self._apply_adaptive_adjustments(signal, report)
            
            # Calculate overall scores
            self._calculate_validation_scores(report)
            
            # Determine final validation result
            self._determine_final_result(report)
            
            # Apply modifications if needed
            if report.result == ValidationResult.MODIFIED:
                report.validated_signal = self._apply_modifications(signal, report)
            
            # Update statistics
            self._update_validation_stats(report)
            
            # Store in history
            self.validation_history.append(report)
            if len(self.validation_history) > 1000:
                self.validation_history = self.validation_history[-1000:]
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            report.processing_time_ms = processing_time
            
            logger.info(f"Signal validation completed: {report.result.value} "
                       f"(confidence: {report.confidence_score:.3f}, "
                       f"risk: {report.risk_score:.3f})")
            
            return report
            
        except Exception as e:
            logger.error(f"Error validating signal: {e}")
            
            # Return rejection report on error
            error_report = ValidationReport(
                result=ValidationResult.REJECTED,
                original_signal=signal,
                reasons=[ValidationReason.INSUFFICIENT_DATA],
                warnings=[f"Validation error: {str(e)}"]
            )
            
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            error_report.processing_time_ms = processing_time
            
            return error_report
    
    def _validate_basic_requirements(self, signal: Union[TradingSignal, AggregatedSignal],
                                   report: ValidationReport):
        """Validate basic signal requirements.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
        """
        try:
            # Check signal type
            if signal.signal not in ['BUY', 'SELL', 'HOLD']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.INSUFFICIENT_DATA)
                report.warnings.append(f"Invalid signal type: {signal.signal}")
                return
            
            # Check confidence bounds
            if not (0.0 <= signal.confidence <= 1.0):
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.INSUFFICIENT_DATA)
                report.warnings.append(f"Invalid confidence: {signal.confidence}")
                return
            
            # Check timestamp
            if signal.timestamp:
                age_minutes = (datetime.now() - signal.timestamp).total_seconds() / 60
                if age_minutes > self.config['max_signal_age_minutes']:
                    report.result = ValidationResult.REJECTED
                    report.reasons.append(ValidationReason.INSUFFICIENT_DATA)
                    report.warnings.append(f"Signal too old: {age_minutes:.1f} minutes")
                    return
            
            # Check required fields
            required_fields = ['signal', 'confidence', 'symbol']
            for field in required_fields:
                if not hasattr(signal, field) or getattr(signal, field) is None:
                    report.result = ValidationResult.REJECTED
                    report.reasons.append(ValidationReason.INSUFFICIENT_DATA)
                    report.warnings.append(f"Missing required field: {field}")
                    return
            
            report.technical_checks['basic_requirements'] = True
            
        except Exception as e:
            logger.error(f"Error in basic validation: {e}")
            report.technical_checks['basic_requirements'] = False
    
    def _validate_confidence_levels(self, signal: Union[TradingSignal, AggregatedSignal],
                                  report: ValidationReport):
        """Validate signal confidence levels.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
        """
        try:
            confidence = signal.confidence
            
            # Check minimum confidence threshold
            if confidence < self.config['min_confidence_threshold']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.LOW_CONFIDENCE)
                report.warnings.append(
                    f"Confidence {confidence:.3f} below threshold "
                    f"{self.config['min_confidence_threshold']}"
                )
                return
            
            # Check warning threshold
            if confidence < self.config['warning_confidence_threshold']:
                if report.result == ValidationResult.VALID:
                    report.result = ValidationResult.WARNING
                report.reasons.append(ValidationReason.MODERATE_CONFIDENCE)
                report.warnings.append(
                    f"Moderate confidence: {confidence:.3f}"
                )
            
            # Adjust for signal strength if available
            if hasattr(signal, 'strength') and signal.strength:
                strength_value = signal.strength.value
                
                # Require higher confidence for weaker signals
                if strength_value <= 2 and confidence < 0.7:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.MODERATE_CONFIDENCE)
                    report.warnings.append(
                        f"Weak signal strength ({strength_value}) requires higher confidence"
                    )
            
            report.technical_checks['confidence_levels'] = True
            
        except Exception as e:
            logger.error(f"Error validating confidence: {e}")
            report.technical_checks['confidence_levels'] = False
    
    def _validate_risk_management(self, signal: Union[TradingSignal, AggregatedSignal],
                                report: ValidationReport,
                                account_info: Optional[Dict[str, Any]]):
        """Validate risk management parameters.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
            account_info: Account information
        """
        try:
            # Check risk/reward ratio
            if hasattr(signal, 'risk_reward_ratio') and signal.risk_reward_ratio:
                rr_ratio = signal.risk_reward_ratio
                
                if rr_ratio < self.config['min_risk_reward_ratio']:
                    report.result = ValidationResult.REJECTED
                    report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                    report.warnings.append(
                        f"Poor risk/reward ratio: {rr_ratio:.2f} < "
                        f"{self.config['min_risk_reward_ratio']}"
                    )
                    return
                
                if rr_ratio > self.config['max_risk_reward_ratio']:
                    report.result = ValidationResult.WARNING
                    report.warnings.append(
                        f"Unusually high risk/reward ratio: {rr_ratio:.2f}"
                    )
            
            # Check stop loss and take profit levels
            if (hasattr(signal, 'stop_loss') and signal.stop_loss and
                hasattr(signal, 'entry_price') and signal.entry_price):
                
                entry_price = signal.entry_price
                stop_loss = signal.stop_loss
                
                # Calculate risk percentage
                if signal.signal == 'BUY':
                    risk_pct = abs(entry_price - stop_loss) / entry_price
                else:  # SELL
                    risk_pct = abs(stop_loss - entry_price) / entry_price
                
                if risk_pct > self.config['max_risk_per_trade']:
                    report.result = ValidationResult.REJECTED
                    report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                    report.warnings.append(
                        f"Risk too high: {risk_pct:.3f} > "
                        f"{self.config['max_risk_per_trade']}"
                    )
                    return
            
            # Check account-specific risk limits
            if account_info:
                self._validate_account_risk(signal, report, account_info)
            
            report.risk_checks['risk_management'] = True
            
        except Exception as e:
            logger.error(f"Error validating risk management: {e}")
            report.risk_checks['risk_management'] = False
    
    def _validate_account_risk(self, signal: Union[TradingSignal, AggregatedSignal],
                             report: ValidationReport,
                             account_info: Dict[str, Any]):
        """Validate account-specific risk parameters.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
            account_info: Account information
        """
        try:
            # Check maximum open positions
            open_positions = account_info.get('open_positions', 0)
            if open_positions >= self.config['max_open_positions']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                report.warnings.append(
                    f"Maximum open positions reached: {open_positions}"
                )
                return
            
            # Check daily trade limit
            daily_trades = account_info.get('daily_trades', 0)
            if daily_trades >= self.config['max_daily_trades']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                report.warnings.append(
                    f"Daily trade limit reached: {daily_trades}"
                )
                return
            
            # Check consecutive losses
            consecutive_losses = account_info.get('consecutive_losses', 0)
            if consecutive_losses >= self.config['max_consecutive_losses']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                report.warnings.append(
                    f"Too many consecutive losses: {consecutive_losses}"
                )
                return
            
            # Check account drawdown
            current_drawdown = account_info.get('current_drawdown', 0.0)
            if current_drawdown >= self.config['emergency_stop_loss']:
                report.result = ValidationResult.REJECTED
                report.reasons.append(ValidationReason.POOR_RISK_REWARD)
                report.warnings.append(
                    f"Emergency stop triggered: {current_drawdown:.3f} drawdown"
                )
                return
            
            report.risk_checks['account_risk'] = True
            
        except Exception as e:
            logger.error(f"Error validating account risk: {e}")
            report.risk_checks['account_risk'] = False
    
    def _validate_market_conditions(self, signal: Union[TradingSignal, AggregatedSignal],
                                  report: ValidationReport,
                                  market_data: Optional[pd.DataFrame]):
        """Validate current market conditions.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
            market_data: Current market data
        """
        try:
            if market_data is None or market_data.empty:
                report.market_checks['market_conditions'] = False
                return
            
            # Check volatility
            if len(market_data) >= 20:
                returns = market_data['close'].pct_change().dropna()
                current_vol = returns.iloc[-10:].std()
                avg_vol = returns.iloc[-50:].std()
                
                vol_ratio = current_vol / avg_vol if avg_vol > 0 else 1.0
                
                if vol_ratio > self.config['max_volatility_ratio']:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.VOLATILITY_SPIKE)
                    report.warnings.append(
                        f"High volatility detected: {vol_ratio:.2f}x normal"
                    )
            
            # Check volume if available
            if 'volume' in market_data.columns and len(market_data) >= 20:
                recent_volume = market_data['volume'].iloc[-5:].mean()
                avg_volume = market_data['volume'].iloc[-50:].mean()
                
                vol_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                
                if vol_ratio < self.config['min_volume_ratio']:
                    if self.config['require_volume_confirmation']:
                        report.result = ValidationResult.REJECTED
                        report.reasons.append(ValidationReason.VOLUME_INSUFFICIENT)
                    else:
                        report.result = ValidationResult.WARNING
                        report.reasons.append(ValidationReason.LOW_VOLUME)
                    
                    report.warnings.append(
                        f"Low volume: {vol_ratio:.2f}x average"
                    )
            
            # Check spread (if available)
            if 'bid' in market_data.columns and 'ask' in market_data.columns:
                current_spread = market_data['ask'].iloc[-1] - market_data['bid'].iloc[-1]
                # Convert to pips (assuming 4-decimal currency pair)
                spread_pips = current_spread * 10000
                
                if spread_pips > self.config['max_spread_pips']:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.SPREAD_TOO_WIDE)
                    report.warnings.append(
                        f"Wide spread: {spread_pips:.1f} pips"
                    )
            
            report.market_checks['market_conditions'] = True
            
        except Exception as e:
            logger.error(f"Error validating market conditions: {e}")
            report.market_checks['market_conditions'] = False
    
    def _validate_technical_conditions(self, signal: Union[TradingSignal, AggregatedSignal],
                                     report: ValidationReport,
                                     market_data: Optional[pd.DataFrame]):
        """Validate technical analysis conditions.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
            market_data: Market data for technical analysis
        """
        try:
            # Check trend confirmation if required
            if self.config['require_trend_confirmation']:
                trend_confirmed = self._check_trend_confirmation(signal, market_data)
                
                if not trend_confirmed:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.TECHNICAL_DIVERGENCE)
                    report.warnings.append("Signal against major trend")
            
            # Check signal persistence
            if len(self.recent_signals) >= self.config['min_signal_persistence']:
                persistent = self._check_signal_persistence(signal)
                
                if not persistent:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.TREND_UNCERTAINTY)
                    report.warnings.append("Lack of signal persistence")
            
            # Check for conflicting signals in aggregated signal
            if isinstance(signal, AggregatedSignal):
                conflict_level = self._check_signal_conflicts(signal)
                
                if conflict_level > 0.5:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.CONFLICTING_SIGNALS)
                    report.warnings.append(
                        f"High signal conflict: {conflict_level:.2f}"
                    )
            
            report.technical_checks['technical_conditions'] = True
            
        except Exception as e:
            logger.error(f"Error validating technical conditions: {e}")
            report.technical_checks['technical_conditions'] = False
    
    def _validate_timing_conditions(self, signal: Union[TradingSignal, AggregatedSignal],
                                  report: ValidationReport):
        """Validate timing-related conditions.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
        """
        try:
            current_time = datetime.now()
            
            # Check market hours
            if self.config['market_hours_only']:
                in_market_hours = self._check_market_hours(current_time)
                
                if not in_market_hours:
                    report.result = ValidationResult.REJECTED
                    report.reasons.append(ValidationReason.MARKET_CLOSED)
                    report.warnings.append("Outside market hours")
                    return
            
            # Check weekend trading
            if self.config['avoid_weekends']:
                is_weekend = current_time.weekday() >= 5
                
                if is_weekend:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.WEEKEND_TRADING)
                    report.warnings.append("Weekend trading detected")
            
            # Check time between signals
            if self.recent_signals:
                last_signal_time = self.recent_signals[-1].timestamp
                if last_signal_time:
                    time_diff = (current_time - last_signal_time).total_seconds() / 60
                    
                    if time_diff < self.config['min_time_between_signals']:
                        report.result = ValidationResult.WARNING
                        report.warnings.append(
                            f"Signals too close in time: {time_diff:.1f} minutes"
                        )
            
            # Check for news events
            if self.config['avoid_news_events']:
                near_news = self._check_news_events(current_time)
                
                if near_news:
                    report.result = ValidationResult.WARNING
                    report.reasons.append(ValidationReason.NEWS_EVENT)
                    report.warnings.append("Near high-impact news event")
            
            report.timing_checks['timing_conditions'] = True
            
        except Exception as e:
            logger.error(f"Error validating timing conditions: {e}")
            report.timing_checks['timing_conditions'] = False
    
    def _validate_signal_quality(self, signal: Union[TradingSignal, AggregatedSignal],
                               report: ValidationReport,
                               market_data: Optional[pd.DataFrame]):
        """Validate overall signal quality.
        
        Args:
            signal: Signal to validate
            report: Validation report to update
            market_data: Market data for quality assessment
        """
        try:
            quality_factors = []
            
            # Check data sufficiency
            if market_data is not None and len(market_data) >= self.config['min_data_points']:
                quality_factors.append(1.0)
            else:
                quality_factors.append(0.5)
                report.warnings.append("Limited market data available")
            
            # Check signal components (for aggregated signals)
            if isinstance(signal, AggregatedSignal):
                if hasattr(signal, 'source_signals') and signal.source_signals:
                    num_sources = len(signal.source_signals)
                    quality_factors.append(min(1.0, num_sources / 5.0))  # Normalize to 5 sources
                else:
                    quality_factors.append(0.3)
                
                # Check consensus level
                if hasattr(signal, 'consensus_level'):
                    quality_factors.append(signal.consensus_level)
                else:
                    quality_factors.append(0.5)
            else:
                # For individual signals, check reasoning quality
                if hasattr(signal, 'reasoning') and signal.reasoning:
                    reasoning_quality = min(1.0, len(signal.reasoning) / 5.0)
                    quality_factors.append(reasoning_quality)
                else:
                    quality_factors.append(0.5)
            
            # Check signal strength consistency
            if hasattr(signal, 'strength') and hasattr(signal, 'confidence'):
                expected_strength = self._expected_strength_from_confidence(signal.confidence)
                actual_strength = signal.strength.value
                
                consistency = 1.0 - abs(expected_strength - actual_strength) / 5.0
                quality_factors.append(max(0.0, consistency))
            else:
                quality_factors.append(0.5)
            
            # Calculate overall quality score
            report.quality_score = sum(quality_factors) / len(quality_factors)
            
            # Apply quality threshold
            if report.quality_score < 0.4:
                report.result = ValidationResult.WARNING
                report.warnings.append(
                    f"Low signal quality: {report.quality_score:.3f}"
                )
            
        except Exception as e:
            logger.error(f"Error validating signal quality: {e}")
            report.quality_score = 0.5
    
    def _check_trend_confirmation(self, signal: Union[TradingSignal, AggregatedSignal],
                                market_data: Optional[pd.DataFrame]) -> bool:
        """Check if signal aligns with major trend.
        
        Args:
            signal: Signal to check
            market_data: Market data for trend analysis
            
        Returns:
            True if trend is confirmed
        """
        try:
            if market_data is None or len(market_data) < 50:
                return True  # Cannot determine trend
            
            # Simple trend detection using moving averages
            short_ma = market_data['close'].rolling(20).mean().iloc[-1]
            long_ma = market_data['close'].rolling(50).mean().iloc[-1]
            current_price = market_data['close'].iloc[-1]
            
            # Determine trend direction
            if short_ma > long_ma and current_price > short_ma:
                trend = 'BUY'
            elif short_ma < long_ma and current_price < short_ma:
                trend = 'SELL'
            else:
                trend = 'HOLD'  # Sideways or unclear
            
            # Check alignment
            if signal.signal == 'HOLD':
                return True
            
            return signal.signal == trend or trend == 'HOLD'
            
        except Exception as e:
            logger.error(f"Error checking trend confirmation: {e}")
            return True
    
    def _check_signal_persistence(self, signal: Union[TradingSignal, AggregatedSignal]) -> bool:
        """Check signal persistence across recent history.
        
        Args:
            signal: Current signal
            
        Returns:
            True if signal is persistent
        """
        try:
            if len(self.recent_signals) < self.config['min_signal_persistence']:
                return True  # Not enough history
            
            # Check recent signals for consistency
            recent_count = self.config['min_signal_persistence']
            recent_signals = self.recent_signals[-recent_count:]
            
            same_direction = sum(1 for s in recent_signals 
                               if s.signal == signal.signal and s.signal != 'HOLD')
            
            # Require majority agreement
            return same_direction >= (recent_count // 2) or signal.signal == 'HOLD'
            
        except Exception as e:
            logger.error(f"Error checking signal persistence: {e}")
            return True
    
    def _check_signal_conflicts(self, signal: AggregatedSignal) -> float:
        """Check for conflicts in aggregated signal.
        
        Args:
            signal: Aggregated signal to check
            
        Returns:
            Conflict level (0.0 to 1.0)
        """
        try:
            if not hasattr(signal, 'source_signals') or not signal.source_signals:
                return 0.0
            
            source_signals = signal.source_signals
            final_signal = signal.signal
            
            # Count conflicting signals
            conflicting = sum(1 for s in source_signals 
                            if s.signal != final_signal and s.signal != 'HOLD')
            
            total_directional = sum(1 for s in source_signals if s.signal != 'HOLD')
            
            if total_directional == 0:
                return 0.0
            
            return conflicting / total_directional
            
        except Exception as e:
            logger.error(f"Error checking signal conflicts: {e}")
            return 0.0
    
    def _check_market_hours(self, current_time: datetime) -> bool:
        """Check if current time is within market hours.
        
        Args:
            current_time: Current timestamp
            
        Returns:
            True if within market hours
        """
        try:
            # For forex, market is open 24/5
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
    
    def _check_news_events(self, current_time: datetime) -> bool:
        """Check for upcoming high-impact news events.
        
        Args:
            current_time: Current timestamp
            
        Returns:
            True if near news event
        """
        # This would integrate with a news calendar API
        # For now, return False (no news events)
        return False
    
    def _expected_strength_from_confidence(self, confidence: float) -> int:
        """Calculate expected strength value from confidence.
        
        Args:
            confidence: Signal confidence
            
        Returns:
            Expected strength value (1-5)
        """
        if confidence >= 0.9:
            return 5
        elif confidence >= 0.8:
            return 4
        elif confidence >= 0.65:
            return 3
        elif confidence >= 0.5:
            return 2
        else:
            return 1
    
    def _apply_adaptive_adjustments(self, signal: Union[TradingSignal, AggregatedSignal],
                                  report: ValidationReport):
        """Apply adaptive adjustments based on market conditions.
        
        Args:
            signal: Signal to adjust
            report: Validation report to update
        """
        try:
            # Adjust thresholds based on market regime
            if self.config['market_regime_adjustment']:
                volatility_level = self.current_market_state['volatility_level']
                
                if volatility_level == 'high':
                    # Require higher confidence in volatile markets
                    adjusted_threshold = self.config['min_confidence_threshold'] * 1.2
                    
                    if signal.confidence < adjusted_threshold:
                        report.result = ValidationResult.WARNING
                        report.modifications.append(
                            f"Confidence threshold adjusted for high volatility: {adjusted_threshold:.3f}"
                        )
            
            # Adjust based on recent performance
            if self.config['performance_based_adjustment']:
                recent_accuracy = self.performance_tracker['accuracy']
                
                if recent_accuracy < 0.5:  # Poor recent performance
                    # Be more conservative
                    if signal.confidence < 0.8:
                        report.result = ValidationResult.WARNING
                        report.modifications.append(
                            "Conservative adjustment due to poor recent performance"
                        )
            
        except Exception as e:
            logger.error(f"Error applying adaptive adjustments: {e}")
    
    def _calculate_validation_scores(self, report: ValidationReport):
        """Calculate overall validation scores.
        
        Args:
            report: Validation report to update
        """
        try:
            # Confidence score based on checks passed
            technical_passed = sum(report.technical_checks.values())
            technical_total = len(report.technical_checks)
            
            risk_passed = sum(report.risk_checks.values())
            risk_total = len(report.risk_checks)
            
            market_passed = sum(report.market_checks.values())
            market_total = len(report.market_checks)
            
            timing_passed = sum(report.timing_checks.values())
            timing_total = len(report.timing_checks)
            
            # Calculate weighted score
            total_passed = technical_passed + risk_passed + market_passed + timing_passed
            total_checks = technical_total + risk_total + market_total + timing_total
            
            if total_checks > 0:
                report.confidence_score = total_passed / total_checks
            else:
                report.confidence_score = 0.5
            
            # Risk score based on risk checks and signal properties
            if risk_total > 0:
                report.risk_score = risk_passed / risk_total
            else:
                report.risk_score = 0.5
            
            # Adjust scores based on warnings and rejections
            if report.result == ValidationResult.REJECTED:
                report.confidence_score *= 0.3
                report.risk_score *= 0.3
            elif report.result == ValidationResult.WARNING:
                report.confidence_score *= 0.7
                report.risk_score *= 0.8
            
        except Exception as e:
            logger.error(f"Error calculating validation scores: {e}")
            report.confidence_score = 0.5
            report.risk_score = 0.5
    
    def _determine_final_result(self, report: ValidationReport):
        """Determine final validation result.
        
        Args:
            report: Validation report to update
        """
        try:
            # If already rejected, keep rejection
            if report.result == ValidationResult.REJECTED:
                return
            
            # Check if modifications are needed
            if report.modifications:
                report.result = ValidationResult.MODIFIED
                return
            
            # Check overall scores
            if (report.confidence_score < 0.6 or 
                report.risk_score < 0.6 or 
                report.quality_score < 0.5):
                
                if report.result != ValidationResult.WARNING:
                    report.result = ValidationResult.WARNING
            
            # Check number of warnings
            if len(report.warnings) > 3:
                report.result = ValidationResult.WARNING
            
        except Exception as e:
            logger.error(f"Error determining final result: {e}")
    
    def _apply_modifications(self, signal: Union[TradingSignal, AggregatedSignal],
                           report: ValidationReport) -> Union[TradingSignal, AggregatedSignal]:
        """Apply modifications to the signal.
        
        Args:
            signal: Original signal
            report: Validation report with modifications
            
        Returns:
            Modified signal
        """
        try:
            # Create a copy of the signal
            modified_signal = signal
            
            # Apply confidence adjustments
            if any('confidence' in mod.lower() for mod in report.modifications):
                # Reduce confidence for risky conditions
                modified_signal.confidence *= 0.9
                report.modifications.append("Confidence reduced by 10%")
            
            # Apply risk adjustments
            if any('risk' in mod.lower() for mod in report.modifications):
                # Adjust stop loss to be more conservative
                if hasattr(modified_signal, 'stop_loss') and modified_signal.stop_loss:
                    if modified_signal.signal == 'BUY':
                        modified_signal.stop_loss *= 1.1  # Tighter stop loss
                    else:
                        modified_signal.stop_loss *= 0.9
                    
                    report.modifications.append("Stop loss adjusted for safety")
            
            return modified_signal
            
        except Exception as e:
            logger.error(f"Error applying modifications: {e}")
            return signal
    
    def _update_validation_stats(self, report: ValidationReport):
        """Update validation statistics.
        
        Args:
            report: Validation report
        """
        try:
            self.validation_stats['total_validations'] += 1
            
            # Update result counts
            if report.result == ValidationResult.VALID:
                self.validation_stats['valid_signals'] += 1
            elif report.result == ValidationResult.REJECTED:
                self.validation_stats['rejected_signals'] += 1
            elif report.result == ValidationResult.WARNING:
                self.validation_stats['warning_signals'] += 1
            elif report.result == ValidationResult.MODIFIED:
                self.validation_stats['modified_signals'] += 1
            
            # Update average scores
            total = self.validation_stats['total_validations']
            
            self.validation_stats['avg_confidence_score'] = (
                (self.validation_stats['avg_confidence_score'] * (total - 1) + 
                 report.confidence_score) / total
            )
            
            self.validation_stats['avg_risk_score'] = (
                (self.validation_stats['avg_risk_score'] * (total - 1) + 
                 report.risk_score) / total
            )
            
            self.validation_stats['avg_quality_score'] = (
                (self.validation_stats['avg_quality_score'] * (total - 1) + 
                 report.quality_score) / total
            )
            
            # Update reason counts
            for reason in report.reasons:
                if report.result == ValidationResult.REJECTED:
                    self.validation_stats['rejection_reasons'][reason.value] = (
                        self.validation_stats['rejection_reasons'].get(reason.value, 0) + 1
                    )
                elif report.result == ValidationResult.WARNING:
                    self.validation_stats['warning_reasons'][reason.value] = (
                        self.validation_stats['warning_reasons'].get(reason.value, 0) + 1
                    )
            
            for modification in report.modifications:
                self.validation_stats['modification_reasons'][modification] = (
                    self.validation_stats['modification_reasons'].get(modification, 0) + 1
                )
            
        except Exception as e:
            logger.error(f"Error updating validation stats: {e}")
    
    def update_market_state(self, market_state: Dict[str, Any]):
        """Update current market state for adaptive validation.
        
        Args:
            market_state: Current market state information
        """
        try:
            self.current_market_state.update(market_state)
            logger.debug(f"Market state updated: {self.current_market_state}")
            
        except Exception as e:
            logger.error(f"Error updating market state: {e}")
    
    def update_performance(self, success: bool):
        """Update validator performance tracking.
        
        Args:
            success: Whether the validation was successful
        """
        try:
            if success:
                self.performance_tracker['successful_validations'] += 1
            else:
                self.performance_tracker['failed_validations'] += 1
            
            total = (self.performance_tracker['successful_validations'] + 
                    self.performance_tracker['failed_validations'])
            
            self.performance_tracker['accuracy'] = (
                self.performance_tracker['successful_validations'] / total
            )
            
            self.performance_tracker['last_update'] = datetime.now()
            
        except Exception as e:
            logger.error(f"Error updating performance: {e}")
    
    def get_validation_stats(self) -> Dict[str, Any]:
        """Get validation statistics.
        
        Returns:
            Dictionary with validation statistics
        """
        return self.validation_stats.copy()
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics.
        
        Returns:
            Dictionary with performance metrics
        """
        return self.performance_tracker.copy()
    
    def reset_stats(self):
        """Reset all validation statistics."""
        self.validation_stats = {
            'total_validations': 0,
            'valid_signals': 0,
            'rejected_signals': 0,
            'warning_signals': 0,
            'modified_signals': 0,
            'avg_confidence_score': 0.0,
            'avg_risk_score': 0.0,
            'avg_quality_score': 0.0,
            'rejection_reasons': {},
            'warning_reasons': {},
            'modification_reasons': {}
        }
        
        self.performance_tracker = {
            'successful_validations': 0,
            'failed_validations': 0,
            'accuracy': 0.0,
            'last_update': datetime.now()
        }
        
        self.recent_signals.clear()
        self.validation_history.clear()
        
        logger.info("Validation statistics reset")