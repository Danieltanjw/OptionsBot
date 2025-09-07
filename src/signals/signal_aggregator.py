"""Signal aggregator for combining multiple trading signals."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
from collections import defaultdict, deque
from loguru import logger

from .signal_generator import TradingSignal, SignalStrength


class AggregationMethod(Enum):
    """Signal aggregation methods."""
    WEIGHTED_AVERAGE = "weighted_average"
    MAJORITY_VOTE = "majority_vote"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    STRENGTH_WEIGHTED = "strength_weighted"
    ADAPTIVE_ENSEMBLE = "adaptive_ensemble"
    BAYESIAN_FUSION = "bayesian_fusion"


@dataclass
class SignalSource:
    """Information about a signal source."""
    name: str
    weight: float = 1.0
    performance_score: float = 0.5
    reliability: float = 0.5
    last_update: datetime = None
    signal_count: int = 0
    correct_predictions: int = 0
    false_predictions: int = 0
    avg_confidence: float = 0.0
    preferred_timeframes: List[str] = field(default_factory=list)
    preferred_symbols: List[str] = field(default_factory=list)
    
    @property
    def accuracy(self) -> float:
        """Calculate accuracy of this signal source."""
        total = self.correct_predictions + self.false_predictions
        return self.correct_predictions / total if total > 0 else 0.5
    
    def update_performance(self, correct: bool, confidence: float):
        """Update performance metrics.
        
        Args:
            correct: Whether the prediction was correct
            confidence: Confidence of the prediction
        """
        self.signal_count += 1
        
        if correct:
            self.correct_predictions += 1
        else:
            self.false_predictions += 1
        
        # Update average confidence
        self.avg_confidence = (
            (self.avg_confidence * (self.signal_count - 1) + confidence) / 
            self.signal_count
        )
        
        # Update performance score (weighted recent performance)
        recent_weight = 0.3
        historical_weight = 0.7
        
        new_score = 1.0 if correct else 0.0
        self.performance_score = (
            historical_weight * self.performance_score + 
            recent_weight * new_score
        )
        
        # Update reliability based on consistency
        self.reliability = min(0.95, self.accuracy * 0.7 + self.avg_confidence * 0.3)
        
        self.last_update = datetime.now()


@dataclass
class AggregatedSignal:
    """Result of signal aggregation."""
    signal: str  # 'BUY', 'SELL', 'HOLD'
    confidence: float  # 0.0 to 1.0
    strength: SignalStrength
    probability: Dict[str, float]  # {'BUY': 0.x, 'SELL': 0.y, 'HOLD': 0.z}
    
    # Aggregation details
    source_signals: List[TradingSignal] = field(default_factory=list)
    source_weights: Dict[str, float] = field(default_factory=dict)
    aggregation_method: AggregationMethod = AggregationMethod.WEIGHTED_AVERAGE
    consensus_level: float = 0.0  # 0.0 to 1.0
    
    # Signal quality metrics
    signal_diversity: float = 0.0  # How diverse the input signals are
    temporal_consistency: float = 0.0  # Consistency across time
    cross_validation_score: float = 0.0  # Internal validation score
    
    # Risk and timing
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    expiry_time: Optional[datetime] = None
    risk_reward_ratio: Optional[float] = None
    
    # Metadata
    timestamp: datetime = None
    timeframe: str = '1h'
    symbol: str = 'EURUSD'
    reasoning: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class SignalAggregator:
    """Aggregates multiple trading signals into a single consensus signal."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize SignalAggregator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default configuration
        self.default_config = {
            # Aggregation settings
            'default_method': AggregationMethod.ADAPTIVE_ENSEMBLE,
            'min_signals_required': 2,
            'max_signals_considered': 10,
            'signal_timeout_minutes': 30,
            
            # Weighting parameters
            'performance_weight': 0.4,
            'confidence_weight': 0.3,
            'reliability_weight': 0.2,
            'recency_weight': 0.1,
            
            # Consensus requirements
            'min_consensus_threshold': 0.6,
            'strong_consensus_threshold': 0.8,
            'conflict_resolution_method': 'confidence_weighted',
            
            # Quality filters
            'min_signal_confidence': 0.3,
            'max_signal_age_minutes': 60,
            'require_temporal_consistency': True,
            'diversity_bonus': True,
            
            # Adaptive learning
            'enable_adaptive_weights': True,
            'learning_rate': 0.01,
            'performance_window': 100,
            'weight_decay': 0.99,
            
            # Risk management
            'conservative_mode': False,
            'risk_adjustment_factor': 1.0,
            'uncertainty_penalty': 0.1,
            
            # Advanced features
            'cross_validation': True,
            'temporal_smoothing': True,
            'outlier_detection': True,
            'correlation_analysis': True,
            'regime_adaptation': True
        }
        
        # Merge with provided config
        for key, value in self.default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        # Initialize signal sources tracking
        self.signal_sources: Dict[str, SignalSource] = {}
        
        # Signal history for temporal analysis
        self.signal_history: deque = deque(maxlen=1000)
        self.aggregated_history: deque = deque(maxlen=500)
        
        # Performance tracking
        self.performance_metrics = {
            'total_aggregations': 0,
            'correct_predictions': 0,
            'false_predictions': 0,
            'accuracy': 0.0,
            'avg_confidence': 0.0,
            'avg_consensus': 0.0,
            'method_performance': {method: {'count': 0, 'accuracy': 0.0} 
                                 for method in AggregationMethod}
        }
        
        # Adaptive weights for ensemble
        self.adaptive_weights = {}
        
        logger.info("SignalAggregator initialized")
    
    def register_signal_source(self, name: str, weight: float = 1.0, 
                              **kwargs) -> SignalSource:
        """Register a new signal source.
        
        Args:
            name: Unique name for the signal source
            weight: Initial weight for the source
            **kwargs: Additional source parameters
            
        Returns:
            SignalSource object
        """
        source = SignalSource(name=name, weight=weight, **kwargs)
        self.signal_sources[name] = source
        
        logger.info(f"Registered signal source: {name} (weight: {weight})")
        return source
    
    def aggregate_signals(self, signals: List[TradingSignal], 
                         method: Optional[AggregationMethod] = None,
                         symbol: str = 'EURUSD') -> AggregatedSignal:
        """Aggregate multiple trading signals.
        
        Args:
            signals: List of trading signals to aggregate
            method: Aggregation method to use
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal with consensus result
        """
        try:
            logger.debug(f"Aggregating {len(signals)} signals for {symbol}")
            
            if not signals:
                return self._create_hold_signal(symbol, "No signals provided")
            
            # Filter and validate signals
            valid_signals = self._filter_signals(signals)
            
            if len(valid_signals) < self.config['min_signals_required']:
                return self._create_hold_signal(
                    symbol, 
                    f"Insufficient valid signals ({len(valid_signals)} < {self.config['min_signals_required']})"
                )
            
            # Determine aggregation method
            if method is None:
                method = self.config['default_method']
            
            # Update signal source tracking
            self._update_signal_sources(valid_signals)
            
            # Perform aggregation based on method
            if method == AggregationMethod.WEIGHTED_AVERAGE:
                result = self._weighted_average_aggregation(valid_signals, symbol)
            elif method == AggregationMethod.MAJORITY_VOTE:
                result = self._majority_vote_aggregation(valid_signals, symbol)
            elif method == AggregationMethod.CONFIDENCE_WEIGHTED:
                result = self._confidence_weighted_aggregation(valid_signals, symbol)
            elif method == AggregationMethod.STRENGTH_WEIGHTED:
                result = self._strength_weighted_aggregation(valid_signals, symbol)
            elif method == AggregationMethod.ADAPTIVE_ENSEMBLE:
                result = self._adaptive_ensemble_aggregation(valid_signals, symbol)
            elif method == AggregationMethod.BAYESIAN_FUSION:
                result = self._bayesian_fusion_aggregation(valid_signals, symbol)
            else:
                logger.warning(f"Unknown aggregation method: {method}, using weighted average")
                result = self._weighted_average_aggregation(valid_signals, symbol)
            
            # Set aggregation method
            result.aggregation_method = method
            
            # Calculate quality metrics
            result = self._calculate_quality_metrics(result, valid_signals)
            
            # Apply post-processing
            result = self._post_process_signal(result, valid_signals)
            
            # Store in history
            self.signal_history.extend(valid_signals)
            self.aggregated_history.append(result)
            
            # Update performance metrics
            self._update_performance_metrics(result)
            
            logger.info(f"Aggregated signal: {result.signal} "
                       f"(confidence: {result.confidence:.3f}, "
                       f"consensus: {result.consensus_level:.3f})")
            
            return result
            
        except Exception as e:
            logger.error(f"Error aggregating signals: {e}")
            return self._create_hold_signal(symbol, f"Aggregation error: {str(e)}")
    
    def _filter_signals(self, signals: List[TradingSignal]) -> List[TradingSignal]:
        """Filter and validate input signals.
        
        Args:
            signals: Input signals to filter
            
        Returns:
            List of valid signals
        """
        valid_signals = []
        current_time = datetime.now()
        
        for signal in signals:
            # Check signal age
            if signal.timestamp:
                age_minutes = (current_time - signal.timestamp).total_seconds() / 60
                if age_minutes > self.config['max_signal_age_minutes']:
                    continue
            
            # Check minimum confidence
            if signal.confidence < self.config['min_signal_confidence']:
                continue
            
            # Check for required fields
            if not signal.signal or signal.signal not in ['BUY', 'SELL', 'HOLD']:
                continue
            
            valid_signals.append(signal)
        
        # Limit number of signals
        if len(valid_signals) > self.config['max_signals_considered']:
            # Sort by confidence and take top signals
            valid_signals.sort(key=lambda s: s.confidence, reverse=True)
            valid_signals = valid_signals[:self.config['max_signals_considered']]
        
        return valid_signals
    
    def _weighted_average_aggregation(self, signals: List[TradingSignal], 
                                    symbol: str) -> AggregatedSignal:
        """Aggregate signals using weighted average.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        signal_scores = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
        total_weight = 0.0
        source_weights = {}
        
        for signal in signals:
            # Calculate weight for this signal
            weight = self._calculate_signal_weight(signal)
            
            # Add to weighted scores
            signal_scores[signal.signal] += signal.confidence * weight
            total_weight += weight
            
            # Track source weights
            source_name = getattr(signal, 'source', 'unknown')
            source_weights[source_name] = weight
        
        # Normalize scores
        if total_weight > 0:
            for signal_type in signal_scores:
                signal_scores[signal_type] /= total_weight
        
        # Determine final signal
        final_signal = max(signal_scores, key=signal_scores.get)
        final_confidence = signal_scores[final_signal]
        
        # Calculate consensus level
        consensus = self._calculate_consensus(signals, final_signal)
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=signal_scores,
            source_signals=signals,
            source_weights=source_weights,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Weighted average of {len(signals)} signals"],
            metadata={'total_weight': total_weight}
        )
    
    def _majority_vote_aggregation(self, signals: List[TradingSignal], 
                                 symbol: str) -> AggregatedSignal:
        """Aggregate signals using majority vote.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        vote_counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        confidence_sums = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
        
        for signal in signals:
            vote_counts[signal.signal] += 1
            confidence_sums[signal.signal] += signal.confidence
        
        # Find majority
        final_signal = max(vote_counts, key=vote_counts.get)
        vote_count = vote_counts[final_signal]
        
        # Calculate average confidence for winning signal
        final_confidence = (
            confidence_sums[final_signal] / vote_count if vote_count > 0 else 0.0
        )
        
        # Calculate consensus (percentage of votes for winning signal)
        consensus = vote_count / len(signals)
        
        # Calculate probability distribution
        total_votes = sum(vote_counts.values())
        probability = {k: v / total_votes for k, v in vote_counts.items()}
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=probability,
            source_signals=signals,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Majority vote: {vote_count}/{len(signals)} signals agree"],
            metadata={'vote_counts': vote_counts}
        )
    
    def _confidence_weighted_aggregation(self, signals: List[TradingSignal], 
                                       symbol: str) -> AggregatedSignal:
        """Aggregate signals weighted by confidence.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        signal_scores = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
        total_confidence = 0.0
        
        for signal in signals:
            # Weight by confidence squared (emphasize high confidence)
            weight = signal.confidence ** 2
            signal_scores[signal.signal] += weight
            total_confidence += weight
        
        # Normalize scores
        if total_confidence > 0:
            for signal_type in signal_scores:
                signal_scores[signal_type] /= total_confidence
        
        # Determine final signal
        final_signal = max(signal_scores, key=signal_scores.get)
        final_confidence = signal_scores[final_signal]
        
        # Calculate consensus
        consensus = self._calculate_consensus(signals, final_signal)
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=signal_scores,
            source_signals=signals,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Confidence-weighted aggregation of {len(signals)} signals"],
            metadata={'total_confidence': total_confidence}
        )
    
    def _strength_weighted_aggregation(self, signals: List[TradingSignal], 
                                     symbol: str) -> AggregatedSignal:
        """Aggregate signals weighted by strength.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        signal_scores = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
        total_weight = 0.0
        
        for signal in signals:
            # Convert strength to numeric weight
            strength_weight = signal.strength.value / 5.0  # Normalize to 0-1
            weight = signal.confidence * strength_weight
            
            signal_scores[signal.signal] += weight
            total_weight += weight
        
        # Normalize scores
        if total_weight > 0:
            for signal_type in signal_scores:
                signal_scores[signal_type] /= total_weight
        
        # Determine final signal
        final_signal = max(signal_scores, key=signal_scores.get)
        final_confidence = signal_scores[final_signal]
        
        # Calculate consensus
        consensus = self._calculate_consensus(signals, final_signal)
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=signal_scores,
            source_signals=signals,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Strength-weighted aggregation of {len(signals)} signals"],
            metadata={'total_weight': total_weight}
        )
    
    def _adaptive_ensemble_aggregation(self, signals: List[TradingSignal], 
                                     symbol: str) -> AggregatedSignal:
        """Aggregate signals using adaptive ensemble method.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        signal_scores = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
        total_weight = 0.0
        source_weights = {}
        
        for signal in signals:
            # Get adaptive weight for this signal source
            source_name = getattr(signal, 'source', 'unknown')
            adaptive_weight = self._get_adaptive_weight(source_name)
            
            # Combine multiple weighting factors
            confidence_weight = signal.confidence
            strength_weight = signal.strength.value / 5.0
            recency_weight = self._calculate_recency_weight(signal)
            
            # Final weight is combination of all factors
            final_weight = (
                adaptive_weight * self.config['performance_weight'] +
                confidence_weight * self.config['confidence_weight'] +
                strength_weight * 0.2 +
                recency_weight * self.config['recency_weight']
            )
            
            signal_scores[signal.signal] += signal.confidence * final_weight
            total_weight += final_weight
            source_weights[source_name] = final_weight
        
        # Normalize scores
        if total_weight > 0:
            for signal_type in signal_scores:
                signal_scores[signal_type] /= total_weight
        
        # Apply diversity bonus
        if self.config['diversity_bonus']:
            diversity_score = self._calculate_signal_diversity(signals)
            for signal_type in signal_scores:
                signal_scores[signal_type] *= (1 + diversity_score * 0.1)
        
        # Determine final signal
        final_signal = max(signal_scores, key=signal_scores.get)
        final_confidence = signal_scores[final_signal]
        
        # Calculate consensus
        consensus = self._calculate_consensus(signals, final_signal)
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=signal_scores,
            source_signals=signals,
            source_weights=source_weights,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Adaptive ensemble of {len(signals)} signals"],
            metadata={
                'total_weight': total_weight,
                'diversity_score': self._calculate_signal_diversity(signals)
            }
        )
    
    def _bayesian_fusion_aggregation(self, signals: List[TradingSignal], 
                                   symbol: str) -> AggregatedSignal:
        """Aggregate signals using Bayesian fusion.
        
        Args:
            signals: Valid signals to aggregate
            symbol: Trading symbol
            
        Returns:
            AggregatedSignal result
        """
        # Prior probabilities (uniform)
        prior = {'BUY': 1/3, 'SELL': 1/3, 'HOLD': 1/3}
        
        # Initialize posterior with prior
        posterior = prior.copy()
        
        for signal in signals:
            # Calculate likelihood for each signal type
            likelihood = {'BUY': 0.0, 'SELL': 0.0, 'HOLD': 0.0}
            
            # Signal's confidence represents likelihood of being correct
            likelihood[signal.signal] = signal.confidence
            
            # Distribute remaining probability among other signals
            remaining_prob = 1 - signal.confidence
            for sig_type in likelihood:
                if sig_type != signal.signal:
                    likelihood[sig_type] = remaining_prob / 2
            
            # Update posterior using Bayes' rule
            evidence = sum(posterior[sig_type] * likelihood[sig_type] 
                         for sig_type in posterior)
            
            if evidence > 0:
                for sig_type in posterior:
                    posterior[sig_type] = (
                        posterior[sig_type] * likelihood[sig_type] / evidence
                    )
        
        # Determine final signal
        final_signal = max(posterior, key=posterior.get)
        final_confidence = posterior[final_signal]
        
        # Calculate consensus
        consensus = self._calculate_consensus(signals, final_signal)
        
        # Calculate strength
        strength = self._calculate_aggregated_strength(final_confidence, consensus)
        
        return AggregatedSignal(
            signal=final_signal,
            confidence=final_confidence,
            strength=strength,
            probability=posterior,
            source_signals=signals,
            consensus_level=consensus,
            symbol=symbol,
            reasoning=[f"Bayesian fusion of {len(signals)} signals"],
            metadata={'prior': prior, 'posterior': posterior}
        )
    
    def _calculate_signal_weight(self, signal: TradingSignal) -> float:
        """Calculate weight for a signal based on various factors.
        
        Args:
            signal: Trading signal
            
        Returns:
            Weight value
        """
        try:
            # Base weight from confidence
            weight = signal.confidence
            
            # Adjust for signal strength
            strength_multiplier = signal.strength.value / 3.0  # Normalize
            weight *= strength_multiplier
            
            # Adjust for recency
            recency_weight = self._calculate_recency_weight(signal)
            weight *= recency_weight
            
            # Adjust for source performance if available
            source_name = getattr(signal, 'source', None)
            if source_name and source_name in self.signal_sources:
                source = self.signal_sources[source_name]
                performance_multiplier = 0.5 + source.performance_score
                weight *= performance_multiplier
            
            return max(0.01, min(10.0, weight))  # Clamp weight
            
        except Exception as e:
            logger.error(f"Error calculating signal weight: {e}")
            return 1.0
    
    def _calculate_recency_weight(self, signal: TradingSignal) -> float:
        """Calculate recency weight for a signal.
        
        Args:
            signal: Trading signal
            
        Returns:
            Recency weight (0.1 to 1.0)
        """
        try:
            if not signal.timestamp:
                return 1.0
            
            age_minutes = (datetime.now() - signal.timestamp).total_seconds() / 60
            max_age = self.config['max_signal_age_minutes']
            
            # Linear decay from 1.0 to 0.1
            weight = 1.0 - (age_minutes / max_age) * 0.9
            return max(0.1, weight)
            
        except Exception as e:
            logger.error(f"Error calculating recency weight: {e}")
            return 1.0
    
    def _get_adaptive_weight(self, source_name: str) -> float:
        """Get adaptive weight for a signal source.
        
        Args:
            source_name: Name of the signal source
            
        Returns:
            Adaptive weight
        """
        if not self.config['enable_adaptive_weights']:
            return 1.0
        
        if source_name not in self.adaptive_weights:
            self.adaptive_weights[source_name] = 1.0
        
        # Get performance-based weight
        if source_name in self.signal_sources:
            source = self.signal_sources[source_name]
            performance_weight = 0.5 + source.performance_score
            
            # Update adaptive weight with learning rate
            learning_rate = self.config['learning_rate']
            self.adaptive_weights[source_name] = (
                (1 - learning_rate) * self.adaptive_weights[source_name] +
                learning_rate * performance_weight
            )
        
        return self.adaptive_weights[source_name]
    
    def _calculate_consensus(self, signals: List[TradingSignal], 
                           final_signal: str) -> float:
        """Calculate consensus level for the final signal.
        
        Args:
            signals: Input signals
            final_signal: Final aggregated signal
            
        Returns:
            Consensus level (0.0 to 1.0)
        """
        if not signals:
            return 0.0
        
        # Count signals that agree with final signal
        agreeing_signals = sum(1 for s in signals if s.signal == final_signal)
        
        # Weight by confidence
        total_confidence = sum(s.confidence for s in signals if s.signal == final_signal)
        total_possible = sum(s.confidence for s in signals)
        
        # Combine count-based and confidence-based consensus
        count_consensus = agreeing_signals / len(signals)
        confidence_consensus = total_confidence / total_possible if total_possible > 0 else 0
        
        return (count_consensus + confidence_consensus) / 2
    
    def _calculate_aggregated_strength(self, confidence: float, 
                                     consensus: float) -> SignalStrength:
        """Calculate strength for aggregated signal.
        
        Args:
            confidence: Signal confidence
            consensus: Consensus level
            
        Returns:
            SignalStrength enum value
        """
        # Combine confidence and consensus
        combined_score = (confidence * 0.7 + consensus * 0.3)
        
        if combined_score >= 0.9:
            return SignalStrength.VERY_STRONG
        elif combined_score >= 0.75:
            return SignalStrength.STRONG
        elif combined_score >= 0.6:
            return SignalStrength.MODERATE
        elif combined_score >= 0.4:
            return SignalStrength.WEAK
        else:
            return SignalStrength.VERY_WEAK
    
    def _calculate_signal_diversity(self, signals: List[TradingSignal]) -> float:
        """Calculate diversity score for input signals.
        
        Args:
            signals: Input signals
            
        Returns:
            Diversity score (0.0 to 1.0)
        """
        try:
            if len(signals) <= 1:
                return 0.0
            
            # Count unique signal types
            signal_types = set(s.signal for s in signals)
            type_diversity = len(signal_types) / 3  # Max 3 types (BUY, SELL, HOLD)
            
            # Calculate confidence diversity (standard deviation)
            confidences = [s.confidence for s in signals]
            confidence_std = np.std(confidences) if len(confidences) > 1 else 0
            confidence_diversity = min(1.0, confidence_std * 2)  # Normalize
            
            # Calculate source diversity if available
            sources = set(getattr(s, 'source', 'unknown') for s in signals)
            source_diversity = len(sources) / len(signals)
            
            # Combine diversity measures
            return (type_diversity + confidence_diversity + source_diversity) / 3
            
        except Exception as e:
            logger.error(f"Error calculating signal diversity: {e}")
            return 0.0
    
    def _calculate_quality_metrics(self, result: AggregatedSignal, 
                                 signals: List[TradingSignal]) -> AggregatedSignal:
        """Calculate quality metrics for aggregated signal.
        
        Args:
            result: Aggregated signal result
            signals: Input signals
            
        Returns:
            Updated result with quality metrics
        """
        try:
            # Signal diversity
            result.signal_diversity = self._calculate_signal_diversity(signals)
            
            # Temporal consistency
            result.temporal_consistency = self._calculate_temporal_consistency(signals)
            
            # Cross-validation score
            if self.config['cross_validation']:
                result.cross_validation_score = self._calculate_cross_validation_score(signals)
            
            return result
            
        except Exception as e:
            logger.error(f"Error calculating quality metrics: {e}")
            return result
    
    def _calculate_temporal_consistency(self, signals: List[TradingSignal]) -> float:
        """Calculate temporal consistency of signals.
        
        Args:
            signals: Input signals
            
        Returns:
            Temporal consistency score (0.0 to 1.0)
        """
        try:
            if len(signals) <= 1:
                return 1.0
            
            # Sort signals by timestamp
            timestamped_signals = [s for s in signals if s.timestamp]
            if len(timestamped_signals) <= 1:
                return 1.0
            
            timestamped_signals.sort(key=lambda s: s.timestamp)
            
            # Calculate consistency in signal direction over time
            consistent_count = 0
            total_pairs = 0
            
            for i in range(len(timestamped_signals) - 1):
                current_signal = timestamped_signals[i]
                next_signal = timestamped_signals[i + 1]
                
                # Check if signals are consistent
                if current_signal.signal == next_signal.signal:
                    consistent_count += 1
                elif current_signal.signal == 'HOLD' or next_signal.signal == 'HOLD':
                    consistent_count += 0.5  # Partial consistency
                
                total_pairs += 1
            
            return consistent_count / total_pairs if total_pairs > 0 else 1.0
            
        except Exception as e:
            logger.error(f"Error calculating temporal consistency: {e}")
            return 0.5
    
    def _calculate_cross_validation_score(self, signals: List[TradingSignal]) -> float:
        """Calculate cross-validation score for signal reliability.
        
        Args:
            signals: Input signals
            
        Returns:
            Cross-validation score (0.0 to 1.0)
        """
        try:
            # This is a simplified cross-validation
            # In practice, this would use historical data
            
            if len(signals) < 3:
                return 0.5
            
            # Calculate agreement between different signal subsets
            total_score = 0.0
            num_tests = 0
            
            # Test different combinations
            for i in range(len(signals)):
                # Leave one out
                test_signals = signals[:i] + signals[i+1:]
                
                if len(test_signals) >= 2:
                    # Aggregate without the left-out signal
                    test_result = self._simple_aggregation(test_signals)
                    
                    # Compare with the left-out signal
                    left_out = signals[i]
                    
                    if test_result['signal'] == left_out.signal:
                        total_score += 1.0
                    elif test_result['signal'] == 'HOLD' or left_out.signal == 'HOLD':
                        total_score += 0.5
                    
                    num_tests += 1
            
            return total_score / num_tests if num_tests > 0 else 0.5
            
        except Exception as e:
            logger.error(f"Error calculating cross-validation score: {e}")
            return 0.5
    
    def _simple_aggregation(self, signals: List[TradingSignal]) -> Dict[str, Any]:
        """Simple aggregation for cross-validation.
        
        Args:
            signals: Signals to aggregate
            
        Returns:
            Simple aggregation result
        """
        if not signals:
            return {'signal': 'HOLD', 'confidence': 0.0}
        
        # Simple majority vote
        vote_counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        for signal in signals:
            vote_counts[signal.signal] += 1
        
        final_signal = max(vote_counts, key=vote_counts.get)
        confidence = vote_counts[final_signal] / len(signals)
        
        return {'signal': final_signal, 'confidence': confidence}
    
    def _post_process_signal(self, result: AggregatedSignal, 
                           signals: List[TradingSignal]) -> AggregatedSignal:
        """Apply post-processing to the aggregated signal.
        
        Args:
            result: Aggregated signal result
            signals: Input signals
            
        Returns:
            Post-processed result
        """
        try:
            # Apply conservative mode adjustments
            if self.config['conservative_mode']:
                result.confidence *= 0.9
                
                if result.confidence < 0.7 and result.signal != 'HOLD':
                    result.signal = 'HOLD'
                    result.reasoning.append("Conservative mode: reduced to HOLD")
            
            # Apply uncertainty penalty
            if result.consensus_level < self.config['min_consensus_threshold']:
                penalty = self.config['uncertainty_penalty']
                result.confidence *= (1 - penalty)
                result.warnings.append(f"Low consensus: {result.consensus_level:.3f}")
            
            # Temporal smoothing
            if self.config['temporal_smoothing'] and len(self.aggregated_history) > 0:
                result = self._apply_temporal_smoothing(result)
            
            # Outlier detection
            if self.config['outlier_detection']:
                result = self._detect_outliers(result, signals)
            
            # Final strength recalculation
            result.strength = self._calculate_aggregated_strength(
                result.confidence, result.consensus_level
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in post-processing: {e}")
            return result
    
    def _apply_temporal_smoothing(self, result: AggregatedSignal) -> AggregatedSignal:
        """Apply temporal smoothing to reduce signal noise.
        
        Args:
            result: Current aggregated signal
            
        Returns:
            Smoothed result
        """
        try:
            if len(self.aggregated_history) == 0:
                return result
            
            # Get recent signals
            recent_signals = list(self.aggregated_history)[-3:]
            
            # Calculate smoothed confidence
            confidences = [s.confidence for s in recent_signals] + [result.confidence]
            weights = [0.1, 0.2, 0.3, 0.4]  # More weight on recent
            
            if len(confidences) == len(weights):
                smoothed_confidence = sum(c * w for c, w in zip(confidences, weights))
                result.confidence = smoothed_confidence
                result.reasoning.append("Applied temporal smoothing")
            
            return result
            
        except Exception as e:
            logger.error(f"Error applying temporal smoothing: {e}")
            return result
    
    def _detect_outliers(self, result: AggregatedSignal, 
                        signals: List[TradingSignal]) -> AggregatedSignal:
        """Detect and handle outlier signals.
        
        Args:
            result: Aggregated signal result
            signals: Input signals
            
        Returns:
            Result with outlier handling
        """
        try:
            if len(signals) < 3:
                return result
            
            # Calculate confidence statistics
            confidences = [s.confidence for s in signals]
            mean_conf = np.mean(confidences)
            std_conf = np.std(confidences)
            
            # Identify outliers (signals > 2 std deviations from mean)
            outliers = []
            for i, signal in enumerate(signals):
                if abs(signal.confidence - mean_conf) > 2 * std_conf:
                    outliers.append(i)
            
            if outliers:
                result.warnings.append(f"Detected {len(outliers)} outlier signals")
                result.metadata['outliers'] = len(outliers)
                
                # Reduce confidence if many outliers
                if len(outliers) > len(signals) * 0.3:  # More than 30% outliers
                    result.confidence *= 0.9
                    result.reasoning.append("Confidence reduced due to outliers")
            
            return result
            
        except Exception as e:
            logger.error(f"Error detecting outliers: {e}")
            return result
    
    def _update_signal_sources(self, signals: List[TradingSignal]):
        """Update signal source tracking.
        
        Args:
            signals: Input signals
        """
        try:
            for signal in signals:
                source_name = getattr(signal, 'source', 'unknown')
                
                if source_name not in self.signal_sources:
                    self.register_signal_source(source_name)
                
                source = self.signal_sources[source_name]
                source.signal_count += 1
                source.last_update = datetime.now()
                
                # Update average confidence
                source.avg_confidence = (
                    (source.avg_confidence * (source.signal_count - 1) + signal.confidence) /
                    source.signal_count
                )
                
        except Exception as e:
            logger.error(f"Error updating signal sources: {e}")
    
    def _update_performance_metrics(self, result: AggregatedSignal):
        """Update aggregator performance metrics.
        
        Args:
            result: Aggregated signal result
        """
        try:
            self.performance_metrics['total_aggregations'] += 1
            
            # Update average confidence
            total = self.performance_metrics['total_aggregations']
            self.performance_metrics['avg_confidence'] = (
                (self.performance_metrics['avg_confidence'] * (total - 1) + result.confidence) / total
            )
            
            # Update average consensus
            self.performance_metrics['avg_consensus'] = (
                (self.performance_metrics['avg_consensus'] * (total - 1) + result.consensus_level) / total
            )
            
            # Update method performance
            method = result.aggregation_method
            if method in self.performance_metrics['method_performance']:
                self.performance_metrics['method_performance'][method]['count'] += 1
            
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
    
    def _create_hold_signal(self, symbol: str = 'EURUSD', 
                           reason: str = None) -> AggregatedSignal:
        """Create a HOLD aggregated signal.
        
        Args:
            symbol: Trading symbol
            reason: Reason for HOLD signal
            
        Returns:
            AggregatedSignal with HOLD
        """
        reasoning = [reason] if reason else ["No valid signals to aggregate"]
        
        return AggregatedSignal(
            signal='HOLD',
            confidence=0.0,
            strength=SignalStrength.VERY_WEAK,
            probability={'BUY': 0.33, 'SELL': 0.33, 'HOLD': 0.34},
            consensus_level=0.0,
            symbol=symbol,
            reasoning=reasoning
        )
    
    def update_source_performance(self, source_name: str, correct: bool, 
                                 confidence: float):
        """Update performance for a signal source.
        
        Args:
            source_name: Name of the signal source
            correct: Whether the prediction was correct
            confidence: Confidence of the prediction
        """
        if source_name in self.signal_sources:
            self.signal_sources[source_name].update_performance(correct, confidence)
            logger.debug(f"Updated performance for {source_name}: "
                        f"accuracy={self.signal_sources[source_name].accuracy:.3f}")
    
    def get_source_performance(self) -> Dict[str, Dict[str, Any]]:
        """Get performance metrics for all signal sources.
        
        Returns:
            Dictionary with source performance data
        """
        return {
            name: {
                'accuracy': source.accuracy,
                'signal_count': source.signal_count,
                'avg_confidence': source.avg_confidence,
                'performance_score': source.performance_score,
                'reliability': source.reliability,
                'weight': source.weight
            }
            for name, source in self.signal_sources.items()
        }
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get aggregator performance metrics.
        
        Returns:
            Dictionary with performance metrics
        """
        return self.performance_metrics.copy()
    
    def reset_performance(self):
        """Reset all performance metrics."""
        self.performance_metrics = {
            'total_aggregations': 0,
            'correct_predictions': 0,
            'false_predictions': 0,
            'accuracy': 0.0,
            'avg_confidence': 0.0,
            'avg_consensus': 0.0,
            'method_performance': {method: {'count': 0, 'accuracy': 0.0} 
                                 for method in AggregationMethod}
        }
        
        for source in self.signal_sources.values():
            source.signal_count = 0
            source.correct_predictions = 0
            source.false_predictions = 0
            source.avg_confidence = 0.0
            source.performance_score = 0.5
            source.reliability = 0.5
        
        self.adaptive_weights.clear()
        self.signal_history.clear()
        self.aggregated_history.clear()
        
        logger.info("Performance metrics reset")