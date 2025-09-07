"""Support and resistance level identification module."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from loguru import logger
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN


@dataclass
class SupportResistanceLevel:
    """Support or resistance level."""
    price: float
    level_type: str  # 'support', 'resistance'
    strength: float  # 0-1, based on number of touches and volume
    touches: int  # Number of times price touched this level
    last_touch_index: int  # Index of last touch
    confidence: float  # 0-1, confidence in the level
    zone_range: Tuple[float, float]  # (min_price, max_price) for the zone
    metadata: Dict[str, Any] = None


@dataclass
class SRAnalysis:
    """Support and resistance analysis result."""
    current_price: float
    nearest_support: Optional[SupportResistanceLevel]
    nearest_resistance: Optional[SupportResistanceLevel]
    all_supports: List[SupportResistanceLevel]
    all_resistances: List[SupportResistanceLevel]
    price_position: str  # 'between_levels', 'above_resistance', 'below_support'
    signal: str  # 'buy', 'sell', 'neutral'
    strength: float  # 0-1
    metadata: Dict[str, Any] = None


class SupportResistance:
    """Advanced support and resistance level identification."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize support and resistance analyzer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default parameters
        self.default_params = {
            'min_touches': 2,  # Minimum touches to confirm a level
            'touch_threshold': 0.002,  # 0.2% threshold for considering a touch
            'zone_width': 0.001,  # 0.1% width for support/resistance zones
            'min_distance_between_levels': 0.005,  # 0.5% minimum distance between levels
            'lookback_period': 100,  # Number of candles to look back
            'peak_prominence': 0.01,  # Minimum prominence for peak detection
            'volume_weight': 0.3,  # Weight of volume in strength calculation
            'recency_weight': 0.2,  # Weight of recency in strength calculation
            'clustering_eps': 0.003,  # DBSCAN epsilon for price clustering
            'min_cluster_size': 2  # Minimum cluster size for DBSCAN
        }
        
        # Merge with provided config
        for key, value in self.default_params.items():
            if key not in self.config:
                self.config[key] = value
    
    def identify_levels(self, data: pd.DataFrame) -> SRAnalysis:
        """Identify support and resistance levels.
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            Support and resistance analysis
        """
        if data.empty or len(data) < 20:
            logger.warning("Insufficient data for support/resistance analysis")
            return self._empty_analysis(data['close'].iloc[-1] if not data.empty else 0.0)
        
        try:
            # Limit data to lookback period
            lookback = min(self.config['lookback_period'], len(data))
            recent_data = data.tail(lookback).copy()
            
            # Find pivot points
            pivot_highs, pivot_lows = self._find_pivot_points(recent_data)
            
            # Cluster similar price levels
            resistance_levels = self._cluster_levels(pivot_highs, recent_data, 'resistance')
            support_levels = self._cluster_levels(pivot_lows, recent_data, 'support')
            
            # Calculate level strength
            resistance_levels = self._calculate_level_strength(resistance_levels, recent_data)
            support_levels = self._calculate_level_strength(support_levels, recent_data)
            
            # Filter and sort levels
            resistance_levels = self._filter_levels(resistance_levels)
            support_levels = self._filter_levels(support_levels)
            
            # Analyze current price position
            current_price = data['close'].iloc[-1]
            analysis = self._analyze_price_position(
                current_price, support_levels, resistance_levels, recent_data
            )
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error identifying support/resistance levels: {e}")
            return self._empty_analysis(data['close'].iloc[-1] if not data.empty else 0.0)
    
    def _find_pivot_points(self, data: pd.DataFrame) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        """Find pivot highs and lows.
        
        Returns:
            Tuple of (pivot_highs, pivot_lows) as lists of (index, price)
        """
        highs = data['high'].values
        lows = data['low'].values
        
        # Find peaks and troughs using scipy
        prominence = self.config['peak_prominence'] * np.mean(highs)
        
        # Find resistance levels (peaks in highs)
        high_peaks, high_properties = find_peaks(
            highs, 
            prominence=prominence,
            distance=5  # Minimum distance between peaks
        )
        
        # Find support levels (peaks in inverted lows)
        low_peaks, low_properties = find_peaks(
            -lows,
            prominence=prominence,
            distance=5
        )
        
        # Convert to (index, price) tuples
        pivot_highs = [(idx, highs[idx]) for idx in high_peaks]
        pivot_lows = [(idx, lows[idx]) for idx in low_peaks]
        
        return pivot_highs, pivot_lows
    
    def _cluster_levels(self, pivots: List[Tuple[int, float]], data: pd.DataFrame, level_type: str) -> List[SupportResistanceLevel]:
        """Cluster similar price levels using DBSCAN.
        
        Args:
            pivots: List of (index, price) tuples
            data: OHLCV data
            level_type: 'support' or 'resistance'
            
        Returns:
            List of clustered support/resistance levels
        """
        if len(pivots) < 2:
            return []
        
        # Extract prices for clustering
        prices = np.array([price for _, price in pivots]).reshape(-1, 1)
        
        # Normalize epsilon based on price range
        price_range = prices.max() - prices.min()
        eps = self.config['clustering_eps'] * np.mean(prices)
        
        # Perform clustering
        clustering = DBSCAN(
            eps=eps,
            min_samples=self.config['min_cluster_size']
        ).fit(prices)
        
        levels = []
        
        # Process each cluster
        for cluster_id in set(clustering.labels_):
            if cluster_id == -1:  # Noise points
                continue
            
            # Get points in this cluster
            cluster_mask = clustering.labels_ == cluster_id
            cluster_pivots = [pivots[i] for i in range(len(pivots)) if cluster_mask[i]]
            
            if len(cluster_pivots) >= self.config['min_touches']:
                # Calculate cluster statistics
                cluster_prices = [price for _, price in cluster_pivots]
                cluster_indices = [idx for idx, _ in cluster_pivots]
                
                avg_price = np.mean(cluster_prices)
                min_price = min(cluster_prices)
                max_price = max(cluster_prices)
                
                # Create support/resistance level
                level = SupportResistanceLevel(
                    price=avg_price,
                    level_type=level_type,
                    strength=0.0,  # Will be calculated later
                    touches=len(cluster_pivots),
                    last_touch_index=max(cluster_indices),
                    confidence=0.0,  # Will be calculated later
                    zone_range=(min_price, max_price),
                    metadata={
                        'cluster_id': cluster_id,
                        'pivot_indices': cluster_indices,
                        'price_std': np.std(cluster_prices)
                    }
                )
                
                levels.append(level)
        
        return levels
    
    def _calculate_level_strength(self, levels: List[SupportResistanceLevel], data: pd.DataFrame) -> List[SupportResistanceLevel]:
        """Calculate strength for each level.
        
        Args:
            levels: List of support/resistance levels
            data: OHLCV data
            
        Returns:
            Updated levels with calculated strength
        """
        for level in levels:
            try:
                # Base strength from number of touches
                touch_strength = min(level.touches / 5.0, 1.0)
                
                # Volume strength (if volume data available)
                volume_strength = 0.0
                if 'volume' in data.columns and data['volume'].sum() > 0:
                    # Calculate average volume at touch points
                    touch_volumes = []
                    for idx in level.metadata['pivot_indices']:
                        if idx < len(data):
                            touch_volumes.append(data['volume'].iloc[idx])
                    
                    if touch_volumes:
                        avg_touch_volume = np.mean(touch_volumes)
                        avg_total_volume = data['volume'].mean()
                        volume_strength = min(avg_touch_volume / avg_total_volume, 2.0) / 2.0
                
                # Recency strength (more recent touches are stronger)
                recency_strength = 0.0
                if level.last_touch_index >= 0:
                    days_since_touch = len(data) - level.last_touch_index - 1
                    recency_strength = max(0.0, 1.0 - (days_since_touch / 50.0))
                
                # Price consistency strength
                price_consistency = 1.0 - (level.metadata['price_std'] / level.price)
                price_consistency = max(0.0, min(1.0, price_consistency))
                
                # Combined strength
                strength = (
                    touch_strength * 0.4 +
                    volume_strength * self.config['volume_weight'] +
                    recency_strength * self.config['recency_weight'] +
                    price_consistency * 0.1
                )
                
                level.strength = min(1.0, strength)
                
                # Calculate confidence based on multiple factors
                confidence = (
                    (level.touches / 10.0) * 0.3 +
                    level.strength * 0.4 +
                    price_consistency * 0.3
                )
                
                level.confidence = min(1.0, confidence)
                
            except Exception as e:
                logger.error(f"Error calculating level strength: {e}")
                level.strength = 0.5
                level.confidence = 0.5
        
        return levels
    
    def _filter_levels(self, levels: List[SupportResistanceLevel]) -> List[SupportResistanceLevel]:
        """Filter and sort levels by strength.
        
        Args:
            levels: List of support/resistance levels
            
        Returns:
            Filtered and sorted levels
        """
        # Filter by minimum touches and confidence
        filtered_levels = [
            level for level in levels
            if level.touches >= self.config['min_touches'] and level.confidence > 0.3
        ]
        
        # Remove levels that are too close to each other
        final_levels = []
        sorted_levels = sorted(filtered_levels, key=lambda x: x.price)
        
        for level in sorted_levels:
            is_too_close = False
            for existing_level in final_levels:
                price_diff = abs(level.price - existing_level.price) / existing_level.price
                if price_diff < self.config['min_distance_between_levels']:
                    # Keep the stronger level
                    if level.strength > existing_level.strength:
                        final_levels.remove(existing_level)
                    else:
                        is_too_close = True
                    break
            
            if not is_too_close:
                final_levels.append(level)
        
        # Sort by strength (strongest first)
        final_levels.sort(key=lambda x: x.strength, reverse=True)
        
        # Limit to top levels
        return final_levels[:10]
    
    def _analyze_price_position(self, current_price: float, supports: List[SupportResistanceLevel], 
                              resistances: List[SupportResistanceLevel], data: pd.DataFrame) -> SRAnalysis:
        """Analyze current price position relative to support/resistance levels.
        
        Args:
            current_price: Current market price
            supports: List of support levels
            resistances: List of resistance levels
            data: OHLCV data
            
        Returns:
            Support/resistance analysis
        """
        # Find nearest levels
        nearest_support = None
        nearest_resistance = None
        
        # Find nearest support (below current price)
        supports_below = [s for s in supports if s.price < current_price]
        if supports_below:
            nearest_support = max(supports_below, key=lambda x: x.price)
        
        # Find nearest resistance (above current price)
        resistances_above = [r for r in resistances if r.price > current_price]
        if resistances_above:
            nearest_resistance = min(resistances_above, key=lambda x: x.price)
        
        # Determine price position
        if nearest_support and nearest_resistance:
            price_position = 'between_levels'
        elif nearest_resistance and not nearest_support:
            price_position = 'below_support'
        elif nearest_support and not nearest_resistance:
            price_position = 'above_resistance'
        else:
            price_position = 'no_clear_levels'
        
        # Generate trading signal
        signal, strength = self._generate_sr_signal(
            current_price, nearest_support, nearest_resistance, data
        )
        
        # Calculate additional metadata
        metadata = {
            'total_support_levels': len(supports),
            'total_resistance_levels': len(resistances),
            'price_position': price_position
        }
        
        if nearest_support:
            support_distance = (current_price - nearest_support.price) / current_price
            metadata['support_distance_pct'] = round(support_distance * 100, 2)
        
        if nearest_resistance:
            resistance_distance = (nearest_resistance.price - current_price) / current_price
            metadata['resistance_distance_pct'] = round(resistance_distance * 100, 2)
        
        return SRAnalysis(
            current_price=current_price,
            nearest_support=nearest_support,
            nearest_resistance=nearest_resistance,
            all_supports=supports,
            all_resistances=resistances,
            price_position=price_position,
            signal=signal,
            strength=strength,
            metadata=metadata
        )
    
    def _generate_sr_signal(self, current_price: float, nearest_support: Optional[SupportResistanceLevel],
                           nearest_resistance: Optional[SupportResistanceLevel], data: pd.DataFrame) -> Tuple[str, float]:
        """Generate trading signal based on support/resistance analysis.
        
        Args:
            current_price: Current market price
            nearest_support: Nearest support level
            nearest_resistance: Nearest resistance level
            data: OHLCV data
            
        Returns:
            Tuple of (signal, strength)
        """
        signal = 'neutral'
        strength = 0.0
        
        try:
            # Check if price is near support (potential bounce)
            if nearest_support:
                support_distance = (current_price - nearest_support.price) / current_price
                
                if support_distance < 0.01:  # Within 1% of support
                    # Check for bounce signals
                    recent_low = data['low'].tail(5).min()
                    if recent_low <= nearest_support.price * 1.005:  # Touched support
                        signal = 'buy'
                        strength = nearest_support.strength * 0.8
                        
                        # Increase strength if there's volume confirmation
                        if 'volume' in data.columns:
                            recent_volume = data['volume'].tail(3).mean()
                            avg_volume = data['volume'].tail(20).mean()
                            if recent_volume > avg_volume * 1.2:
                                strength = min(1.0, strength * 1.2)
            
            # Check if price is near resistance (potential rejection)
            if nearest_resistance:
                resistance_distance = (nearest_resistance.price - current_price) / current_price
                
                if resistance_distance < 0.01:  # Within 1% of resistance
                    # Check for rejection signals
                    recent_high = data['high'].tail(5).max()
                    if recent_high >= nearest_resistance.price * 0.995:  # Touched resistance
                        signal = 'sell'
                        strength = nearest_resistance.strength * 0.8
                        
                        # Increase strength if there's volume confirmation
                        if 'volume' in data.columns:
                            recent_volume = data['volume'].tail(3).mean()
                            avg_volume = data['volume'].tail(20).mean()
                            if recent_volume > avg_volume * 1.2:
                                strength = min(1.0, strength * 1.2)
            
            # Check for breakout signals
            if nearest_resistance and current_price > nearest_resistance.price:
                # Potential breakout above resistance
                breakout_strength = (current_price - nearest_resistance.price) / nearest_resistance.price
                if breakout_strength > 0.002:  # 0.2% breakout
                    signal = 'buy'
                    strength = min(0.9, nearest_resistance.strength + breakout_strength * 10)
            
            if nearest_support and current_price < nearest_support.price:
                # Potential breakdown below support
                breakdown_strength = (nearest_support.price - current_price) / nearest_support.price
                if breakdown_strength > 0.002:  # 0.2% breakdown
                    signal = 'sell'
                    strength = min(0.9, nearest_support.strength + breakdown_strength * 10)
            
        except Exception as e:
            logger.error(f"Error generating S/R signal: {e}")
        
        return signal, strength
    
    def _empty_analysis(self, current_price: float) -> SRAnalysis:
        """Return empty analysis when insufficient data."""
        return SRAnalysis(
            current_price=current_price,
            nearest_support=None,
            nearest_resistance=None,
            all_supports=[],
            all_resistances=[],
            price_position='no_clear_levels',
            signal='neutral',
            strength=0.0,
            metadata={'error': 'insufficient_data'}
        )
    
    def get_key_levels(self, analysis: SRAnalysis, max_levels: int = 5) -> Dict[str, List[Dict[str, Any]]]:
        """Get key support and resistance levels for display.
        
        Args:
            analysis: Support/resistance analysis
            max_levels: Maximum number of levels to return
            
        Returns:
            Dictionary with key levels
        """
        supports = []
        resistances = []
        
        # Format support levels
        for level in analysis.all_supports[:max_levels]:
            supports.append({
                'price': round(level.price, 4),
                'strength': round(level.strength, 3),
                'touches': level.touches,
                'confidence': round(level.confidence, 3),
                'distance_pct': round((analysis.current_price - level.price) / analysis.current_price * 100, 2)
            })
        
        # Format resistance levels
        for level in analysis.all_resistances[:max_levels]:
            resistances.append({
                'price': round(level.price, 4),
                'strength': round(level.strength, 3),
                'touches': level.touches,
                'confidence': round(level.confidence, 3),
                'distance_pct': round((level.price - analysis.current_price) / analysis.current_price * 100, 2)
            })
        
        return {
            'supports': supports,
            'resistances': resistances,
            'current_price': analysis.current_price,
            'signal': analysis.signal,
            'strength': round(analysis.strength, 3)
        }
    
    def calculate_risk_reward(self, analysis: SRAnalysis, entry_price: float, 
                            signal: str) -> Dict[str, Any]:
        """Calculate risk/reward ratio based on support/resistance levels.
        
        Args:
            analysis: Support/resistance analysis
            entry_price: Proposed entry price
            signal: Trading signal ('buy' or 'sell')
            
        Returns:
            Risk/reward analysis
        """
        if signal == 'buy':
            # For buy signal, stop loss at support, target at resistance
            stop_loss = analysis.nearest_support.price if analysis.nearest_support else entry_price * 0.98
            target = analysis.nearest_resistance.price if analysis.nearest_resistance else entry_price * 1.02
            
            risk = entry_price - stop_loss
            reward = target - entry_price
            
        elif signal == 'sell':
            # For sell signal, stop loss at resistance, target at support
            stop_loss = analysis.nearest_resistance.price if analysis.nearest_resistance else entry_price * 1.02
            target = analysis.nearest_support.price if analysis.nearest_support else entry_price * 0.98
            
            risk = stop_loss - entry_price
            reward = entry_price - target
            
        else:
            return {'error': 'Invalid signal for risk/reward calculation'}
        
        risk_reward_ratio = reward / risk if risk > 0 else 0
        
        return {
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'target': target,
            'risk': risk,
            'reward': reward,
            'risk_reward_ratio': round(risk_reward_ratio, 2),
            'risk_pct': round((risk / entry_price) * 100, 2),
            'reward_pct': round((reward / entry_price) * 100, 2)
        }