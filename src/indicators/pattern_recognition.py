"""Pattern recognition module for identifying chart patterns and candlestick formations."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from loguru import logger


@dataclass
class PatternResult:
    """Result of pattern recognition."""
    name: str
    pattern_type: str  # 'bullish', 'bearish', 'neutral', 'reversal', 'continuation'
    confidence: float  # 0-1
    signal: str  # 'buy', 'sell', 'neutral'
    strength: float  # 0-1
    start_index: int
    end_index: int
    metadata: Dict[str, Any] = None


class PatternRecognition:
    """Advanced pattern recognition for technical analysis."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize pattern recognition with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Default parameters
        self.default_params = {
            'min_pattern_length': 5,
            'max_pattern_length': 50,
            'trend_threshold': 0.02,  # 2% price change for trend identification
            'volume_threshold': 1.2,  # Volume spike threshold
            'doji_threshold': 0.1,  # Body size threshold for doji
            'hammer_ratio': 2.0,  # Shadow to body ratio for hammer
            'engulfing_threshold': 1.0  # Size threshold for engulfing patterns
        }
        
        # Merge with provided config
        for key, value in self.default_params.items():
            if key not in self.config:
                self.config[key] = value
    
    def identify_all_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Identify all patterns in the given data.
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            List of identified patterns
        """
        if data.empty or len(data) < 10:
            logger.warning("Insufficient data for pattern recognition")
            return []
        
        patterns = []
        
        try:
            # Candlestick patterns
            patterns.extend(self._identify_candlestick_patterns(data))
            
            # Chart patterns
            patterns.extend(self._identify_chart_patterns(data))
            
            # Volume patterns
            patterns.extend(self._identify_volume_patterns(data))
            
            # Price action patterns
            patterns.extend(self._identify_price_action_patterns(data))
            
        except Exception as e:
            logger.error(f"Error in pattern recognition: {e}")
        
        # Sort patterns by confidence
        patterns.sort(key=lambda x: x.confidence, reverse=True)
        
        return patterns
    
    def _identify_candlestick_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Identify candlestick patterns."""
        patterns = []
        
        # Calculate candlestick properties
        data = data.copy()
        data['body'] = abs(data['close'] - data['open'])
        data['upper_shadow'] = data['high'] - data[['open', 'close']].max(axis=1)
        data['lower_shadow'] = data[['open', 'close']].min(axis=1) - data['low']
        data['total_range'] = data['high'] - data['low']
        data['body_ratio'] = data['body'] / data['total_range']
        
        # Identify individual candlestick patterns
        for i in range(2, len(data)):
            current = data.iloc[i]
            prev1 = data.iloc[i-1]
            prev2 = data.iloc[i-2]
            
            # Doji
            doji_pattern = self._check_doji(current)
            if doji_pattern:
                patterns.append(doji_pattern._replace(
                    start_index=i,
                    end_index=i
                ))
            
            # Hammer/Hanging Man
            hammer_pattern = self._check_hammer(current, prev1)
            if hammer_pattern:
                patterns.append(hammer_pattern._replace(
                    start_index=i,
                    end_index=i
                ))
            
            # Shooting Star/Inverted Hammer
            shooting_star_pattern = self._check_shooting_star(current, prev1)
            if shooting_star_pattern:
                patterns.append(shooting_star_pattern._replace(
                    start_index=i,
                    end_index=i
                ))
            
            # Engulfing patterns
            engulfing_pattern = self._check_engulfing(current, prev1)
            if engulfing_pattern:
                patterns.append(engulfing_pattern._replace(
                    start_index=i-1,
                    end_index=i
                ))
            
            # Morning/Evening Star
            star_pattern = self._check_star_pattern(current, prev1, prev2)
            if star_pattern:
                patterns.append(star_pattern._replace(
                    start_index=i-2,
                    end_index=i
                ))
            
            # Harami patterns
            harami_pattern = self._check_harami(current, prev1)
            if harami_pattern:
                patterns.append(harami_pattern._replace(
                    start_index=i-1,
                    end_index=i
                ))
        
        return patterns
    
    def _check_doji(self, candle: pd.Series) -> Optional[PatternResult]:
        """Check for Doji pattern."""
        try:
            body_ratio = candle['body_ratio']
            
            if body_ratio < self.config['doji_threshold']:
                # Determine doji type and signal
                upper_shadow = candle['upper_shadow']
                lower_shadow = candle['lower_shadow']
                total_range = candle['total_range']
                
                if upper_shadow > lower_shadow * 2:
                    # Dragonfly Doji
                    pattern_type = 'bullish'
                    signal = 'buy'
                    confidence = 0.7
                elif lower_shadow > upper_shadow * 2:
                    # Gravestone Doji
                    pattern_type = 'bearish'
                    signal = 'sell'
                    confidence = 0.7
                else:
                    # Standard Doji
                    pattern_type = 'neutral'
                    signal = 'neutral'
                    confidence = 0.5
                
                return PatternResult(
                    name='Doji',
                    pattern_type=pattern_type,
                    confidence=confidence,
                    signal=signal,
                    strength=confidence,
                    start_index=0,
                    end_index=0,
                    metadata={
                        'body_ratio': body_ratio,
                        'upper_shadow': upper_shadow,
                        'lower_shadow': lower_shadow
                    }
                )
        except Exception as e:
            logger.error(f"Error checking Doji pattern: {e}")
        
        return None
    
    def _check_hammer(self, current: pd.Series, prev: pd.Series) -> Optional[PatternResult]:
        """Check for Hammer/Hanging Man pattern."""
        try:
            body = current['body']
            lower_shadow = current['lower_shadow']
            upper_shadow = current['upper_shadow']
            
            # Hammer criteria
            if (lower_shadow >= body * self.config['hammer_ratio'] and
                upper_shadow <= body * 0.5 and
                body > 0):
                
                # Determine if it's a hammer (bullish) or hanging man (bearish)
                prev_trend = 'down' if prev['close'] < prev['open'] else 'up'
                
                if prev_trend == 'down':
                    # Hammer (bullish reversal)
                    return PatternResult(
                        name='Hammer',
                        pattern_type='bullish',
                        confidence=0.75,
                        signal='buy',
                        strength=0.75,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'lower_shadow_ratio': lower_shadow / body,
                            'upper_shadow_ratio': upper_shadow / body
                        }
                    )
                else:
                    # Hanging Man (bearish reversal)
                    return PatternResult(
                        name='Hanging_Man',
                        pattern_type='bearish',
                        confidence=0.65,
                        signal='sell',
                        strength=0.65,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'lower_shadow_ratio': lower_shadow / body,
                            'upper_shadow_ratio': upper_shadow / body
                        }
                    )
        except Exception as e:
            logger.error(f"Error checking Hammer pattern: {e}")
        
        return None
    
    def _check_shooting_star(self, current: pd.Series, prev: pd.Series) -> Optional[PatternResult]:
        """Check for Shooting Star/Inverted Hammer pattern."""
        try:
            body = current['body']
            upper_shadow = current['upper_shadow']
            lower_shadow = current['lower_shadow']
            
            # Shooting star criteria
            if (upper_shadow >= body * self.config['hammer_ratio'] and
                lower_shadow <= body * 0.5 and
                body > 0):
                
                prev_trend = 'up' if prev['close'] > prev['open'] else 'down'
                
                if prev_trend == 'up':
                    # Shooting Star (bearish reversal)
                    return PatternResult(
                        name='Shooting_Star',
                        pattern_type='bearish',
                        confidence=0.75,
                        signal='sell',
                        strength=0.75,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'upper_shadow_ratio': upper_shadow / body,
                            'lower_shadow_ratio': lower_shadow / body
                        }
                    )
                else:
                    # Inverted Hammer (bullish reversal)
                    return PatternResult(
                        name='Inverted_Hammer',
                        pattern_type='bullish',
                        confidence=0.65,
                        signal='buy',
                        strength=0.65,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'upper_shadow_ratio': upper_shadow / body,
                            'lower_shadow_ratio': lower_shadow / body
                        }
                    )
        except Exception as e:
            logger.error(f"Error checking Shooting Star pattern: {e}")
        
        return None
    
    def _check_engulfing(self, current: pd.Series, prev: pd.Series) -> Optional[PatternResult]:
        """Check for Bullish/Bearish Engulfing pattern."""
        try:
            curr_body = current['body']
            prev_body = prev['body']
            
            curr_bullish = current['close'] > current['open']
            prev_bullish = prev['close'] > prev['open']
            
            # Engulfing criteria
            if (curr_body > prev_body * self.config['engulfing_threshold'] and
                curr_bullish != prev_bullish):
                
                if curr_bullish and not prev_bullish:
                    # Bullish Engulfing
                    return PatternResult(
                        name='Bullish_Engulfing',
                        pattern_type='bullish',
                        confidence=0.8,
                        signal='buy',
                        strength=0.8,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'size_ratio': curr_body / prev_body,
                            'prev_bearish': not prev_bullish,
                            'curr_bullish': curr_bullish
                        }
                    )
                elif not curr_bullish and prev_bullish:
                    # Bearish Engulfing
                    return PatternResult(
                        name='Bearish_Engulfing',
                        pattern_type='bearish',
                        confidence=0.8,
                        signal='sell',
                        strength=0.8,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'size_ratio': curr_body / prev_body,
                            'prev_bullish': prev_bullish,
                            'curr_bearish': not curr_bullish
                        }
                    )
        except Exception as e:
            logger.error(f"Error checking Engulfing pattern: {e}")
        
        return None
    
    def _check_star_pattern(self, current: pd.Series, prev1: pd.Series, prev2: pd.Series) -> Optional[PatternResult]:
        """Check for Morning/Evening Star pattern."""
        try:
            # Star pattern criteria
            star_body = prev1['body']
            first_body = prev2['body']
            third_body = current['body']
            
            # Small middle candle (star)
            if star_body < min(first_body, third_body) * 0.5:
                first_bullish = prev2['close'] > prev2['open']
                third_bullish = current['close'] > current['open']
                
                # Morning Star (bullish reversal)
                if (not first_bullish and third_bullish and
                    current['close'] > (prev2['open'] + prev2['close']) / 2):
                    
                    return PatternResult(
                        name='Morning_Star',
                        pattern_type='bullish',
                        confidence=0.85,
                        signal='buy',
                        strength=0.85,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'star_body_ratio': star_body / first_body,
                            'reversal_strength': abs(current['close'] - prev2['close']) / prev2['close']
                        }
                    )
                
                # Evening Star (bearish reversal)
                elif (first_bullish and not third_bullish and
                      current['close'] < (prev2['open'] + prev2['close']) / 2):
                    
                    return PatternResult(
                        name='Evening_Star',
                        pattern_type='bearish',
                        confidence=0.85,
                        signal='sell',
                        strength=0.85,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'star_body_ratio': star_body / first_body,
                            'reversal_strength': abs(current['close'] - prev2['close']) / prev2['close']
                        }
                    )
        except Exception as e:
            logger.error(f"Error checking Star pattern: {e}")
        
        return None
    
    def _check_harami(self, current: pd.Series, prev: pd.Series) -> Optional[PatternResult]:
        """Check for Bullish/Bearish Harami pattern."""
        try:
            curr_body = current['body']
            prev_body = prev['body']
            
            curr_bullish = current['close'] > current['open']
            prev_bullish = prev['close'] > prev['open']
            
            # Harami criteria (current candle inside previous candle)
            if (curr_body < prev_body * 0.8 and
                current['high'] <= prev['high'] and
                current['low'] >= prev['low'] and
                curr_bullish != prev_bullish):
                
                if not prev_bullish and curr_bullish:
                    # Bullish Harami
                    return PatternResult(
                        name='Bullish_Harami',
                        pattern_type='bullish',
                        confidence=0.7,
                        signal='buy',
                        strength=0.7,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'size_ratio': curr_body / prev_body,
                            'containment': True
                        }
                    )
                elif prev_bullish and not curr_bullish:
                    # Bearish Harami
                    return PatternResult(
                        name='Bearish_Harami',
                        pattern_type='bearish',
                        confidence=0.7,
                        signal='sell',
                        strength=0.7,
                        start_index=0,
                        end_index=0,
                        metadata={
                            'size_ratio': curr_body / prev_body,
                            'containment': True
                        }
                    )
        except Exception as e:
            logger.error(f"Error checking Harami pattern: {e}")
        
        return None
    
    def _identify_chart_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Identify chart patterns like triangles, flags, etc."""
        patterns = []
        
        if len(data) < 20:
            return patterns
        
        try:
            # Look for triangle patterns
            triangle_patterns = self._find_triangle_patterns(data)
            patterns.extend(triangle_patterns)
            
            # Look for flag patterns
            flag_patterns = self._find_flag_patterns(data)
            patterns.extend(flag_patterns)
            
            # Look for head and shoulders
            hs_patterns = self._find_head_shoulders_patterns(data)
            patterns.extend(hs_patterns)
            
            # Look for double top/bottom
            double_patterns = self._find_double_patterns(data)
            patterns.extend(double_patterns)
            
        except Exception as e:
            logger.error(f"Error identifying chart patterns: {e}")
        
        return patterns
    
    def _find_triangle_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Find triangle patterns (ascending, descending, symmetrical)."""
        patterns = []
        
        try:
            # Look for triangle patterns in the last 20-30 candles
            window = min(30, len(data))
            recent_data = data.tail(window)
            
            highs = recent_data['high'].values
            lows = recent_data['low'].values
            
            # Find local peaks and troughs
            peaks = self._find_peaks(highs)
            troughs = self._find_peaks(-lows)  # Invert for troughs
            
            if len(peaks) >= 2 and len(troughs) >= 2:
                # Analyze trend lines
                peak_trend = self._calculate_trend_slope(peaks, highs)
                trough_trend = self._calculate_trend_slope(troughs, lows)
                
                # Determine triangle type
                if peak_trend < -0.001 and abs(trough_trend) < 0.001:
                    # Descending triangle (bearish)
                    patterns.append(PatternResult(
                        name='Descending_Triangle',
                        pattern_type='bearish',
                        confidence=0.7,
                        signal='sell',
                        strength=0.7,
                        start_index=len(data) - window,
                        end_index=len(data) - 1,
                        metadata={
                            'peak_trend': peak_trend,
                            'trough_trend': trough_trend,
                            'peaks_count': len(peaks),
                            'troughs_count': len(troughs)
                        }
                    ))
                elif trough_trend > 0.001 and abs(peak_trend) < 0.001:
                    # Ascending triangle (bullish)
                    patterns.append(PatternResult(
                        name='Ascending_Triangle',
                        pattern_type='bullish',
                        confidence=0.7,
                        signal='buy',
                        strength=0.7,
                        start_index=len(data) - window,
                        end_index=len(data) - 1,
                        metadata={
                            'peak_trend': peak_trend,
                            'trough_trend': trough_trend,
                            'peaks_count': len(peaks),
                            'troughs_count': len(troughs)
                        }
                    ))
                elif peak_trend < -0.001 and trough_trend > 0.001:
                    # Symmetrical triangle (continuation)
                    patterns.append(PatternResult(
                        name='Symmetrical_Triangle',
                        pattern_type='continuation',
                        confidence=0.6,
                        signal='neutral',
                        strength=0.6,
                        start_index=len(data) - window,
                        end_index=len(data) - 1,
                        metadata={
                            'peak_trend': peak_trend,
                            'trough_trend': trough_trend,
                            'convergence': abs(peak_trend) + abs(trough_trend)
                        }
                    ))
        
        except Exception as e:
            logger.error(f"Error finding triangle patterns: {e}")
        
        return patterns
    
    def _find_flag_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Find flag and pennant patterns."""
        patterns = []
        
        try:
            if len(data) < 15:
                return patterns
            
            # Look for strong move followed by consolidation
            window = min(15, len(data))
            recent_data = data.tail(window)
            
            # Check for strong initial move (flagpole)
            first_half = recent_data.head(window // 2)
            second_half = recent_data.tail(window // 2)
            
            initial_move = (first_half['close'].iloc[-1] - first_half['close'].iloc[0]) / first_half['close'].iloc[0]
            consolidation_range = (second_half['high'].max() - second_half['low'].min()) / second_half['close'].mean()
            
            # Flag criteria: strong move followed by tight consolidation
            if abs(initial_move) > 0.03 and consolidation_range < 0.02:
                if initial_move > 0:
                    # Bullish flag
                    patterns.append(PatternResult(
                        name='Bullish_Flag',
                        pattern_type='bullish',
                        confidence=0.75,
                        signal='buy',
                        strength=0.75,
                        start_index=len(data) - window,
                        end_index=len(data) - 1,
                        metadata={
                            'initial_move': initial_move,
                            'consolidation_range': consolidation_range,
                            'flagpole_strength': abs(initial_move)
                        }
                    ))
                else:
                    # Bearish flag
                    patterns.append(PatternResult(
                        name='Bearish_Flag',
                        pattern_type='bearish',
                        confidence=0.75,
                        signal='sell',
                        strength=0.75,
                        start_index=len(data) - window,
                        end_index=len(data) - 1,
                        metadata={
                            'initial_move': initial_move,
                            'consolidation_range': consolidation_range,
                            'flagpole_strength': abs(initial_move)
                        }
                    ))
        
        except Exception as e:
            logger.error(f"Error finding flag patterns: {e}")
        
        return patterns
    
    def _find_head_shoulders_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Find head and shoulders patterns."""
        patterns = []
        
        try:
            if len(data) < 25:
                return patterns
            
            # Look for head and shoulders in recent data
            window = min(25, len(data))
            recent_data = data.tail(window)
            
            highs = recent_data['high'].values
            peaks = self._find_peaks(highs)
            
            if len(peaks) >= 3:
                # Check for head and shoulders pattern
                for i in range(len(peaks) - 2):
                    left_shoulder = highs[peaks[i]]
                    head = highs[peaks[i + 1]]
                    right_shoulder = highs[peaks[i + 2]]
                    
                    # Head should be higher than both shoulders
                    if (head > left_shoulder * 1.02 and head > right_shoulder * 1.02 and
                        abs(left_shoulder - right_shoulder) / left_shoulder < 0.05):
                        
                        patterns.append(PatternResult(
                            name='Head_and_Shoulders',
                            pattern_type='bearish',
                            confidence=0.8,
                            signal='sell',
                            strength=0.8,
                            start_index=len(data) - window + peaks[i],
                            end_index=len(data) - window + peaks[i + 2],
                            metadata={
                                'left_shoulder': left_shoulder,
                                'head': head,
                                'right_shoulder': right_shoulder,
                                'symmetry': abs(left_shoulder - right_shoulder) / left_shoulder
                            }
                        ))
                        break
        
        except Exception as e:
            logger.error(f"Error finding head and shoulders patterns: {e}")
        
        return patterns
    
    def _find_double_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Find double top and double bottom patterns."""
        patterns = []
        
        try:
            if len(data) < 20:
                return patterns
            
            window = min(20, len(data))
            recent_data = data.tail(window)
            
            highs = recent_data['high'].values
            lows = recent_data['low'].values
            
            peaks = self._find_peaks(highs)
            troughs = self._find_peaks(-lows)
            
            # Double top
            if len(peaks) >= 2:
                for i in range(len(peaks) - 1):
                    first_peak = highs[peaks[i]]
                    second_peak = highs[peaks[i + 1]]
                    
                    # Check if peaks are similar in height
                    if abs(first_peak - second_peak) / first_peak < 0.03:
                        patterns.append(PatternResult(
                            name='Double_Top',
                            pattern_type='bearish',
                            confidence=0.75,
                            signal='sell',
                            strength=0.75,
                            start_index=len(data) - window + peaks[i],
                            end_index=len(data) - window + peaks[i + 1],
                            metadata={
                                'first_peak': first_peak,
                                'second_peak': second_peak,
                                'similarity': 1 - abs(first_peak - second_peak) / first_peak
                            }
                        ))
                        break
            
            # Double bottom
            if len(troughs) >= 2:
                for i in range(len(troughs) - 1):
                    first_trough = lows[troughs[i]]
                    second_trough = lows[troughs[i + 1]]
                    
                    # Check if troughs are similar in depth
                    if abs(first_trough - second_trough) / first_trough < 0.03:
                        patterns.append(PatternResult(
                            name='Double_Bottom',
                            pattern_type='bullish',
                            confidence=0.75,
                            signal='buy',
                            strength=0.75,
                            start_index=len(data) - window + troughs[i],
                            end_index=len(data) - window + troughs[i + 1],
                            metadata={
                                'first_trough': first_trough,
                                'second_trough': second_trough,
                                'similarity': 1 - abs(first_trough - second_trough) / first_trough
                            }
                        ))
                        break
        
        except Exception as e:
            logger.error(f"Error finding double patterns: {e}")
        
        return patterns
    
    def _identify_volume_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Identify volume-based patterns."""
        patterns = []
        
        if 'volume' not in data.columns or data['volume'].sum() == 0:
            return patterns
        
        try:
            # Volume spike pattern
            volume_ma = data['volume'].rolling(window=10).mean()
            current_volume = data['volume'].iloc[-1]
            avg_volume = volume_ma.iloc[-1]
            
            if current_volume > avg_volume * self.config['volume_threshold']:
                price_change = (data['close'].iloc[-1] - data['close'].iloc[-2]) / data['close'].iloc[-2]
                
                if price_change > 0.01:
                    # Bullish volume spike
                    patterns.append(PatternResult(
                        name='Bullish_Volume_Spike',
                        pattern_type='bullish',
                        confidence=0.6,
                        signal='buy',
                        strength=0.6,
                        start_index=len(data) - 1,
                        end_index=len(data) - 1,
                        metadata={
                            'volume_ratio': current_volume / avg_volume,
                            'price_change': price_change
                        }
                    ))
                elif price_change < -0.01:
                    # Bearish volume spike
                    patterns.append(PatternResult(
                        name='Bearish_Volume_Spike',
                        pattern_type='bearish',
                        confidence=0.6,
                        signal='sell',
                        strength=0.6,
                        start_index=len(data) - 1,
                        end_index=len(data) - 1,
                        metadata={
                            'volume_ratio': current_volume / avg_volume,
                            'price_change': price_change
                        }
                    ))
        
        except Exception as e:
            logger.error(f"Error identifying volume patterns: {e}")
        
        return patterns
    
    def _identify_price_action_patterns(self, data: pd.DataFrame) -> List[PatternResult]:
        """Identify price action patterns."""
        patterns = []
        
        try:
            if len(data) < 10:
                return patterns
            
            # Higher highs and higher lows (uptrend)
            recent_highs = data['high'].tail(5)
            recent_lows = data['low'].tail(5)
            
            if (recent_highs.is_monotonic_increasing and 
                recent_lows.is_monotonic_increasing):
                patterns.append(PatternResult(
                    name='Higher_Highs_Higher_Lows',
                    pattern_type='bullish',
                    confidence=0.7,
                    signal='buy',
                    strength=0.7,
                    start_index=len(data) - 5,
                    end_index=len(data) - 1,
                    metadata={'trend': 'uptrend'}
                ))
            
            # Lower highs and lower lows (downtrend)
            elif (recent_highs.is_monotonic_decreasing and 
                  recent_lows.is_monotonic_decreasing):
                patterns.append(PatternResult(
                    name='Lower_Highs_Lower_Lows',
                    pattern_type='bearish',
                    confidence=0.7,
                    signal='sell',
                    strength=0.7,
                    start_index=len(data) - 5,
                    end_index=len(data) - 1,
                    metadata={'trend': 'downtrend'}
                ))
        
        except Exception as e:
            logger.error(f"Error identifying price action patterns: {e}")
        
        return patterns
    
    def _find_peaks(self, data: np.ndarray, min_distance: int = 3) -> List[int]:
        """Find peaks in data array."""
        peaks = []
        
        for i in range(min_distance, len(data) - min_distance):
            is_peak = True
            
            # Check if current point is higher than surrounding points
            for j in range(i - min_distance, i + min_distance + 1):
                if j != i and data[j] >= data[i]:
                    is_peak = False
                    break
            
            if is_peak:
                peaks.append(i)
        
        return peaks
    
    def _calculate_trend_slope(self, indices: List[int], values: np.ndarray) -> float:
        """Calculate trend slope from indices and values."""
        if len(indices) < 2:
            return 0.0
        
        x = np.array(indices)
        y = np.array([values[i] for i in indices])
        
        # Simple linear regression
        n = len(x)
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2)
        
        return slope
    
    def get_pattern_summary(self, patterns: List[PatternResult]) -> Dict[str, Any]:
        """Get summary of identified patterns.
        
        Args:
            patterns: List of identified patterns
            
        Returns:
            Pattern summary
        """
        if not patterns:
            return {
                'total_patterns': 0,
                'bullish_patterns': 0,
                'bearish_patterns': 0,
                'neutral_patterns': 0,
                'avg_confidence': 0.0,
                'strongest_signal': 'neutral',
                'pattern_types': []
            }
        
        bullish_count = sum(1 for p in patterns if p.pattern_type == 'bullish')
        bearish_count = sum(1 for p in patterns if p.pattern_type == 'bearish')
        neutral_count = len(patterns) - bullish_count - bearish_count
        
        avg_confidence = sum(p.confidence for p in patterns) / len(patterns)
        
        # Find strongest signal
        strongest_pattern = max(patterns, key=lambda x: x.confidence * x.strength)
        
        pattern_types = list(set(p.name for p in patterns))
        
        return {
            'total_patterns': len(patterns),
            'bullish_patterns': bullish_count,
            'bearish_patterns': bearish_count,
            'neutral_patterns': neutral_count,
            'avg_confidence': round(avg_confidence, 3),
            'strongest_signal': strongest_pattern.signal,
            'strongest_pattern': strongest_pattern.name,
            'pattern_types': pattern_types
        }