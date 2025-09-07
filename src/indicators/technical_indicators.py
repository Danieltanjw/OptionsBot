"""Technical indicators implementation for trading analysis."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from loguru import logger


@dataclass
class IndicatorResult:
    """Result of a technical indicator calculation."""
    name: str
    value: float
    signal: str  # 'buy', 'sell', 'neutral'
    strength: float  # 0-1, strength of the signal
    metadata: Dict[str, Any] = None


class TechnicalIndicators:
    """Comprehensive technical indicators calculator."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize technical indicators with configuration.
        
        Args:
            config: Configuration dictionary with indicator parameters
        """
        self.config = config or {}
        
        # Default parameters
        self.default_params = {
            'rsi_period': 14,
            'macd_fast': 12,
            'macd_slow': 26,
            'macd_signal': 9,
            'bb_period': 20,
            'bb_std': 2,
            'ma_periods': [10, 20, 50],
            'stoch_k': 14,
            'stoch_d': 3,
            'atr_period': 14,
            'adx_period': 14,
            'cci_period': 20,
            'williams_r_period': 14,
            'roc_period': 12,
            'mfi_period': 14
        }
        
        # Merge with provided config
        for key, value in self.default_params.items():
            if key not in self.config:
                self.config[key] = value
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate all technical indicators for the given data.
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            Dictionary of indicator results
        """
        if data.empty or len(data) < 50:
            logger.warning("Insufficient data for indicator calculation")
            return {}
        
        results = {}
        
        try:
            # Trend indicators
            results.update(self._calculate_trend_indicators(data))
            
            # Momentum indicators
            results.update(self._calculate_momentum_indicators(data))
            
            # Volatility indicators
            results.update(self._calculate_volatility_indicators(data))
            
            # Volume indicators
            results.update(self._calculate_volume_indicators(data))
            
            # Oscillators
            results.update(self._calculate_oscillators(data))
            
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
        
        return results
    
    def _calculate_trend_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate trend-following indicators."""
        results = {}
        
        # Moving Averages
        for period in self.config['ma_periods']:
            ma = self._calculate_sma(data['close'], period)
            if not ma.empty:
                current_price = data['close'].iloc[-1]
                ma_value = ma.iloc[-1]
                
                signal = 'buy' if current_price > ma_value else 'sell'
                strength = abs(current_price - ma_value) / ma_value
                
                results[f'sma_{period}'] = IndicatorResult(
                    name=f'SMA_{period}',
                    value=ma_value,
                    signal=signal,
                    strength=min(strength, 1.0),
                    metadata={'period': period, 'current_price': current_price}
                )
        
        # Exponential Moving Average
        ema_20 = self._calculate_ema(data['close'], 20)
        if not ema_20.empty:
            current_price = data['close'].iloc[-1]
            ema_value = ema_20.iloc[-1]
            
            signal = 'buy' if current_price > ema_value else 'sell'
            strength = abs(current_price - ema_value) / ema_value
            
            results['ema_20'] = IndicatorResult(
                name='EMA_20',
                value=ema_value,
                signal=signal,
                strength=min(strength, 1.0)
            )
        
        # MACD
        macd_result = self._calculate_macd(data['close'])
        if macd_result is not None:
            results['macd'] = macd_result
        
        # ADX (Average Directional Index)
        adx_result = self._calculate_adx(data)
        if adx_result is not None:
            results['adx'] = adx_result
        
        return results
    
    def _calculate_momentum_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate momentum indicators."""
        results = {}
        
        # RSI
        rsi_result = self._calculate_rsi(data['close'])
        if rsi_result is not None:
            results['rsi'] = rsi_result
        
        # Stochastic Oscillator
        stoch_result = self._calculate_stochastic(data)
        if stoch_result is not None:
            results['stochastic'] = stoch_result
        
        # Williams %R
        williams_r_result = self._calculate_williams_r(data)
        if williams_r_result is not None:
            results['williams_r'] = williams_r_result
        
        # Rate of Change (ROC)
        roc_result = self._calculate_roc(data['close'])
        if roc_result is not None:
            results['roc'] = roc_result
        
        return results
    
    def _calculate_volatility_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate volatility indicators."""
        results = {}
        
        # Bollinger Bands
        bb_result = self._calculate_bollinger_bands(data['close'])
        if bb_result is not None:
            results['bollinger_bands'] = bb_result
        
        # Average True Range (ATR)
        atr_result = self._calculate_atr(data)
        if atr_result is not None:
            results['atr'] = atr_result
        
        return results
    
    def _calculate_volume_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate volume-based indicators."""
        results = {}
        
        if 'volume' in data.columns and data['volume'].sum() > 0:
            # Money Flow Index (MFI)
            mfi_result = self._calculate_mfi(data)
            if mfi_result is not None:
                results['mfi'] = mfi_result
            
            # On-Balance Volume (OBV)
            obv_result = self._calculate_obv(data)
            if obv_result is not None:
                results['obv'] = obv_result
        
        return results
    
    def _calculate_oscillators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """Calculate oscillator indicators."""
        results = {}
        
        # Commodity Channel Index (CCI)
        cci_result = self._calculate_cci(data)
        if cci_result is not None:
            results['cci'] = cci_result
        
        return results
    
    def _calculate_sma(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Simple Moving Average."""
        return series.rolling(window=period).mean()
    
    def _calculate_ema(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Exponential Moving Average."""
        return series.ewm(span=period).mean()
    
    def _calculate_rsi(self, series: pd.Series) -> Optional[IndicatorResult]:
        """Calculate Relative Strength Index."""
        try:
            period = self.config['rsi_period']
            delta = series.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            if rsi.empty:
                return None
            
            current_rsi = rsi.iloc[-1]
            
            # Determine signal
            if current_rsi > 70:
                signal = 'sell'
                strength = (current_rsi - 70) / 30
            elif current_rsi < 30:
                signal = 'buy'
                strength = (30 - current_rsi) / 30
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='RSI',
                value=current_rsi,
                signal=signal,
                strength=min(strength, 1.0),
                metadata={'period': period, 'overbought': 70, 'oversold': 30}
            )
            
        except Exception as e:
            logger.error(f"Error calculating RSI: {e}")
            return None
    
    def _calculate_macd(self, series: pd.Series) -> Optional[IndicatorResult]:
        """Calculate MACD (Moving Average Convergence Divergence)."""
        try:
            fast_period = self.config['macd_fast']
            slow_period = self.config['macd_slow']
            signal_period = self.config['macd_signal']
            
            ema_fast = self._calculate_ema(series, fast_period)
            ema_slow = self._calculate_ema(series, slow_period)
            
            macd_line = ema_fast - ema_slow
            signal_line = self._calculate_ema(macd_line, signal_period)
            histogram = macd_line - signal_line
            
            if histogram.empty or len(histogram) < 2:
                return None
            
            current_histogram = histogram.iloc[-1]
            previous_histogram = histogram.iloc[-2]
            
            # Determine signal based on histogram crossover
            if current_histogram > 0 and previous_histogram <= 0:
                signal = 'buy'
                strength = 0.8
            elif current_histogram < 0 and previous_histogram >= 0:
                signal = 'sell'
                strength = 0.8
            elif current_histogram > previous_histogram:
                signal = 'buy'
                strength = 0.4
            elif current_histogram < previous_histogram:
                signal = 'sell'
                strength = 0.4
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='MACD',
                value=current_histogram,
                signal=signal,
                strength=strength,
                metadata={
                    'macd_line': macd_line.iloc[-1],
                    'signal_line': signal_line.iloc[-1],
                    'histogram': current_histogram
                }
            )
            
        except Exception as e:
            logger.error(f"Error calculating MACD: {e}")
            return None
    
    def _calculate_bollinger_bands(self, series: pd.Series) -> Optional[IndicatorResult]:
        """Calculate Bollinger Bands."""
        try:
            period = self.config['bb_period']
            std_dev = self.config['bb_std']
            
            sma = self._calculate_sma(series, period)
            std = series.rolling(window=period).std()
            
            upper_band = sma + (std * std_dev)
            lower_band = sma - (std * std_dev)
            
            if upper_band.empty or lower_band.empty:
                return None
            
            current_price = series.iloc[-1]
            current_upper = upper_band.iloc[-1]
            current_lower = lower_band.iloc[-1]
            current_middle = sma.iloc[-1]
            
            # Calculate position within bands
            band_width = current_upper - current_lower
            position = (current_price - current_lower) / band_width
            
            # Determine signal
            if current_price > current_upper:
                signal = 'sell'
                strength = min((current_price - current_upper) / current_upper, 1.0)
            elif current_price < current_lower:
                signal = 'buy'
                strength = min((current_lower - current_price) / current_lower, 1.0)
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='Bollinger_Bands',
                value=position,
                signal=signal,
                strength=strength,
                metadata={
                    'upper_band': current_upper,
                    'middle_band': current_middle,
                    'lower_band': current_lower,
                    'band_width': band_width,
                    'position': position
                }
            )
            
        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands: {e}")
            return None
    
    def _calculate_stochastic(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Stochastic Oscillator."""
        try:
            k_period = self.config['stoch_k']
            d_period = self.config['stoch_d']
            
            lowest_low = data['low'].rolling(window=k_period).min()
            highest_high = data['high'].rolling(window=k_period).max()
            
            k_percent = 100 * ((data['close'] - lowest_low) / (highest_high - lowest_low))
            d_percent = k_percent.rolling(window=d_period).mean()
            
            if k_percent.empty or d_percent.empty:
                return None
            
            current_k = k_percent.iloc[-1]
            current_d = d_percent.iloc[-1]
            
            # Determine signal
            if current_k > 80 and current_d > 80:
                signal = 'sell'
                strength = (min(current_k, current_d) - 80) / 20
            elif current_k < 20 and current_d < 20:
                signal = 'buy'
                strength = (20 - max(current_k, current_d)) / 20
            elif current_k > current_d:
                signal = 'buy'
                strength = 0.3
            elif current_k < current_d:
                signal = 'sell'
                strength = 0.3
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='Stochastic',
                value=current_k,
                signal=signal,
                strength=min(strength, 1.0),
                metadata={'k_percent': current_k, 'd_percent': current_d}
            )
            
        except Exception as e:
            logger.error(f"Error calculating Stochastic: {e}")
            return None
    
    def _calculate_atr(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Average True Range."""
        try:
            period = self.config['atr_period']
            
            high_low = data['high'] - data['low']
            high_close = np.abs(data['high'] - data['close'].shift())
            low_close = np.abs(data['low'] - data['close'].shift())
            
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr = true_range.rolling(window=period).mean()
            
            if atr.empty:
                return None
            
            current_atr = atr.iloc[-1]
            current_price = data['close'].iloc[-1]
            
            # ATR as percentage of price
            atr_percentage = (current_atr / current_price) * 100
            
            # High volatility might indicate trend change
            if atr_percentage > 2.0:
                signal = 'neutral'  # High volatility, be cautious
                strength = 0.7
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='ATR',
                value=current_atr,
                signal=signal,
                strength=strength,
                metadata={
                    'atr_percentage': atr_percentage,
                    'period': period
                }
            )
            
        except Exception as e:
            logger.error(f"Error calculating ATR: {e}")
            return None
    
    def _calculate_adx(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Average Directional Index."""
        try:
            period = self.config['adx_period']
            
            # Calculate directional movement
            high_diff = data['high'].diff()
            low_diff = data['low'].diff()
            
            plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
            minus_dm = (-low_diff).where((low_diff > high_diff) & (low_diff < 0), 0)
            
            # Calculate true range
            high_low = data['high'] - data['low']
            high_close = np.abs(data['high'] - data['close'].shift())
            low_close = np.abs(data['low'] - data['close'].shift())
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            
            # Smooth the values
            plus_di = 100 * (plus_dm.rolling(window=period).mean() / true_range.rolling(window=period).mean())
            minus_di = 100 * (minus_dm.rolling(window=period).mean() / true_range.rolling(window=period).mean())
            
            # Calculate ADX
            dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
            adx = dx.rolling(window=period).mean()
            
            if adx.empty:
                return None
            
            current_adx = adx.iloc[-1]
            current_plus_di = plus_di.iloc[-1]
            current_minus_di = minus_di.iloc[-1]
            
            # Determine signal based on DI crossover and ADX strength
            if current_adx > 25:  # Strong trend
                if current_plus_di > current_minus_di:
                    signal = 'buy'
                    strength = min(current_adx / 50, 1.0)
                else:
                    signal = 'sell'
                    strength = min(current_adx / 50, 1.0)
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='ADX',
                value=current_adx,
                signal=signal,
                strength=strength,
                metadata={
                    'plus_di': current_plus_di,
                    'minus_di': current_minus_di,
                    'trend_strength': 'strong' if current_adx > 25 else 'weak'
                }
            )
            
        except Exception as e:
            logger.error(f"Error calculating ADX: {e}")
            return None
    
    def _calculate_williams_r(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Williams %R."""
        try:
            period = self.config['williams_r_period']
            
            highest_high = data['high'].rolling(window=period).max()
            lowest_low = data['low'].rolling(window=period).min()
            
            williams_r = -100 * ((highest_high - data['close']) / (highest_high - lowest_low))
            
            if williams_r.empty:
                return None
            
            current_wr = williams_r.iloc[-1]
            
            # Determine signal
            if current_wr > -20:
                signal = 'sell'
                strength = (current_wr + 20) / 20
            elif current_wr < -80:
                signal = 'buy'
                strength = (-80 - current_wr) / 20
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='Williams_R',
                value=current_wr,
                signal=signal,
                strength=min(abs(strength), 1.0),
                metadata={'period': period}
            )
            
        except Exception as e:
            logger.error(f"Error calculating Williams %R: {e}")
            return None
    
    def _calculate_roc(self, series: pd.Series) -> Optional[IndicatorResult]:
        """Calculate Rate of Change."""
        try:
            period = self.config['roc_period']
            
            roc = ((series - series.shift(period)) / series.shift(period)) * 100
            
            if roc.empty:
                return None
            
            current_roc = roc.iloc[-1]
            
            # Determine signal based on ROC value
            if current_roc > 5:
                signal = 'buy'
                strength = min(current_roc / 20, 1.0)
            elif current_roc < -5:
                signal = 'sell'
                strength = min(abs(current_roc) / 20, 1.0)
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='ROC',
                value=current_roc,
                signal=signal,
                strength=strength,
                metadata={'period': period}
            )
            
        except Exception as e:
            logger.error(f"Error calculating ROC: {e}")
            return None
    
    def _calculate_mfi(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Money Flow Index."""
        try:
            period = self.config['mfi_period']
            
            typical_price = (data['high'] + data['low'] + data['close']) / 3
            money_flow = typical_price * data['volume']
            
            positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
            negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
            
            positive_mf = positive_flow.rolling(window=period).sum()
            negative_mf = negative_flow.rolling(window=period).sum()
            
            mfi = 100 - (100 / (1 + (positive_mf / negative_mf)))
            
            if mfi.empty:
                return None
            
            current_mfi = mfi.iloc[-1]
            
            # Determine signal
            if current_mfi > 80:
                signal = 'sell'
                strength = (current_mfi - 80) / 20
            elif current_mfi < 20:
                signal = 'buy'
                strength = (20 - current_mfi) / 20
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='MFI',
                value=current_mfi,
                signal=signal,
                strength=min(strength, 1.0),
                metadata={'period': period}
            )
            
        except Exception as e:
            logger.error(f"Error calculating MFI: {e}")
            return None
    
    def _calculate_obv(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate On-Balance Volume."""
        try:
            obv = pd.Series(index=data.index, dtype=float)
            obv.iloc[0] = data['volume'].iloc[0]
            
            for i in range(1, len(data)):
                if data['close'].iloc[i] > data['close'].iloc[i-1]:
                    obv.iloc[i] = obv.iloc[i-1] + data['volume'].iloc[i]
                elif data['close'].iloc[i] < data['close'].iloc[i-1]:
                    obv.iloc[i] = obv.iloc[i-1] - data['volume'].iloc[i]
                else:
                    obv.iloc[i] = obv.iloc[i-1]
            
            if len(obv) < 20:
                return None
            
            # Calculate OBV trend
            obv_ma = obv.rolling(window=10).mean()
            current_obv = obv.iloc[-1]
            current_obv_ma = obv_ma.iloc[-1]
            
            # Determine signal based on OBV trend
            if current_obv > current_obv_ma:
                signal = 'buy'
                strength = 0.5
            elif current_obv < current_obv_ma:
                signal = 'sell'
                strength = 0.5
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='OBV',
                value=current_obv,
                signal=signal,
                strength=strength,
                metadata={'obv_ma': current_obv_ma}
            )
            
        except Exception as e:
            logger.error(f"Error calculating OBV: {e}")
            return None
    
    def _calculate_cci(self, data: pd.DataFrame) -> Optional[IndicatorResult]:
        """Calculate Commodity Channel Index."""
        try:
            period = self.config['cci_period']
            
            typical_price = (data['high'] + data['low'] + data['close']) / 3
            sma_tp = typical_price.rolling(window=period).mean()
            mean_deviation = typical_price.rolling(window=period).apply(
                lambda x: np.mean(np.abs(x - x.mean()))
            )
            
            cci = (typical_price - sma_tp) / (0.015 * mean_deviation)
            
            if cci.empty:
                return None
            
            current_cci = cci.iloc[-1]
            
            # Determine signal
            if current_cci > 100:
                signal = 'sell'
                strength = min((current_cci - 100) / 200, 1.0)
            elif current_cci < -100:
                signal = 'buy'
                strength = min((abs(current_cci) - 100) / 200, 1.0)
            else:
                signal = 'neutral'
                strength = 0.0
            
            return IndicatorResult(
                name='CCI',
                value=current_cci,
                signal=signal,
                strength=strength,
                metadata={'period': period}
            )
            
        except Exception as e:
            logger.error(f"Error calculating CCI: {e}")
            return None
    
    def get_overall_signal(self, indicators: Dict[str, IndicatorResult]) -> Dict[str, Any]:
        """Calculate overall signal from all indicators.
        
        Args:
            indicators: Dictionary of calculated indicators
            
        Returns:
            Overall signal analysis
        """
        if not indicators:
            return {
                'signal': 'neutral',
                'confidence': 0.0,
                'buy_signals': 0,
                'sell_signals': 0,
                'neutral_signals': 0,
                'total_strength': 0.0
            }
        
        buy_signals = 0
        sell_signals = 0
        neutral_signals = 0
        total_buy_strength = 0.0
        total_sell_strength = 0.0
        
        # Weight different indicator types
        weights = {
            'rsi': 1.0,
            'macd': 1.2,
            'bollinger_bands': 1.0,
            'stochastic': 0.8,
            'adx': 1.1,
            'sma_20': 0.9,
            'ema_20': 0.9,
            'williams_r': 0.7,
            'cci': 0.8,
            'mfi': 0.9,
            'obv': 0.6
        }
        
        for name, indicator in indicators.items():
            weight = weights.get(name, 0.5)
            weighted_strength = indicator.strength * weight
            
            if indicator.signal == 'buy':
                buy_signals += 1
                total_buy_strength += weighted_strength
            elif indicator.signal == 'sell':
                sell_signals += 1
                total_sell_strength += weighted_strength
            else:
                neutral_signals += 1
        
        total_signals = len(indicators)
        
        # Calculate overall signal
        if total_buy_strength > total_sell_strength:
            overall_signal = 'buy'
            confidence = min(total_buy_strength / max(total_signals, 1), 1.0)
        elif total_sell_strength > total_buy_strength:
            overall_signal = 'sell'
            confidence = min(total_sell_strength / max(total_signals, 1), 1.0)
        else:
            overall_signal = 'neutral'
            confidence = 0.0
        
        return {
            'signal': overall_signal,
            'confidence': round(confidence, 3),
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'neutral_signals': neutral_signals,
            'total_strength': round(total_buy_strength + total_sell_strength, 3),
            'buy_strength': round(total_buy_strength, 3),
            'sell_strength': round(total_sell_strength, 3)
        }