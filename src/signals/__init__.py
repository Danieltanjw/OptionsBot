"""Signal generation module for OptionsBot.

This module combines ML model predictions with technical indicators
to generate trading signals with confidence scores.
"""

from .signal_generator import SignalGenerator, TradingSignal, SignalStrength
from .signal_aggregator import SignalAggregator, AggregatedSignal
from .signal_validator import SignalValidator, ValidationResult

__all__ = [
    'SignalGenerator',
    'TradingSignal', 
    'SignalStrength',
    'SignalAggregator',
    'AggregatedSignal',
    'SignalValidator',
    'ValidationResult'
]

__version__ = '1.0.0'
__author__ = 'OptionsBot Team'
__description__ = 'Signal generation and validation for binary options trading'