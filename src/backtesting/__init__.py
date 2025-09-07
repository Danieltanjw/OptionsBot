"""Backtesting module for strategy validation and performance analysis.

This module provides comprehensive backtesting capabilities for trading strategies,
including historical data simulation, performance metrics calculation, and
result visualization.

Classes:
    BacktestEngine: Main backtesting engine for strategy simulation
    BacktestResult: Container for backtesting results and metrics
    StrategyTester: Helper class for testing different strategy configurations
    PerformanceAnalyzer: Advanced performance analysis and visualization

Functions:
    run_backtest: Quick backtesting function
    compare_strategies: Compare multiple strategies
    generate_report: Generate comprehensive backtest report
    plot_results: Visualize backtesting results
"""

from .backtest_engine import BacktestEngine, BacktestConfig
from .backtest_result import BacktestResult, BacktestMetrics
from .strategy_tester import StrategyTester, StrategyConfig
from .performance_analyzer import PerformanceAnalyzer, AnalysisConfig

# Version and metadata
__version__ = "1.0.0"
__author__ = "OptionsBot Team"
__description__ = "Backtesting module for trading strategy validation"

# Supported timeframes for backtesting
SUPPORTED_TIMEFRAMES = [
    '1m', '5m', '15m', '30m', '1h', '4h', '1d'
]

# Default backtesting configuration
DEFAULT_CONFIG = {
    'initial_balance': 10000.0,
    'commission': 0.001,  # 0.1%
    'slippage': 0.0005,   # 0.05%
    'max_positions': 10,
    'position_size': 0.02,  # 2% of balance
    'stop_loss': 0.02,      # 2%
    'take_profit': 0.04,    # 4%
    'risk_free_rate': 0.02, # 2% annual
}

# Performance metrics to calculate
PERFORMANCE_METRICS = [
    'total_return',
    'annual_return',
    'sharpe_ratio',
    'sortino_ratio',
    'max_drawdown',
    'win_rate',
    'profit_factor',
    'calmar_ratio',
    'var_95',
    'cvar_95'
]

# Factory functions
def create_backtest_engine(config: dict = None) -> BacktestEngine:
    """Create a configured backtest engine.
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        Configured BacktestEngine instance
    """
    if config is None:
        config = DEFAULT_CONFIG.copy()
    
    backtest_config = BacktestConfig(**config)
    return BacktestEngine(backtest_config)

def run_quick_backtest(strategy, data, config: dict = None) -> BacktestResult:
    """Run a quick backtest with minimal setup.
    
    Args:
        strategy: Trading strategy to test
        data: Historical market data
        config: Optional configuration
        
    Returns:
        BacktestResult with performance metrics
    """
    engine = create_backtest_engine(config)
    return engine.run_backtest(strategy, data)

def compare_strategies(strategies: list, data, config: dict = None) -> dict:
    """Compare multiple strategies on the same data.
    
    Args:
        strategies: List of strategies to compare
        data: Historical market data
        config: Optional configuration
        
    Returns:
        Dictionary with strategy names as keys and results as values
    """
    results = {}
    engine = create_backtest_engine(config)
    
    for strategy in strategies:
        strategy_name = getattr(strategy, 'name', str(strategy))
        results[strategy_name] = engine.run_backtest(strategy, data)
    
    return results

def validate_backtest_data(data) -> bool:
    """Validate that data is suitable for backtesting.
    
    Args:
        data: Market data to validate
        
    Returns:
        True if data is valid, False otherwise
    """
    required_columns = ['open', 'high', 'low', 'close', 'volume']
    
    if not hasattr(data, 'columns'):
        return False
    
    return all(col in data.columns for col in required_columns)

def calculate_position_size(balance: float, risk_percent: float, 
                          entry_price: float, stop_loss: float) -> float:
    """Calculate position size based on risk management rules.
    
    Args:
        balance: Current account balance
        risk_percent: Risk percentage (0.02 = 2%)
        entry_price: Entry price for the trade
        stop_loss: Stop loss price
        
    Returns:
        Position size in units
    """
    risk_amount = balance * risk_percent
    price_diff = abs(entry_price - stop_loss)
    
    if price_diff == 0:
        return 0
    
    return risk_amount / price_diff

# Utility functions
def format_backtest_summary(result: BacktestResult) -> str:
    """Format backtest results into a readable summary.
    
    Args:
        result: BacktestResult to format
        
    Returns:
        Formatted summary string
    """
    metrics = result.metrics
    
    summary = f"""
    Backtest Summary
    ===============
    Period: {result.start_date} to {result.end_date}
    Initial Balance: ${result.initial_balance:,.2f}
    Final Balance: ${result.final_balance:,.2f}
    
    Performance Metrics:
    - Total Return: {metrics.total_return:.2%}
    - Annual Return: {metrics.annual_return:.2%}
    - Sharpe Ratio: {metrics.sharpe_ratio:.2f}
    - Max Drawdown: {metrics.max_drawdown:.2%}
    - Win Rate: {metrics.win_rate:.2%}
    - Profit Factor: {metrics.profit_factor:.2f}
    
    Trade Statistics:
    - Total Trades: {result.total_trades}
    - Winning Trades: {result.winning_trades}
    - Losing Trades: {result.losing_trades}
    - Average Trade: ${result.average_trade:.2f}
    """
    
    return summary.strip()

__all__ = [
    'BacktestEngine',
    'BacktestResult', 
    'StrategyTester',
    'PerformanceAnalyzer',
    'BacktestConfig',
    'BacktestMetrics',
    'StrategyConfig',
    'AnalysisConfig',
    'create_backtest_engine',
    'run_quick_backtest',
    'compare_strategies',
    'validate_backtest_data',
    'calculate_position_size',
    'format_backtest_summary',
    'SUPPORTED_TIMEFRAMES',
    'DEFAULT_CONFIG',
    'PERFORMANCE_METRICS'
]