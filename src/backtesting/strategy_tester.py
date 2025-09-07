"""Strategy testing module for parameter optimization and comparison.

This module provides tools for testing different strategy configurations,
parameter optimization, and strategy comparison.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools

from .backtest_engine import BacktestEngine, BacktestConfig
from .backtest_result import BacktestResult

logger = logging.getLogger(__name__)

class OptimizationMethod(Enum):
    """Optimization methods for parameter tuning."""
    GRID_SEARCH = "grid_search"
    RANDOM_SEARCH = "random_search"
    BAYESIAN = "bayesian"
    GENETIC = "genetic"

class OptimizationMetric(Enum):
    """Metrics to optimize for."""
    TOTAL_RETURN = "total_return"
    SHARPE_RATIO = "sharpe_ratio"
    SORTINO_RATIO = "sortino_ratio"
    CALMAR_RATIO = "calmar_ratio"
    PROFIT_FACTOR = "profit_factor"
    WIN_RATE = "win_rate"
    MAX_DRAWDOWN = "max_drawdown"  # Minimize
    ULCER_INDEX = "ulcer_index"    # Minimize

@dataclass
class ParameterRange:
    """Defines a parameter range for optimization."""
    name: str
    min_value: float
    max_value: float
    step: Optional[float] = None
    values: Optional[List[Any]] = None
    param_type: str = "float"  # float, int, categorical
    
    def get_values(self) -> List[Any]:
        """Get list of values to test."""
        if self.values is not None:
            return self.values
        
        if self.param_type == "int":
            step = self.step or 1
            return list(range(int(self.min_value), int(self.max_value) + 1, int(step)))
        elif self.param_type == "float":
            if self.step:
                values = []
                current = self.min_value
                while current <= self.max_value:
                    values.append(current)
                    current += self.step
                return values
            else:
                # Default to 10 values
                return list(np.linspace(self.min_value, self.max_value, 10))
        
        return [self.min_value, self.max_value]

@dataclass
class StrategyConfig:
    """Configuration for strategy testing."""
    name: str
    strategy_class: Any
    parameters: Dict[str, Any] = field(default_factory=dict)
    parameter_ranges: List[ParameterRange] = field(default_factory=list)
    backtest_config: Optional[BacktestConfig] = None
    
@dataclass
class OptimizationConfig:
    """Configuration for parameter optimization."""
    method: OptimizationMethod = OptimizationMethod.GRID_SEARCH
    metric: OptimizationMetric = OptimizationMetric.SHARPE_RATIO
    maximize: bool = True
    max_iterations: int = 1000
    n_jobs: int = 1
    random_state: Optional[int] = None
    early_stopping: bool = False
    patience: int = 50
    min_improvement: float = 0.001
    
@dataclass
class OptimizationResult:
    """Result of parameter optimization."""
    best_parameters: Dict[str, Any]
    best_score: float
    best_result: BacktestResult
    all_results: List[Tuple[Dict[str, Any], float, BacktestResult]]
    optimization_time: float
    iterations: int
    
class StrategyTester:
    """Main class for strategy testing and optimization."""
    
    def __init__(self, default_config: Optional[BacktestConfig] = None):
        """Initialize strategy tester.
        
        Args:
            default_config: Default backtesting configuration
        """
        self.default_config = default_config or BacktestConfig()
        self.results_cache: Dict[str, BacktestResult] = {}
        
        logger.info("Strategy tester initialized")
    
    def test_strategy(self, strategy_config: StrategyConfig, 
                     data: pd.DataFrame,
                     start_date: Optional[datetime] = None,
                     end_date: Optional[datetime] = None) -> BacktestResult:
        """Test a single strategy configuration.
        
        Args:
            strategy_config: Strategy configuration
            data: Historical market data
            start_date: Optional start date
            end_date: Optional end date
            
        Returns:
            BacktestResult
        """
        # Create strategy instance
        strategy = self._create_strategy_instance(strategy_config)
        
        # Use strategy's backtest config or default
        backtest_config = strategy_config.backtest_config or self.default_config
        
        # Create backtest engine
        engine = BacktestEngine(backtest_config)
        
        # Run backtest
        result = engine.run_backtest(strategy, data, start_date, end_date)
        
        logger.info(f"Strategy {strategy_config.name} tested. Return: {result.metrics.total_return:.2%}")
        return result
    
    def compare_strategies(self, strategy_configs: List[StrategyConfig],
                          data: pd.DataFrame,
                          start_date: Optional[datetime] = None,
                          end_date: Optional[datetime] = None) -> Dict[str, BacktestResult]:
        """Compare multiple strategies.
        
        Args:
            strategy_configs: List of strategy configurations
            data: Historical market data
            start_date: Optional start date
            end_date: Optional end date
            
        Returns:
            Dictionary mapping strategy names to results
        """
        results = {}
        
        for config in strategy_configs:
            try:
                result = self.test_strategy(config, data, start_date, end_date)
                results[config.name] = result
            except Exception as e:
                logger.error(f"Error testing strategy {config.name}: {e}")
                continue
        
        logger.info(f"Compared {len(results)} strategies")
        return results
    
    def optimize_strategy(self, strategy_config: StrategyConfig,
                         data: pd.DataFrame,
                         optimization_config: OptimizationConfig,
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None) -> OptimizationResult:
        """Optimize strategy parameters.
        
        Args:
            strategy_config: Strategy configuration with parameter ranges
            data: Historical market data
            optimization_config: Optimization configuration
            start_date: Optional start date
            end_date: Optional end date
            
        Returns:
            OptimizationResult
        """
        start_time = datetime.now()
        
        if optimization_config.method == OptimizationMethod.GRID_SEARCH:
            result = self._grid_search_optimization(
                strategy_config, data, optimization_config, start_date, end_date
            )
        elif optimization_config.method == OptimizationMethod.RANDOM_SEARCH:
            result = self._random_search_optimization(
                strategy_config, data, optimization_config, start_date, end_date
            )
        else:
            raise NotImplementedError(f"Optimization method {optimization_config.method} not implemented")
        
        optimization_time = (datetime.now() - start_time).total_seconds()
        result.optimization_time = optimization_time
        
        logger.info(f"Optimization completed in {optimization_time:.2f}s. Best score: {result.best_score:.4f}")
        return result
    
    def _grid_search_optimization(self, strategy_config: StrategyConfig,
                                 data: pd.DataFrame,
                                 optimization_config: OptimizationConfig,
                                 start_date: Optional[datetime],
                                 end_date: Optional[datetime]) -> OptimizationResult:
        """Perform grid search optimization."""
        # Generate parameter combinations
        param_combinations = self._generate_parameter_combinations(strategy_config.parameter_ranges)
        
        if len(param_combinations) > optimization_config.max_iterations:
            # Sample random combinations if too many
            np.random.seed(optimization_config.random_state)
            indices = np.random.choice(
                len(param_combinations), 
                optimization_config.max_iterations, 
                replace=False
            )
            param_combinations = [param_combinations[i] for i in indices]
        
        # Test all combinations
        all_results = []
        best_score = float('-inf') if optimization_config.maximize else float('inf')
        best_params = None
        best_result = None
        
        # Parallel execution if requested
        if optimization_config.n_jobs > 1:
            all_results = self._parallel_optimization(
                strategy_config, param_combinations, data, 
                optimization_config, start_date, end_date
            )
        else:
            all_results = self._sequential_optimization(
                strategy_config, param_combinations, data,
                optimization_config, start_date, end_date
            )
        
        # Find best result
        for params, score, result in all_results:
            if optimization_config.maximize:
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_result = result
            else:
                if score < best_score:
                    best_score = score
                    best_params = params
                    best_result = result
        
        return OptimizationResult(
            best_parameters=best_params or {},
            best_score=best_score,
            best_result=best_result,
            all_results=all_results,
            optimization_time=0.0,  # Will be set by caller
            iterations=len(all_results)
        )
    
    def _random_search_optimization(self, strategy_config: StrategyConfig,
                                   data: pd.DataFrame,
                                   optimization_config: OptimizationConfig,
                                   start_date: Optional[datetime],
                                   end_date: Optional[datetime]) -> OptimizationResult:
        """Perform random search optimization."""
        np.random.seed(optimization_config.random_state)
        
        all_results = []
        best_score = float('-inf') if optimization_config.maximize else float('inf')
        best_params = None
        best_result = None
        no_improvement_count = 0
        
        for iteration in range(optimization_config.max_iterations):
            # Generate random parameters
            params = self._generate_random_parameters(strategy_config.parameter_ranges)
            
            # Test parameters
            try:
                config = StrategyConfig(
                    name=f"{strategy_config.name}_iter_{iteration}",
                    strategy_class=strategy_config.strategy_class,
                    parameters={**strategy_config.parameters, **params},
                    backtest_config=strategy_config.backtest_config
                )
                
                result = self.test_strategy(config, data, start_date, end_date)
                score = self._calculate_optimization_score(result, optimization_config.metric)
                
                all_results.append((params, score, result))
                
                # Check if best
                improved = False
                if optimization_config.maximize:
                    if score > best_score + optimization_config.min_improvement:
                        best_score = score
                        best_params = params
                        best_result = result
                        improved = True
                else:
                    if score < best_score - optimization_config.min_improvement:
                        best_score = score
                        best_params = params
                        best_result = result
                        improved = True
                
                if improved:
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
                
                # Early stopping
                if (optimization_config.early_stopping and 
                    no_improvement_count >= optimization_config.patience):
                    logger.info(f"Early stopping at iteration {iteration}")
                    break
                    
            except Exception as e:
                logger.warning(f"Error in iteration {iteration}: {e}")
                continue
        
        return OptimizationResult(
            best_parameters=best_params or {},
            best_score=best_score,
            best_result=best_result,
            all_results=all_results,
            optimization_time=0.0,  # Will be set by caller
            iterations=len(all_results)
        )
    
    def _generate_parameter_combinations(self, parameter_ranges: List[ParameterRange]) -> List[Dict[str, Any]]:
        """Generate all parameter combinations for grid search."""
        if not parameter_ranges:
            return [{}]
        
        param_values = {}
        for param_range in parameter_ranges:
            param_values[param_range.name] = param_range.get_values()
        
        # Generate cartesian product
        keys = list(param_values.keys())
        values = list(param_values.values())
        
        combinations = []
        for combination in itertools.product(*values):
            param_dict = dict(zip(keys, combination))
            combinations.append(param_dict)
        
        return combinations
    
    def _generate_random_parameters(self, parameter_ranges: List[ParameterRange]) -> Dict[str, Any]:
        """Generate random parameters for random search."""
        params = {}
        
        for param_range in parameter_ranges:
            if param_range.values is not None:
                # Categorical parameter
                params[param_range.name] = np.random.choice(param_range.values)
            elif param_range.param_type == "int":
                params[param_range.name] = np.random.randint(
                    int(param_range.min_value), 
                    int(param_range.max_value) + 1
                )
            else:  # float
                params[param_range.name] = np.random.uniform(
                    param_range.min_value, 
                    param_range.max_value
                )
        
        return params
    
    def _parallel_optimization(self, strategy_config: StrategyConfig,
                              param_combinations: List[Dict[str, Any]],
                              data: pd.DataFrame,
                              optimization_config: OptimizationConfig,
                              start_date: Optional[datetime],
                              end_date: Optional[datetime]) -> List[Tuple[Dict[str, Any], float, BacktestResult]]:
        """Run optimization in parallel."""
        all_results = []
        
        with ThreadPoolExecutor(max_workers=optimization_config.n_jobs) as executor:
            # Submit all tasks
            future_to_params = {}
            for i, params in enumerate(param_combinations):
                config = StrategyConfig(
                    name=f"{strategy_config.name}_combo_{i}",
                    strategy_class=strategy_config.strategy_class,
                    parameters={**strategy_config.parameters, **params},
                    backtest_config=strategy_config.backtest_config
                )
                
                future = executor.submit(
                    self._test_single_combination,
                    config, data, optimization_config.metric, start_date, end_date
                )
                future_to_params[future] = params
            
            # Collect results
            for future in as_completed(future_to_params):
                params = future_to_params[future]
                try:
                    score, result = future.result()
                    all_results.append((params, score, result))
                except Exception as e:
                    logger.warning(f"Error in parallel execution: {e}")
                    continue
        
        return all_results
    
    def _sequential_optimization(self, strategy_config: StrategyConfig,
                                param_combinations: List[Dict[str, Any]],
                                data: pd.DataFrame,
                                optimization_config: OptimizationConfig,
                                start_date: Optional[datetime],
                                end_date: Optional[datetime]) -> List[Tuple[Dict[str, Any], float, BacktestResult]]:
        """Run optimization sequentially."""
        all_results = []
        
        for i, params in enumerate(param_combinations):
            try:
                config = StrategyConfig(
                    name=f"{strategy_config.name}_combo_{i}",
                    strategy_class=strategy_config.strategy_class,
                    parameters={**strategy_config.parameters, **params},
                    backtest_config=strategy_config.backtest_config
                )
                
                score, result = self._test_single_combination(
                    config, data, optimization_config.metric, start_date, end_date
                )
                all_results.append((params, score, result))
                
            except Exception as e:
                logger.warning(f"Error testing combination {i}: {e}")
                continue
        
        return all_results
    
    def _test_single_combination(self, config: StrategyConfig,
                                data: pd.DataFrame,
                                metric: OptimizationMetric,
                                start_date: Optional[datetime],
                                end_date: Optional[datetime]) -> Tuple[float, BacktestResult]:
        """Test a single parameter combination."""
        result = self.test_strategy(config, data, start_date, end_date)
        score = self._calculate_optimization_score(result, metric)
        return score, result
    
    def _calculate_optimization_score(self, result: BacktestResult, 
                                     metric: OptimizationMetric) -> float:
        """Calculate optimization score based on metric."""
        if metric == OptimizationMetric.TOTAL_RETURN:
            return result.metrics.total_return
        elif metric == OptimizationMetric.SHARPE_RATIO:
            return result.metrics.sharpe_ratio
        elif metric == OptimizationMetric.SORTINO_RATIO:
            return result.metrics.sortino_ratio
        elif metric == OptimizationMetric.CALMAR_RATIO:
            return result.metrics.calmar_ratio
        elif metric == OptimizationMetric.PROFIT_FACTOR:
            return result.metrics.profit_factor
        elif metric == OptimizationMetric.WIN_RATE:
            return result.metrics.win_rate
        elif metric == OptimizationMetric.MAX_DRAWDOWN:
            return -result.metrics.max_drawdown  # Negative because we want to minimize
        elif metric == OptimizationMetric.ULCER_INDEX:
            return -result.metrics.ulcer_index   # Negative because we want to minimize
        else:
            return result.metrics.sharpe_ratio
    
    def _create_strategy_instance(self, strategy_config: StrategyConfig):
        """Create strategy instance from configuration."""
        try:
            if hasattr(strategy_config.strategy_class, '__call__'):
                return strategy_config.strategy_class(**strategy_config.parameters)
            else:
                return strategy_config.strategy_class
        except Exception as e:
            logger.error(f"Error creating strategy instance: {e}")
            raise
    
    def generate_comparison_report(self, results: Dict[str, BacktestResult]) -> str:
        """Generate comparison report for multiple strategies."""
        if not results:
            return "No results to compare"
        
        lines = [
            "=" * 80,
            "STRATEGY COMPARISON REPORT",
            "=" * 80,
            ""
        ]
        
        # Summary table
        lines.append("PERFORMANCE SUMMARY")
        lines.append("-" * 50)
        lines.append(f"{'Strategy':<20} {'Return':<10} {'Sharpe':<8} {'MaxDD':<8} {'Trades':<8}")
        lines.append("-" * 50)
        
        for name, result in results.items():
            lines.append(
                f"{name:<20} {result.metrics.total_return:>8.2%} "
                f"{result.metrics.sharpe_ratio:>7.2f} {result.metrics.max_drawdown:>7.2%} "
                f"{result.total_trades:>7d}"
            )
        
        lines.append("")
        
        # Detailed metrics
        lines.append("DETAILED METRICS")
        lines.append("-" * 50)
        
        for name, result in results.items():
            lines.append(f"\n{name}:")
            lines.append(f"  Total Return: {result.metrics.total_return:.2%}")
            lines.append(f"  Annual Return: {result.metrics.annual_return:.2%}")
            lines.append(f"  Sharpe Ratio: {result.metrics.sharpe_ratio:.2f}")
            lines.append(f"  Max Drawdown: {result.metrics.max_drawdown:.2%}")
            lines.append(f"  Win Rate: {result.metrics.win_rate:.2%}")
            lines.append(f"  Profit Factor: {result.metrics.profit_factor:.2f}")
            lines.append(f"  Total Trades: {result.total_trades}")
        
        lines.append("\n" + "=" * 80)
        
        return "\n".join(lines)
    
    def save_optimization_results(self, optimization_result: OptimizationResult, 
                                 filepath: str):
        """Save optimization results to file."""
        import json
        
        # Prepare data for JSON serialization
        data = {
            'best_parameters': optimization_result.best_parameters,
            'best_score': optimization_result.best_score,
            'optimization_time': optimization_result.optimization_time,
            'iterations': optimization_result.iterations,
            'all_results': []
        }
        
        # Add summary of all results (not full backtest results to keep file size manageable)
        for params, score, result in optimization_result.all_results:
            data['all_results'].append({
                'parameters': params,
                'score': score,
                'total_return': result.metrics.total_return,
                'sharpe_ratio': result.metrics.sharpe_ratio,
                'max_drawdown': result.metrics.max_drawdown,
                'total_trades': result.total_trades
            })
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Optimization results saved to {filepath}")