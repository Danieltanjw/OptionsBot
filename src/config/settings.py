"""Configuration settings for OptionsBot."""

import os
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field
import yaml
from dotenv import load_dotenv


@dataclass
class TelegramConfig:
    """Telegram bot configuration."""
    bot_token: str
    chat_id: str
    admin_users: List[str] = field(default_factory=list)


@dataclass
class PocketOptionConfig:
    """Pocket Option API configuration."""
    api_url: str
    demo_mode: bool
    username: str
    password: str
    api_key: Optional[str] = None


@dataclass
class TradingConfig:
    """Trading configuration."""
    default_amount: float
    max_trades_per_day: int
    min_confidence_score: float
    timeframes: List[str]
    assets: List[str]


@dataclass
class RiskManagementConfig:
    """Risk management configuration."""
    max_risk_per_trade: float
    stop_loss: float
    take_profit: float
    martingale_enabled: bool
    martingale_multiplier: float
    max_martingale_steps: int


@dataclass
class MLModelsConfig:
    """Machine learning models configuration."""
    retrain_interval: int
    lookback_period: int
    prediction_horizon: int
    models_to_use: List[str]
    ensemble_voting: str


@dataclass
class IndicatorsConfig:
    """Technical indicators configuration."""
    rsi_period: int
    macd_fast: int
    macd_slow: int
    macd_signal: int
    bb_period: int
    bb_std: float
    ma_periods: List[int]
    stoch_k: int
    stoch_d: int


@dataclass
class DataConfig:
    """Data configuration."""
    data_source: str
    update_interval: int
    historical_days: int
    database_path: str


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str
    file_path: str
    max_file_size: str
    backup_count: int


@dataclass
class BacktestingConfig:
    """Backtesting configuration."""
    initial_balance: float
    commission: float
    slippage: float
    start_date: str
    end_date: str


class Settings:
    """Main settings class that loads and manages all configuration."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize settings from config file and environment variables."""
        # Load environment variables
        load_dotenv()
        
        # Load YAML configuration
        self.config_data = self._load_yaml_config(config_path)
        
        # Initialize configuration sections
        self.telegram = self._load_telegram_config()
        self.pocket_option = self._load_pocket_option_config()
        self.trading = self._load_trading_config()
        self.risk_management = self._load_risk_management_config()
        self.ml_models = self._load_ml_models_config()
        self.indicators = self._load_indicators_config()
        self.data = self._load_data_config()
        self.logging = self._load_logging_config()
        self.backtesting = self._load_backtesting_config()
    
    def _load_yaml_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_env_or_config(self, env_key: str, config_path: str, default=None):
        """Get value from environment variable or config file."""
        env_value = os.getenv(env_key)
        if env_value is not None:
            return env_value
        
        # Navigate config path (e.g., "telegram.bot_token")
        value = self.config_data
        for key in config_path.split('.'):
            value = value.get(key, {})
        
        return value if value != {} else default
    
    def _load_telegram_config(self) -> TelegramConfig:
        """Load Telegram configuration."""
        admin_users_str = os.getenv('TELEGRAM_ADMIN_USERS', '')
        admin_users = [user.strip() for user in admin_users_str.split(',') if user.strip()]
        
        return TelegramConfig(
            bot_token=self._get_env_or_config('TELEGRAM_BOT_TOKEN', 'telegram.bot_token'),
            chat_id=self._get_env_or_config('TELEGRAM_CHAT_ID', 'telegram.chat_id'),
            admin_users=admin_users or self.config_data.get('telegram', {}).get('admin_users', [])
        )
    
    def _load_pocket_option_config(self) -> PocketOptionConfig:
        """Load Pocket Option configuration."""
        return PocketOptionConfig(
            api_url=self.config_data['pocket_option']['api_url'],
            demo_mode=os.getenv('DEMO_MODE', str(self.config_data['pocket_option']['demo_mode'])).lower() == 'true',
            username=self._get_env_or_config('POCKET_OPTION_USERNAME', 'pocket_option.username'),
            password=self._get_env_or_config('POCKET_OPTION_PASSWORD', 'pocket_option.password'),
            api_key=os.getenv('POCKET_OPTION_API_KEY')
        )
    
    def _load_trading_config(self) -> TradingConfig:
        """Load trading configuration."""
        trading_config = self.config_data['trading']
        return TradingConfig(
            default_amount=trading_config['default_amount'],
            max_trades_per_day=trading_config['max_trades_per_day'],
            min_confidence_score=trading_config['min_confidence_score'],
            timeframes=trading_config['timeframes'],
            assets=trading_config['assets']
        )
    
    def _load_risk_management_config(self) -> RiskManagementConfig:
        """Load risk management configuration."""
        risk_config = self.config_data['risk_management']
        return RiskManagementConfig(
            max_risk_per_trade=risk_config['max_risk_per_trade'],
            stop_loss=risk_config['stop_loss'],
            take_profit=risk_config['take_profit'],
            martingale_enabled=risk_config['martingale_enabled'],
            martingale_multiplier=risk_config['martingale_multiplier'],
            max_martingale_steps=risk_config['max_martingale_steps']
        )
    
    def _load_ml_models_config(self) -> MLModelsConfig:
        """Load ML models configuration."""
        ml_config = self.config_data['ml_models']
        return MLModelsConfig(
            retrain_interval=ml_config['retrain_interval'],
            lookback_period=ml_config['lookback_period'],
            prediction_horizon=ml_config['prediction_horizon'],
            models_to_use=ml_config['models_to_use'],
            ensemble_voting=ml_config['ensemble_voting']
        )
    
    def _load_indicators_config(self) -> IndicatorsConfig:
        """Load technical indicators configuration."""
        indicators_config = self.config_data['indicators']
        return IndicatorsConfig(
            rsi_period=indicators_config['rsi_period'],
            macd_fast=indicators_config['macd_fast'],
            macd_slow=indicators_config['macd_slow'],
            macd_signal=indicators_config['macd_signal'],
            bb_period=indicators_config['bb_period'],
            bb_std=indicators_config['bb_std'],
            ma_periods=indicators_config['ma_periods'],
            stoch_k=indicators_config['stoch_k'],
            stoch_d=indicators_config['stoch_d']
        )
    
    def _load_data_config(self) -> DataConfig:
        """Load data configuration."""
        data_config = self.config_data['data']
        return DataConfig(
            data_source=data_config['data_source'],
            update_interval=data_config['update_interval'],
            historical_days=data_config['historical_days'],
            database_path=data_config['database_path']
        )
    
    def _load_logging_config(self) -> LoggingConfig:
        """Load logging configuration."""
        logging_config = self.config_data['logging']
        return LoggingConfig(
            level=os.getenv('LOG_LEVEL', logging_config['level']),
            file_path=logging_config['file_path'],
            max_file_size=logging_config['max_file_size'],
            backup_count=logging_config['backup_count']
        )
    
    def _load_backtesting_config(self) -> BacktestingConfig:
        """Load backtesting configuration."""
        backtesting_config = self.config_data['backtesting']
        return BacktestingConfig(
            initial_balance=backtesting_config['initial_balance'],
            commission=backtesting_config['commission'],
            slippage=backtesting_config['slippage'],
            start_date=backtesting_config['start_date'],
            end_date=backtesting_config['end_date']
        )
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        errors = []
        
        # Validate required Telegram settings
        if not self.telegram.bot_token:
            errors.append("Telegram bot token is required")
        
        # Validate Pocket Option settings
        if not self.pocket_option.username or not self.pocket_option.password:
            errors.append("Pocket Option credentials are required")
        
        # Validate trading settings
        if self.trading.default_amount <= 0:
            errors.append("Default trading amount must be positive")
        
        if self.trading.min_confidence_score < 0 or self.trading.min_confidence_score > 1:
            errors.append("Minimum confidence score must be between 0 and 1")
        
        # Validate risk management settings
        if self.risk_management.max_risk_per_trade <= 0 or self.risk_management.max_risk_per_trade > 1:
            errors.append("Max risk per trade must be between 0 and 1")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
        
        return True