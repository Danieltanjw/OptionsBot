# OptionsBot - AI-Powered Trading Bot

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

An advanced AI-powered trading bot for binary options trading with comprehensive backtesting, risk management, and Telegram integration.

## 🚀 Features

### Core Functionality
- **AI-Powered Predictions**: LSTM, Random Forest, and Gradient Boosting models
- **Technical Analysis**: 20+ technical indicators (RSI, MACD, Bollinger Bands, etc.)
- **Signal Generation**: Advanced signal scoring and filtering
- **Risk Management**: Position sizing, drawdown control, and money management
- **Backtesting**: Comprehensive strategy validation with performance analytics
- **Live Trading**: Pocket Option API integration
- **Telegram Bot**: Interactive trading interface and notifications

### Advanced Features
- **Real-time Data**: Multi-timeframe market data collection
- **Performance Analytics**: Detailed performance metrics and visualization
- **Strategy Optimization**: Parameter optimization and walk-forward analysis
- **Portfolio Management**: Multi-asset trading support
- **Monitoring**: Health checks and performance tracking

## 📋 Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Docker Deployment](#docker-deployment)
- [API Documentation](#api-documentation)
- [Backtesting](#backtesting)
- [Telegram Bot](#telegram-bot)
- [Contributing](#contributing)
- [License](#license)

## 🛠 Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager
- Git
- TA-Lib (for technical indicators)

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/OptionsBot.git
   cd OptionsBot
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install TA-Lib**
   
   **On Ubuntu/Debian:**
   ```bash
   sudo apt-get install libta-lib-dev
   ```
   
   **On macOS:**
   ```bash
   brew install ta-lib
   ```
   
   **On Windows:**
   Download and install from: http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-msvc.zip

4. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up configuration**
   ```bash
   cp config/config.example.yaml config/config.yaml
   # Edit config/config.yaml with your settings
   ```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# API Keys
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
POCKET_OPTION_EMAIL=your_email
POCKET_OPTION_PASSWORD=your_password

# Data Sources
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
BINANCE_API_KEY=your_binance_key
BINANCE_SECRET_KEY=your_binance_secret

# Database
REDIS_URL=redis://localhost:6379/0

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/optionsbot.log

# Directories
DATA_DIR=data
MODELS_DIR=models
BACKTEST_RESULTS_DIR=backtest_results
```

### Configuration File

Edit `config/config.yaml`:

```yaml
# Trading Configuration
trading:
  default_trade_amount: 10.0
  max_daily_trades: 50
  max_concurrent_trades: 5
  min_signal_strength: 0.7
  
# Risk Management
risk_management:
  max_risk_per_trade: 0.02  # 2% of balance
  max_daily_loss: 0.10      # 10% of balance
  max_drawdown: 0.20        # 20% maximum drawdown
  
# Data Collection
data:
  symbols: ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"]
  timeframes: ["1m", "5m", "15m", "1h"]
  lookback_days: 30
  
# Model Training
models:
  retrain_interval: 24  # hours
  validation_split: 0.2
  test_split: 0.1
```

## 🚀 Usage

### Basic Usage

1. **Start the bot**
   ```bash
   python main.py
   ```

2. **Run backtesting**
   ```bash
   python -m src.backtesting.strategy_tester
   ```

3. **Train models**
   ```bash
   python -m src.models.model_trainer
   ```

### Command Line Options

```bash
# Run with specific configuration
python main.py --config config/production.yaml

# Run in paper trading mode
python main.py --paper-trading

# Run backtesting only
python main.py --backtest-only

# Enable debug logging
python main.py --log-level DEBUG
```

## 🐳 Docker Deployment

### Quick Start

1. **Build and run with Docker Compose**
   ```bash
   docker-compose up -d
   ```

2. **View logs**
   ```bash
   docker-compose logs -f optionsbot
   ```

3. **Stop services**
   ```bash
   docker-compose down
   ```

### Production Deployment

1. **Build production image**
   ```bash
   docker build -t optionsbot:latest .
   ```

2. **Run with monitoring**
   ```bash
   docker-compose --profile monitoring up -d
   ```

3. **Access services**
   - OptionsBot: http://localhost:8000
   - Grafana: http://localhost:3000 (admin/admin)
   - Prometheus: http://localhost:9090
   - Jupyter: http://localhost:8888

## 📊 Backtesting

### Running Backtests

```python
from src.backtesting import BacktestEngine, StrategyTester
from datetime import datetime, timedelta

# Create backtest engine
engine = BacktestEngine(
    initial_balance=10000,
    commission=0.0,
    start_date=datetime(2023, 1, 1),
    end_date=datetime(2023, 12, 31)
)

# Run backtest
result = engine.run_backtest(strategy, data)

# Analyze results
print(f"Total Return: {result.metrics.total_return:.2%}")
print(f"Sharpe Ratio: {result.metrics.sharpe_ratio:.2f}")
print(f"Max Drawdown: {result.metrics.max_drawdown:.2%}")
```

### Strategy Optimization

```python
from src.backtesting import StrategyTester

# Define parameter ranges
parameter_ranges = {
    'rsi_period': [10, 14, 20],
    'rsi_oversold': [20, 25, 30],
    'rsi_overbought': [70, 75, 80]
}

# Run optimization
tester = StrategyTester()
results = tester.optimize_parameters(
    strategy_class=MyStrategy,
    data=data,
    parameter_ranges=parameter_ranges,
    optimization_metric='sharpe_ratio'
)
```

## 🤖 Telegram Bot

### Setup

1. **Create a Telegram bot**
   - Message @BotFather on Telegram
   - Use `/newbot` command
   - Save the bot token

2. **Configure the bot**
   ```env
   TELEGRAM_BOT_TOKEN=your_bot_token_here
   ```

### Available Commands

- `/start` - Initialize the bot
- `/help` - Show available commands
- `/status` - Get trading status
- `/balance` - Check account balance
- `/signals` - View recent signals
- `/trades` - Show recent trades
- `/settings` - Configure bot settings
- `/stop` - Stop trading

### Interactive Features

- Real-time trade notifications
- Signal alerts with confidence scores
- Performance summaries
- Risk management alerts
- Market analysis updates

## 📈 Performance Monitoring

### Metrics Dashboard

Access the Grafana dashboard at http://localhost:3000 to monitor:

- Real-time P&L
- Win rate and trade statistics
- Risk metrics and drawdown
- Model performance
- System health

### Key Performance Indicators

- **Sharpe Ratio**: Risk-adjusted returns
- **Sortino Ratio**: Downside risk-adjusted returns
- **Calmar Ratio**: Return vs. maximum drawdown
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Gross profit / Gross loss
- **Maximum Drawdown**: Largest peak-to-trough decline

## 🔧 API Documentation

### REST API Endpoints

```
GET  /api/v1/status          - Get bot status
GET  /api/v1/balance         - Get account balance
GET  /api/v1/trades          - Get trade history
GET  /api/v1/signals         - Get recent signals
POST /api/v1/trades          - Place manual trade
POST /api/v1/stop            - Stop trading
POST /api/v1/start           - Start trading
```

### WebSocket Events

```
signal_generated    - New trading signal
trade_opened        - Trade position opened
trade_closed        - Trade position closed
balance_updated     - Account balance changed
status_changed      - Bot status changed
```

## 🧪 Testing

### Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_models.py

# Run integration tests
pytest tests/integration/
```

### Test Categories

- **Unit Tests**: Individual component testing
- **Integration Tests**: Component interaction testing
- **Backtesting Tests**: Strategy validation
- **API Tests**: External API integration

## 📁 Project Structure

```
OptionsBot/
├── src/
│   ├── data/              # Data collection and preprocessing
│   ├── indicators/        # Technical indicators
│   ├── models/           # ML models and training
│   ├── signals/          # Signal generation
│   ├── trading/          # Trading execution
│   ├── bot/              # Telegram bot
│   ├── backtesting/      # Backtesting engine
│   └── utils/            # Utility functions
├── config/               # Configuration files
├── data/                 # Market data storage
├── models/               # Trained model files
├── logs/                 # Application logs
├── tests/                # Test files
├── notebooks/            # Jupyter notebooks
├── monitoring/           # Monitoring configuration
├── docker-compose.yml    # Docker orchestration
├── Dockerfile           # Container definition
├── requirements.txt     # Python dependencies
└── main.py             # Application entry point
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run code formatting
black src/
flake8 src/
```

## ⚠️ Disclaimer

**This software is for educational and research purposes only. Trading financial instruments involves substantial risk of loss and is not suitable for all investors. Past performance is not indicative of future results. Use at your own risk.**

- Always test strategies thoroughly before live trading
- Start with small amounts and paper trading
- Understand the risks involved in binary options trading
- Comply with local financial regulations
- The developers are not responsible for any financial losses

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [TA-Lib](https://ta-lib.org/) for technical analysis
- [scikit-learn](https://scikit-learn.org/) for machine learning
- [TensorFlow](https://tensorflow.org/) for deep learning
- [python-telegram-bot](https://python-telegram-bot.org/) for Telegram integration
- [ccxt](https://github.com/ccxt/ccxt) for exchange connectivity

## 📞 Support

- 📧 Email: support@optionsbot.com
- 💬 Telegram: @OptionsBotSupport
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/OptionsBot/issues)
- 📖 Documentation: [Wiki](https://github.com/yourusername/OptionsBot/wiki)

---

**Happy Trading! 🚀📈**