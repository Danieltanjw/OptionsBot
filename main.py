#!/usr/bin/env python3
"""
OptionsBot - AI-Powered Binary Options Trading Bot

Main application entry point that initializes and coordinates all system components:
- Market data collection and processing
- ML model training and prediction
- Technical analysis and pattern recognition
- Signal generation and validation
- Telegram bot interface
- Risk management and trade execution

Author: OptionsBot Team
Version: 1.0.0
"""

import asyncio
import logging
import signal
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.config.settings import Settings
from src.data.market_data import MarketDataCollector
from src.data.database import DatabaseManager
from src.indicators.technical_indicators import TechnicalIndicators
from src.indicators.pattern_recognition import PatternRecognition
from src.indicators.support_resistance import SupportResistance
from src.models.model_manager import ModelManager
from src.signals.signal_generator import SignalGenerator
from src.bot.telegram_bot import TelegramBot

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('optionsbot.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

class OptionsBot:
    """Main OptionsBot application class"""
    
    def __init__(self):
        self.settings = None
        self.db_manager = None
        self.market_data = None
        self.technical_indicators = None
        self.pattern_recognition = None
        self.support_resistance = None
        self.model_manager = None
        self.signal_generator = None
        self.telegram_bot = None
        self.running = False
        
    async def initialize(self) -> bool:
        """Initialize all system components"""
        try:
            logger.info("🚀 Initializing OptionsBot...")
            
            # Load settings
            logger.info("📋 Loading configuration...")
            self.settings = Settings()
            
            # Initialize database
            logger.info("🗄️ Initializing database...")
            self.db_manager = DatabaseManager(self.settings.database)
            await self.db_manager.initialize()
            
            # Initialize market data collector
            logger.info("📊 Initializing market data collector...")
            self.market_data = MarketDataCollector(
                self.settings.data_sources,
                self.db_manager
            )
            
            # Initialize technical analysis components
            logger.info("🔧 Initializing technical analysis...")
            self.technical_indicators = TechnicalIndicators()
            self.pattern_recognition = PatternRecognition()
            self.support_resistance = SupportResistance()
            
            # Initialize ML model manager
            logger.info("🤖 Initializing ML models...")
            self.model_manager = ModelManager(
                self.settings.models,
                self.db_manager
            )
            
            # Initialize signal generator
            logger.info("📡 Initializing signal generator...")
            self.signal_generator = SignalGenerator(
                self.model_manager,
                self.technical_indicators,
                self.pattern_recognition,
                self.support_resistance,
                self.settings.signals
            )
            
            # Initialize Telegram bot
            if self.settings.telegram.get('enabled', True):
                logger.info("🤖 Initializing Telegram bot...")
                self.telegram_bot = TelegramBot(
                    self.settings.telegram,
                    self.signal_generator,
                    self.model_manager,
                    self.market_data
                )
            
            logger.info("✅ OptionsBot initialization completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize OptionsBot: {e}")
            return False
    
    async def start_data_collection(self):
        """Start market data collection"""
        try:
            logger.info("📈 Starting market data collection...")
            await self.market_data.start_collection()
            logger.info("✅ Market data collection started")
        except Exception as e:
            logger.error(f"❌ Failed to start data collection: {e}")
    
    async def start_model_training(self):
        """Start ML model training"""
        try:
            logger.info("🧠 Starting ML model training...")
            await self.model_manager.start_training()
            logger.info("✅ ML model training started")
        except Exception as e:
            logger.error(f"❌ Failed to start model training: {e}")
    
    async def start_signal_generation(self):
        """Start signal generation"""
        try:
            logger.info("📡 Starting signal generation...")
            # Signal generation will be triggered by data updates and bot requests
            logger.info("✅ Signal generation ready")
        except Exception as e:
            logger.error(f"❌ Failed to start signal generation: {e}")
    
    async def start_telegram_bot(self):
        """Start Telegram bot"""
        try:
            if self.telegram_bot:
                logger.info("🤖 Starting Telegram bot...")
                await self.telegram_bot.start()
                logger.info("✅ Telegram bot started")
            else:
                logger.info("ℹ️ Telegram bot disabled")
        except Exception as e:
            logger.error(f"❌ Failed to start Telegram bot: {e}")
    
    async def run(self):
        """Run the main application"""
        try:
            # Initialize all components
            if not await self.initialize():
                logger.error("❌ Initialization failed. Exiting.")
                return
            
            self.running = True
            logger.info("🚀 Starting OptionsBot services...")
            
            # Start all services concurrently
            tasks = []
            
            # Start data collection
            tasks.append(asyncio.create_task(self.start_data_collection()))
            
            # Start model training
            tasks.append(asyncio.create_task(self.start_model_training()))
            
            # Start signal generation
            tasks.append(asyncio.create_task(self.start_signal_generation()))
            
            # Start Telegram bot
            tasks.append(asyncio.create_task(self.start_telegram_bot()))
            
            # Wait for all tasks to complete or until shutdown
            logger.info("✅ All services started successfully!")
            logger.info("🎯 OptionsBot is now running and ready to trade!")
            
            # Keep the application running
            while self.running:
                await asyncio.sleep(1)
                
                # Perform periodic health checks
                await self.health_check()
            
        except KeyboardInterrupt:
            logger.info("🛑 Received shutdown signal")
        except Exception as e:
            logger.error(f"❌ Unexpected error in main loop: {e}")
        finally:
            await self.shutdown()
    
    async def health_check(self):
        """Perform periodic health checks"""
        try:
            # Check every 5 minutes
            if datetime.now().minute % 5 == 0 and datetime.now().second == 0:
                logger.info("🔍 Performing health check...")
                
                # Check model manager health
                if self.model_manager:
                    model_health = await self.model_manager.health_check()
                    if not model_health.get('healthy', False):
                        logger.warning("⚠️ ML models health check failed")
                
                # Check data connection
                if self.market_data and not self.market_data.is_connected():
                    logger.warning("⚠️ Market data connection lost")
                    await self.market_data.reconnect()
                
                logger.info("✅ Health check completed")
                
        except Exception as e:
            logger.error(f"❌ Health check error: {e}")
    
    async def shutdown(self):
        """Gracefully shutdown all services"""
        logger.info("🛑 Shutting down OptionsBot...")
        
        try:
            self.running = False
            
            # Stop Telegram bot
            if self.telegram_bot:
                logger.info("🤖 Stopping Telegram bot...")
                await self.telegram_bot.stop()
            
            # Stop model manager
            if self.model_manager:
                logger.info("🧠 Stopping ML models...")
                await self.model_manager.cleanup()
            
            # Stop market data collection
            if self.market_data:
                logger.info("📊 Stopping market data collection...")
                await self.market_data.stop_collection()
            
            # Close database connections
            if self.db_manager:
                logger.info("🗄️ Closing database connections...")
                await self.db_manager.close()
            
            logger.info("✅ OptionsBot shutdown completed")
            
        except Exception as e:
            logger.error(f"❌ Error during shutdown: {e}")

def signal_handler(signum, frame):
    """Handle shutdown signals"""
    logger.info(f"Received signal {signum}")
    # The main loop will handle the actual shutdown

async def main():
    """Main entry point"""
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Create and run the bot
    bot = OptionsBot()
    await bot.run()

if __name__ == "__main__":
    try:
        # Print startup banner
        print("""
╔══════════════════════════════════════════════════════════════╗
║                        OptionsBot v1.0                      ║
║              AI-Powered Binary Options Trading Bot          ║
║                                                              ║
║  🤖 Machine Learning Models    📊 Technical Analysis        ║
║  📡 Signal Generation         🔔 Telegram Integration       ║
║  📈 Real-time Data           ⚡ Automated Trading           ║
╚══════════════════════════════════════════════════════════════╝
        """)
        
        # Run the application
        asyncio.run(main())
        
    except KeyboardInterrupt:
        logger.info("👋 OptionsBot stopped by user")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        sys.exit(1)
"""
OptionsBot - Automated Binary Options Trading Bot for Telegram

A comprehensive trading bot that integrates with Pocket Option for automated
binary options trading using machine learning models and technical analysis.

Author: AI Assistant
Version: 1.0.0
"""

import asyncio
import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from loguru import logger

from src.config.settings import Settings
from src.bot.telegram_bot import OptionsTradingBot
from src.data.data_manager import DataManager
from src.ml.model_manager import ModelManager
from src.trading.signal_generator import SignalGenerator
from src.trading.risk_manager import RiskManager
from src.api.pocket_option import PocketOptionAPI


def setup_logging(settings: Settings):
    """Configure logging for the application."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logger.remove()  # Remove default handler
    
    # Console logging
    logger.add(
        sys.stdout,
        level=settings.logging.level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )
    
    # File logging
    logger.add(
        settings.logging.file_path,
        level=settings.logging.level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation=settings.logging.max_file_size,
        retention=f"{settings.logging.backup_count} files",
        compression="zip"
    )


async def initialize_components(settings: Settings):
    """Initialize all bot components."""
    logger.info("Initializing OptionsBot components...")
    
    # Initialize data manager
    data_manager = DataManager(settings)
    await data_manager.initialize()
    
    # Initialize ML model manager
    model_manager = ModelManager(settings)
    await model_manager.load_models()
    
    # Initialize Pocket Option API
    pocket_api = PocketOptionAPI(settings)
    await pocket_api.initialize()
    
    # Initialize risk manager
    risk_manager = RiskManager(settings)
    
    # Initialize signal generator
    signal_generator = SignalGenerator(
        settings=settings,
        data_manager=data_manager,
        model_manager=model_manager,
        risk_manager=risk_manager
    )
    
    # Initialize Telegram bot
    telegram_bot = OptionsTradingBot(
        settings=settings,
        data_manager=data_manager,
        model_manager=model_manager,
        signal_generator=signal_generator,
        risk_manager=risk_manager,
        pocket_api=pocket_api
    )
    
    return {
        'data_manager': data_manager,
        'model_manager': model_manager,
        'signal_generator': signal_generator,
        'risk_manager': risk_manager,
        'pocket_api': pocket_api,
        'telegram_bot': telegram_bot
    }


async def main():
    """Main application entry point."""
    try:
        # Load environment variables
        load_dotenv()
        
        # Load settings
        settings = Settings()
        
        # Setup logging
        setup_logging(settings)
        
        logger.info("Starting OptionsBot...")
        logger.info(f"Demo mode: {settings.pocket_option.demo_mode}")
        
        # Initialize components
        components = await initialize_components(settings)
        
        # Start the Telegram bot
        telegram_bot = components['telegram_bot']
        
        logger.info("OptionsBot is now running. Press Ctrl+C to stop.")
        
        # Run the bot
        await telegram_bot.run()
        
    except KeyboardInterrupt:
        logger.info("Received shutdown signal. Stopping OptionsBot...")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
    finally:
        logger.info("OptionsBot stopped.")


if __name__ == "__main__":
    # Ensure required directories exist
    for directory in ["data", "logs", "models", "charts"]:
        Path(directory).mkdir(exist_ok=True)
    
    # Run the application
    asyncio.run(main())