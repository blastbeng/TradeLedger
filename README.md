# TradeLedger

An advanced, AI-powered trading bot focused on **medium to long-term investment horizons**. It uses an external LLM (Ollama or OpenAI) to dynamically select Italian stocks, ETFs, and government bonds (BTPs), generate trading strategies, and manage risk. It uses **yfinance** and custom scrapers for market data and supports two operation modes: **Paper Trader** (simulated) and **Notifier** (signal-only with manual trade tracking via web UI).

## Key Features

- **LLM-driven decisions**: It uses external LLMs (Ollama or OpenAI-compatible) to dynamically select Italian stocks, ETFs, and government bonds (BTPs), generate trading strategies, and manage risk. Supports per-role model configuration (mind, actuator, weak) with automatic fallback to secondary providers. It dynamically adjusts LLM model tier, prompt complexity, and temperature based on market volatility and context.
- **Multi-Asset Support**: Trades Italian stocks (Borsa Italiana / Euronext Milan), UCITS ETFs, and BTPs (Italian government bonds). Data for BTPs is fetched from Borsa Italiana.
- **Advanced Technical Analysis**: Computes a wide array of indicators (RSI, MACD, Bollinger Bands, Ichimoku, Parabolic SAR, Keltner Channels, VWAP, ADX, OBV, MFI, CCI, Williams %R, Donchian Channels, Stochastic, ATR, EMA) to feed context to the LLM.
- **Market Regime Classification**: Automatically classifies market conditions (trending, ranging, volatile) to inform strategy decisions.
- **Backtesting Engine**: Simulates strategies on historical OHLCV data, supporting trailing stops, partial take-profit levels, and breakeven logic to validate LLM signals before execution.
- **News & Sentiment Analysis**: Fetches and analyzes financial news from multiple sources (NewsAPI, Twitter, Reddit, RSS, Google News, StockTwits, YouTube), caching sentiment scores to provide additional context to the LLM.
- **Risk Management**: Automatic stop-loss, take-profit, and trailing stops for every position. Includes hard maximum loss limits, daily loss circuit breakers, portfolio drawdown protection, and pause/resume logic based on consecutive losses and market conditions. Supports periodic portfolio rebalancing.
- **Two operation modes**:
  - `paper`: Custom paper trading simulator with configurable fees, SQLite persistence, and silent Telegram notifications.
  - `notify`: Signal-only mode that sends audible Telegram alerts for BUY/SELL signals and allows manual trade logging via the web dashboard.
- **Market hours**: Uses `pandas_market_calendars` to determine when Euronext Milan (XMIL) is open, with configurable pre-market and post-market active periods.
- **Telegram bot**: Receive trade notifications (audible for signals, silent for routine updates) and control the bot with commands.
- **Web dashboard**: Real-time view of positions, balances, trades, and profit. Includes manual trade entry form in notify mode, OHLCV charting, LLM metrics dashboard, and simulation lab for backtesting and decision testing. The dashboard is a Progressive Web App (PWA) with offline support, installable on mobile devices, and includes CSRF protection, session-based authentication, and rate limiting.
- **Database-backed indicators**: Technical indicators are pre-computed in background jobs after each candle download and stored in a dedicated database table. This decouples indicator computation from symbol re-evaluation, making the re-evaluation loop faster and non-blocking.
- **Redis caching**: LLM responses and market data are cached to reduce API calls. Logs are also pushed to Redis for the web dashboard.
- **Dockerized**: Ready to run with Docker Compose (includes Redis).

## How It Works

The bot operates through a series of asynchronous background loops managed by the `TradingEngine`:

1. **Data Collection**: Periodically downloads OHLCV data for all tradable assets and fills historical gaps. After each symbol's candles are downloaded, technical indicators (RSI, MACD, Bollinger Bands, ADX, ATR, etc.) are computed in a background job and stored in the database. News articles are fetched and analyzed for sentiment.
2. **Symbol Reevaluation**: The LLM evaluates the current portfolio and available assets, selecting the optimal mix of symbols to track based on performance, market breadth, sentiment, and pre-computed indicators fetched from the database.
3. **Signal Generation**: For each tracked symbol, the bot fetches pre-computed indicators from the database, classifies the market regime, and builds a complex prompt. The LLM generates a preliminary trading decision (BUY/SELL/HOLD) with specific parameters (stop-loss, take-profit, hold time).
4. **Backtesting & Validation**: The preliminary decision is backtested against historical data. The `Signal` is validated to ensure risk-reward ratios and stop-loss distances are sane.
5. **Final Decision**: A final LLM call is made with the backtest results and preliminary decision to confirm the trade.
6. **Execution**: If confirmed, the bot executes the trade (via paper trader or notification) and places exit orders. It continuously monitors positions for risk management, partial take-profits, and trailing stops.

## Supported Assets

- **Stocks**: Italian stocks listed on Borsa Italiana (suffix `.MI`). Discovered via Wikipedia, FinanceDatabase, and static lists.
- **ETFs**: Italian UCITS ETFs.
- **BTPs**: Italian government bonds (BTPs) discovered from Borsa Italiana. Candle data is fetched from Borsa Italiana.

## Technical Indicators

The bot uses the following indicators to build LLM prompts:
- **Trend**: EMA, MACD, ADX, Ichimoku Cloud, Parabolic SAR, VWAP, Pivot Points.
- **Momentum**: RSI, Stochastic, MFI, CCI, Williams %R, OBV.
- **Volatility**: ATR, Bollinger Bands, Keltner Channels, Donchian Channels.

## News & Sentiment

The bot can fetch and analyze news from the following sources (if API keys are provided):
- NewsAPI
- Twitter (via Tweepy)
- Reddit (via PRAW)
- RSS Feeds (configurable list)
- Google News RSS
- StockTwits
- YouTube Data API v3
- Facebook Graph API
- Banca d'Italia BTP News

Sentiment is analyzed using an LLM, and results are cached in the database to provide context to the LLM during strategy generation.

## Libraries & Technologies

- **Language**: Python 3.11+
- **Web Framework**: FastAPI, Uvicorn, WebSockets
- **Database**: SQLite (via `sqlite3`) or PostgreSQL (via `psycopg`)
- **Caching/Queue**: Redis
- **Market Data**: `yfinance`, `pandas_market_calendars`, `financedatabase`, `beautifulsoup4` (for scraping Borsa Italiana and Banca d'Italia)
- **LLM**: `httpx` (for OpenAI-compatible API and Ollama API)
- **Telegram**: `python-telegram-bot`
- **Data Validation**: `pydantic`, `pydantic-settings`
- **Data Processing**: `pandas`, `numpy`, `TA-Lib`

## Configuration

Copy `.env.example` to `.env` and fill in your settings. Here are the key variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `TRADING_MODE` | `paper` (simulated) or `notify` (signal-only) | `paper` |
| `TICKER_SUFFIX` | Yahoo Finance suffix for Italian stocks | `.MI` |
| `TARGET_COUNTRY` | Country filter for stock discovery | `italy` |
| `BASE_CURRENCY` | Quote currency | `EUR` |
| `PAPER_INITIAL_BALANCE` | Initial balance for paper trading | `10000.0` |
| `MAX_SYMBOLS` | Maximum number of stocks to trade simultaneously | `10` |
| `LLM_PROVIDER` | `ollama` or `openai` | `ollama` |
| `LLM_TIMEOUT` | LLM request timeout in seconds | `60` |
| `LLM_TEMPERATURE` | Base LLM temperature (0.0–2.0) | `0.1` |
| `LLM_MIND_TEMPERATURE` | Temperature range for mind model (e.g. "0.2-0.5") | |
| `LLM_ACTUATOR_TEMPERATURE` | Temperature range for actuator model (e.g. "0.0-0.1") | |
| `LLM_WEAK_PROVIDER` | Provider for weak model (empty = use global) | |
| `LLM_WEAK_TEMPERATURE` | Temperature range for weak model (e.g. "0.1") | |
| `LLM_MIND_MODEL` | Model name for mind role (e.g., `gpt-4o`) | |
| `LLM_ACTUATOR_MODEL` | Model name for actuator role (e.g., `gpt-4o-mini`) | |
| `LLM_WEAK_MODEL` | Model name for weak role | |
| `LLM_FALLBACK_ENABLED` | Enable automatic fallback to secondary provider | `true` |
| `LLM_MIND_PROVIDER` | Provider for mind model (empty = use global) | |
| `LLM_ACTUATOR_PROVIDER` | Provider for actuator model (empty = use global) | |
| `MAX_DAILY_LOSS_PCT` | Maximum daily loss as a fraction of initial balance (0.05 = 5%) | `0.05` |
| `HARD_MAX_LOSS_PCT` | Hard maximum unrealized loss percentage that forces exit (0.15 = 15%) | `0.15` |
| `BTP_MAX_TAKE_PROFIT_PCT` | Maximum take-profit percentage for BTPs (0.03 = 3%) | `0.03` |
| `BTP_MAX_STOP_LOSS_PCT` | Maximum stop-loss percentage for BTPs (0.03 = 3%) | `0.03` |
| `BTP_HARD_MAX_LOSS_PCT` | Hard maximum unrealized loss percentage for BTPs (0.05 = 5%) | `0.05` |
| `PORTFOLIO_REBALANCE_ENABLED` | Enable periodic portfolio rebalancing | `true` |
| `PORTFOLIO_REBALANCE_INTERVAL_SECONDS` | Interval for portfolio rebalance | `7776000` |
| `MAX_POSITION_AGE_MULTIPLIER` | Maximum position age as a multiple of the original max_hold_time_seconds | `2.0` |
| `PORTFOLIO_COOLDOWN_MAX_CONSEC_LOSSES` | Maximum consecutive losses before portfolio cooldown | `5` |
| `PORTFOLIO_COOLDOWN_SECONDS` | Portfolio cooldown duration in seconds | `3600` |
| `REINVEST_DIVIDENDS` | Enable dividend reinvestment | `false` |
| `NEWS_ENABLED` | Enable news fetching and sentiment | `false` |
| `NEWS_API_KEY` | NewsAPI.org API key | |
| `TWITTER_BEARER_TOKEN` | Twitter API v2 bearer token | |
| `REDDIT_CLIENT_ID` | Reddit API client ID | |
| `REDDIT_CLIENT_SECRET` | Reddit API client secret | |
| `RSS_FEEDS` | List of RSS feed URLs | `[]` |
| `YOUTUBE_API_KEY` | YouTube Data API v3 key | |
| `YAHOO_FINANCE_ENABLED` | Enable Yahoo Finance fallback for quotes | `true` |
| `ALPHAVANTAGE_ENABLED` | Enable Alpha Vantage for quotes/candles | `false` |
| `ALPHAVANTAGE_API_KEY` | Alpha Vantage API key | |
| `IEX_ENABLED` | Enable IEX Cloud for quotes/candles | `false` |
| `IEX_API_KEY` | IEX Cloud API key | |
| `BANCA_D_ITALIA_BTP_NEWS_ENABLED` | Enable Banca d'Italia BTP news scraping | `false` |
| `FACEBOOK_PAGE_ACCESS_TOKEN` | Facebook Graph API token | |
| `FACEBOOK_PAGE_ID` | Facebook Page ID | |
| `WEB_USERNAME` | Web dashboard username (required unless `WEB_AUTH_DISABLED=true`) | |
| `WEB_PASSWORD` | Web dashboard password (required unless `WEB_AUTH_DISABLED=true`) | |
| `WEB_AUTH_DISABLED` | Explicitly disable web auth/CSRF checks (insecure) | `false` |
| `WEB_COOKIE_SECURE` | Add the `Secure` attribute to session/CSRF cookies (enable behind HTTPS) | `false` |
| `WEB_TRUST_PROXY_HEADERS` | Honour `X-Forwarded-For` for rate limiting (enable only behind a trusted reverse proxy) | `false` |
| `WEB_RATE_LIMIT_REQUESTS` | Web rate limit requests per window | `300` |
| `WEB_RATE_LIMIT_WINDOW` | Web rate limit window in seconds | `60` |
| `BTP_FEE_PERC` | Fee percentage for BTP trades | `0.0024` |
| `BTP_MIN_FEE` | Minimum fee for BTP trades | `3.50` |
| `BTP_IS_PRIMARY_ISSUANCE` | Whether BTPs are primary issuance (zero fees) | `false` |
| `STOCK_FEE_PERC` | Fee percentage for stock trades | `0.0024` |
| `STOCK_FEE_MIN` | Minimum fee for stock trades | `3.50` |
| `STOCK_FEE_FIXED` | Fixed fee for stock trades | `2.50` |
| `TOBIN_TAX_RATE` | Tobin tax rate for stock buys | `0.0012` |
| `REDIS_HOST` | Redis host | `redis` |
| `REDIS_PORT` | Redis port | `6379` |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token (optional) | |
| `TELEGRAM_CHAT_ID` | Default chat ID (set via /start) | |
| `WEB_HOST` | Web server host | `0.0.0.0` |
| `WEB_PORT` | Web server port | `8083` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `NOTIFICATION_VERBOSITY` | Notification verbosity: all, errors_only, trades_only, none | `all` |
| `OHLCV_TIMEFRAMES` | List of timeframes to fetch | `["5Y", "3Y", "1Y", "6M", "3M", "1M", "1w", "1d", "1h"]` |
| `OHLCV_RETENTION_DAYS` | Days of historical OHLCV data to keep | `3650` |
| `MARKET_DATA_REFRESH_SECONDS` | Interval for tracked symbol OHLCV download | `900` |
| `FULL_ASSET_OHLCV_DOWNLOAD_INTERVAL_SECONDS` | Interval for all-asset OHLCV download | `21600` |
| `DB_HOST` | PostgreSQL host (empty = use SQLite) | |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_NAME` | PostgreSQL database name | `trade_ledger` |
| `DB_USER` | PostgreSQL user | `trade_ledger` |
| `DB_PASSWORD` | PostgreSQL password | |
| `DATABASE_BACKEND` | Database backend (`sqlite` or `postgresql`) | `sqlite` |
| `DATABASE_PATH` | Path to SQLite database file (if using sqlite) | `data/trading_bot.db` |
| `DATA_DIR` | Data directory for logs, database, etc. | `data` |
| `LLM_CHUNK_SIZE` | Number of candidate symbols per LLM chunk call | `20` |
| `LLM_CHUNK_CONCURRENCY_LIMIT` | Maximum concurrent LLM chunk evaluations | `5` |
| `LLM_ACTUATOR_TIMEOUT` | LLM timeout (seconds) for time-critical actuator calls | `60.0` |
| `LLM_FALLBACK_TIMEOUT` | LLM timeout (seconds) for fallback model calls | `600.0` |
| `LLM_CACHE_TTL` | LLM cache time-to-live (seconds) | `1800` |
| `LLM_MIND_CACHE_TTL` | LLM mind model cache time-to-live (seconds) | `3600` |
| `AOL_LLM_PROVIDER` | Always-Online Locally hosted weak model provider (last resort fallback) | |
| `AOL_LLM_MODEL` | Always-Online Locally hosted weak model name | `[]` |
| `AOL_LLM_API_KEY` | Always-Online Locally hosted weak model API key | |
| `AOL_BASE_URL` | Always-Online Locally hosted weak model base URL | |
| `AOL_MAX_INPUT_TOKENS` | Max input tokens for AOL model | `16384` |
| `AOL_TIMEOUT` | AOL timeout (seconds) for last-resort fallback calls | `120.0` |
| `HARD_MAX_LOSS_PCT_1H` | Timeframe-specific hard max loss for 1h | `0.10` |
| `HARD_MAX_LOSS_PCT_1D` | Timeframe-specific hard max loss for 1d | `0.12` |
| `HARD_MAX_LOSS_PCT_1W` | Timeframe-specific hard max loss for 1w | `0.15` |
| `HARD_MAX_LOSS_PCT_1M` | Timeframe-specific hard max loss for 1M | `0.20` |
| `HARD_MAX_LOSS_PCT_3M` | Timeframe-specific hard max loss for 3M | `0.25` |
| `HARD_MAX_LOSS_PCT_6M_1Y` | Timeframe-specific hard max loss for 6M/1Y | `0.30` |
| `BTP_HARD_MAX_LOSS_PCT_1H` | Timeframe-specific BTP hard max loss for 1h | `0.03` |
| `BTP_HARD_MAX_LOSS_PCT_1D` | Timeframe-specific BTP hard max loss for 1d | `0.04` |
| `BTP_HARD_MAX_LOSS_PCT_1W` | Timeframe-specific BTP hard max loss for 1w | `0.05` |
| `BTP_HARD_MAX_LOSS_PCT_1M` | Timeframe-specific BTP hard max loss for 1M | `0.06` |
| `BTP_HARD_MAX_LOSS_PCT_3M` | Timeframe-specific BTP hard max loss for 3M | `0.08` |
| `BTP_HARD_MAX_LOSS_PCT_6M_1Y` | Timeframe-specific BTP hard max loss for 6M/1Y | `0.10` |
| `MAX_PARTIAL_TP_REVIEWS` | Maximum consecutive partial take-profit reviews | `10` |
| `MAX_DUST_SWEEP_REVIEWS` | Maximum consecutive dust sweep reviews | `10` |
| `NATIVE_STOP_FILL_TIMEOUT_SECONDS` | Max time to wait for native stop-loss to fill | `300` |
| `DUST_KEEP_TIMEOUT_SECONDS` | Maximum time dust can be kept before auto-selling | `604800` |
| `TRIGGERED_REEVALUATION_COOLDOWN` | Minimum seconds between condition-triggered re-evaluations | `1800` |
| `EVAL_INTERVAL_1H` | Evaluation interval for 1h timeframe (seconds) | `900` |
| `EVAL_INTERVAL_1D` | Evaluation interval for 1d timeframe (seconds) | `1800` |
| `EVAL_INTERVAL_1W` | Evaluation interval for 1w timeframe (seconds) | `3600` |
| `EVAL_INTERVAL_1M` | Evaluation interval for 1M timeframe (seconds) | `86400` |
| `EVAL_INTERVAL_3M` | Evaluation interval for 3M timeframe (seconds) | `172800` |
| `EVAL_INTERVAL_6M_1Y` | Evaluation interval for 6M/1Y timeframe (seconds) | `604800` |
| `EVAL_INTERVAL_DEFAULT` | Default evaluation interval (seconds) | `3600` |
| `MAX_SKIP_INTERVAL_SECONDS` | Maximum interval (seconds) to skip LLM evaluation | `604800` |
| `QUOTE_MAX_STALENESS_SECONDS` | Maximum age (seconds) for a quote to be considered fresh | `3600.0` |
| `FULL_ASSET_NEWS_DOWNLOAD_INTERVAL_SECONDS` | Interval for all-asset news download (seconds) | `10800` |
| `OHLCV_DOWNLOAD_SYMBOL_DELAY_SECONDS` | OHLCV download staggering (delay between symbols) | `2.0` |
| `BACKFILL_MAX_CANDLES_PER_CALL` | Maximum OHLCV candles to insert in a single backfill call | `5000` |
| `MAX_GAPS_PER_CYCLE` | Maximum number of OHLCV gaps to fill per cycle | `20` |
| `MAX_BACKTEST_VARIANTS` | Maximum number of backtest variants per cycle | `10` |
| `MAX_CONCURRENT_BACKTESTS` | Maximum number of concurrent backtest variants | `8` |
| `DB_EXECUTOR_WORKERS` | Thread pool size for database executor | `10` |
| `DOWNLOAD_EXECUTOR_WORKERS` | Thread pool size for download executor | `10` |
| `QUOTE_EXECUTOR_WORKERS` | Thread pool size for quote executor | `20` |
| `EXCHANGE_SEMAPHORE_LIMIT` | Async semaphore concurrency limit for exchanges | `10` |
| `NEWS_SEMAPHORE_LIMIT` | Async semaphore concurrency limit for news | `5` |
| `INDICATOR_SEMAPHORE_LIMIT` | Async semaphore concurrency limit for indicators | `4` |
| `DOWNLOAD_SEMAPHORE_LIMIT` | Async semaphore concurrency limit for downloads | `5` |
| `SYMBOL_PROCESSING_SEMAPHORE_LIMIT` | Async semaphore concurrency limit for symbol processing | `3` |
| `FORCE_DOWNLOAD_ALL_CONCURRENCY` | Concurrency limit for force downloading all assets | `2` |
| `FORCE_DOWNLOAD_TRACKED_CONCURRENCY` | Concurrency limit for force downloading tracked assets | `10` |
| `FULL_DOWNLOAD_CONCURRENCY` | Concurrency limit for full asset downloads | `2` |
| `ORPHANED_ORDER_TIMEOUT_SECONDS` | Orphaned order timeout (seconds) | `600.0` |
| `SYMBOL_EVALUATION_DELAY_SECONDS` | Delay between symbol evaluations (seconds) | `1.0` |
| `BACKTEST_MIN_CANDLES` | Minimum candles required for backtesting | `5` |
| `BACKTEST_SLIPPAGE_BASE_PCT` | Backtest slippage base percentage | `0.001` |
| `BACKTEST_SLIPPAGE_MAX_PCT` | Backtest slippage max percentage | `0.01` |
| `MIN_STATISTICALLY_SIGNIFICANT_CANDLES` | Minimum candles for statistical significance | `5` |
| `STALENESS_NOTIFY_THRESHOLD_SECONDS` | Staleness notify threshold (seconds) | `3600` |
| `NEWS_UPDATE_INTERVAL_MINUTES` | News update interval (minutes) | `60` |
| `NEWS_RATE_LIMIT_ENABLED` | Enable rate limiting for news providers | `true` |
| `ENTRY_SIGNAL_MACD_ATR_MULT` | Entry signal MACD magnitude threshold as a multiple of ATR | `0.05` |
| `NEWS_SENTIMENT_EXIT_TF_SECONDS` | News sentiment exit timeframe threshold (seconds) | `604800` |
| `WALK_FORWARD_CANDLE_THRESHOLD` | Walk-forward backtest candle threshold | `100` |
| `PARTIAL_FILL_VOLUME_CAP_PCT` | Partial fill volume cap (fraction of last minute's volume) | `0.1` |
| `MAX_CORR_SYMBOLS` | Maximum number of symbols in correlation matrix computation | `50` |
| `SENTIMENT_SHIFT_THRESHOLD` | Sentiment shift threshold to trigger immediate re-evaluation | `0.3` |
| `NOTIFICATION_LOG_ENABLED` | Enable notification logging | `true` |

### Web Authentication

The web API fails closed: protected `/api/v1/*` endpoints (including trading controls)
return HTTP `503` when `WEB_USERNAME` and/or `WEB_PASSWORD` are unset, and `/api/v1/ws`
rejects the WebSocket handshake. Set both to enable session-cookie + CSRF authentication. Existing deployments with empty credentials must
configure them, or explicitly opt out with `WEB_AUTH_DISABLED=true` (insecure, logs a
warning and disables auth/CSRF checks even if credentials are set). `/health` remains
public for container healthchecks; `/api/v1/login` only succeeds when credentials are
configured.

Set `WEB_COOKIE_SECURE=true` when the dashboard is served over HTTPS so the session and
CSRF cookies carry the `Secure` attribute. Rate limiting keys on the socket peer address
unless `WEB_TRUST_PROXY_HEADERS=true`, in which case a valid `X-Forwarded-For` client IP
is used (enable only behind a trusted reverse proxy). `/api/v1/restart` returns first and
then sends `SIGTERM` to the process so the normal graceful shutdown path runs and Docker's
restart policy brings the container back; `/api/v1/simulate/*` rejects malformed symbol
path parameters with `400` before any market-data or LLM work starts.

## Quick Start (Docker)

1. Ensure Docker and Docker Compose are installed.
2. Clone the repository and navigate to its directory.
3. Copy `.env.example` to `.env` and edit as needed. To use PostgreSQL instead of SQLite, fill in the `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` variables.
4. Run:
   ```bash
   docker-compose up -d
   ```
   This starts Redis, PostgreSQL (optional), and the bot.
5. Access the web dashboard at `http://localhost:8083`.
6. If Telegram is configured, send `/start` to your bot to begin receiving notifications.

## Running Locally

1. Install Python 3.11+, Redis, and (optionally) PostgreSQL.
2. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   **Note:** TA-Lib C library must be installed separately. See [TA-Lib installation instructions](https://github.com/TA-Lib/ta-lib-python#installation).
3. Copy `.env.example` to `.env` and configure. To use PostgreSQL, set the `DB_*` variables; otherwise SQLite is used by default.
4. Start Redis (e.g., `redis-server`).
5. Run the bot:
   ```bash
   python -m src.main
   ```

## Continuous Integration (GitHub Actions)

Workflow: `.github/workflows/ci.yml`, triggered on `pull_request` and on `push` to `main` (superseded runs are cancelled via `concurrency`).

| Job | What it does |
|-----|--------------|
| `static` | `python -m compileall -q src tests` on Python 3.11 (no heavy dependencies) |
| `test` | Builds the TA-Lib C library from tag `v0.8.4` (cached by OS/arch) and the TA-Lib Python wheel (cached by OS/arch/Python/`requirements.txt`), installs `requirements.txt` and `requirements-dev.txt`, starts PostgreSQL 15 and Redis 7 service containers, then runs `python -m pytest tests/ -q` |

The `test` job sets throwaway CI-only values `DB_HOST=localhost`, `DB_PORT=5432`, `DB_NAME=trade_ledger`, `DB_USER=trade_ledger`, `DB_PASSWORD=trade_ledger_ci`, `REDIS_HOST=localhost`, `REDIS_PORT=6379`, `REDIS_DB=2`. No repository secrets or variables are required. Container image build/publish and deployment are not part of this workflow.

## Telegram Commands

| Command | Description |
|---------|-------------|
| `/start` | Register chat for notifications |
| `/menu` | Show the interactive keyboard menu |
| `/pause` | Pause trading |
| `/resume` | Resume trading |
| `/status` | Show current symbols, positions, and balances |
| `/trades` | Show open trades and queued orders |
| `/profit` | Show profit/loss summary |
| `/performance` | Show performance by symbol |
| `/risk` | Show risk metrics |
| `/market` | Show market status |
| `/news` | Show news summaries for tracked symbols |
| `/news_status` | Show news article counts for tracked symbols |
| `/sell` | Sell all positions or a specific one by ID |
| `/reset` | Reset paper trading state |
| `/backfill` | Force backfill of all discovered symbols |
| `/signals` | Show latest LLM signals |

## Web API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check (includes Redis status) |
| `GET /api/status` | Current symbols, positions, balances, paused state |
| `GET /api/trades` | Open trades |
| `GET /api/profit` | Profit/loss summary |
| `GET /api/performance` | Performance by symbol |
| `GET /api/risk` | Risk metrics |
| `GET /api/history` | Closed trades |
| `GET /api/config` | Current configuration |
| `POST /api/pause` | Pause trading |
| `POST /api/resume` | Resume trading |
| `POST /api/sell` | Sell all or specific position |
| `POST /api/manual-trade` | Log a manual trade (notify mode only) |
| `GET /api/manual-trades` | List manual trades |
| `GET /api/ohlcv/{symbol}` | OHLCV candles for charting |
| `POST /api/force-reeval` | Force immediate symbol re-evaluation |
| `POST /api/force-download` | Force download of all asset OHLCV data |
| `POST /api/restart` | Restart the application |
| `POST /api/simulate/backtest/{symbol}` | Simulate a backtest for a symbol |
| `POST /api/simulate/decision/{symbol}` | Simulate an LLM decision for a symbol |
| `WS /ws` | Real-time dashboard data |
| `POST /api/force-backfill` | Force backfill of all discovered symbols |
| `POST /api/reload` | Reload settings from `.env` |
| `GET /api/discovered-symbols` | Return all discovered symbols for autocomplete |
| `GET /api/ticker/{symbol}` | Return quote for a single symbol |
| `GET /api/tickers` | Return quotes for a comma-separated list of symbols |
| `GET /api/llm-metrics` | Return aggregated LLM metrics for the dashboard |
| `POST /api/llm-metrics/reset` | Wipe all LLM metrics |
| `GET /api/llm-metrics/timeseries` | Return aggregated LLM metrics for charting |
| `GET /api/llm-decision-quality` | Return LLM decision quality metrics |
| `GET /api/logs` | Return the most recent log entries from Redis |
| `GET /api/messages` | Return messages stored for the web interface |
| `GET /api/market-status` | Return market status |
| `GET /api/news` | Return news summaries for tracked symbols |
| `POST /api/config/update-interval` | Update the WebSocket payload cache TTL |
| `POST /api/login` | Authenticate and set session cookie |
| `POST /api/logout` | Clear session cookie |

## Project Structure

```
.
├── src/
│   ├── config/          # Settings and validation
│   ├── database.py      # Database connection wrappers, migrations, state persistence, metrics
│   ├── exchanges/       # yfinance market data, fees, BTP scrapers, Borsa Italiana API
│   ├── indicators.py    # Technical indicators computation
│   ├── llm/             # LLM client, caching, prompts
│   ├── main.py          # Application entry point
│   ├── news/            # News fetcher and sentiment analysis
│   ├── strategies/      # Signal, strategy, validation, backtester
│   ├── telegram/        # Telegram bot
│   ├── trading/         # Engine, paper trader (no live trader — paper only)
│   │   └── components/  # Buy/exit/order executors, market data, position managers, shared state
│   ├── utils/           # Redis client, retry, event bus, BTP policy
│   └── web/             # FastAPI app and dashboard
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## License

MIT License – see `LICENSE` file.
