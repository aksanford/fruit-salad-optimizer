from datetime import date, datetime
from zoneinfo import ZoneInfo

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from env vars (or .env). Only DATABASE_URL is required."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://fso:fso@localhost:5432/fso"

    # Free keys. Each source is skipped (not failed) when its key is missing.
    bls_api_key: str | None = None        # https://data.bls.gov/registrationEngine/
    ams_api_key: str | None = None        # MyMarketNews profile -> API key
    eia_api_key: str | None = None        # https://www.eia.gov/opendata/register.php
    kroger_client_id: str | None = None   # https://developer.kroger.com (Production app, scope product.compact)
    kroger_client_secret: str | None = None

    bls_url: str = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    ams_url: str = "https://marsapi.ams.usda.gov/services/v1.2/reports"
    weather_url: str = "https://archive-api.open-meteo.com/v1/archive"
    eia_url: str = "https://api.eia.gov/v2/petroleum/pri/gnd/data/"
    kroger_api_base: str = "https://api.kroger.com/v1"

    # Hosting: when set, the web page and API ask for this password (HTTP Basic, any user name).
    # Leave empty on your laptop. Set it on a public host so strangers can't post prices or use the Kroger key.
    app_password: str | None = None

    http_timeout: float = 60.0
    history_years: int = 10               # how far back the first backfill goes
    retrain_weekday: str = "sun"          # full retrain weekly; predictions refresh daily
    schedule_hour_utc: int = 14           # ~9-10am US Eastern, after BLS 8:30 ET releases
    timezone: str = "America/Chicago"     # whose calendar day a prediction or shelf price belongs to


settings = Settings()


def local_today() -> date:
    """Today's date where the shopper is. The evening run often starts after midnight UTC; dating its rows by the
    UTC clock would label tonight's prices as tomorrow's."""
    return datetime.now(ZoneInfo(settings.timezone)).date()
