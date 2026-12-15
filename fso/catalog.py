"""Static reference data: regions, commodities, and how external series map onto them.

Edit this file to add commodities or sources; `fso init-db` re-syncs it into Postgres.
"""
from dataclasses import dataclass, field

# (code, name, level, parent)
REGIONS = [
    ("US", "United States (national)", "national", None),
    ("NE", "Northeast", "census_region", "US"),
    ("MW", "Midwest", "census_region", "US"),
    ("S", "South", "census_region", "US"),
    ("W", "West", "census_region", "US"),
    # USDA AMS retail report regions, rolled up to the closest census region.
    ("AMS_NORTHEAST", "AMS Northeast", "ams_region", "NE"),
    ("AMS_SOUTHEAST", "AMS Southeast", "ams_region", "S"),
    ("AMS_MIDWEST", "AMS Midwest", "ams_region", "MW"),
    ("AMS_SOUTH_CENTRAL", "AMS South Central", "ams_region", "S"),
    ("AMS_SOUTHWEST", "AMS Southwest", "ams_region", "W"),
    ("AMS_NORTHWEST", "AMS Northwest", "ams_region", "W"),
]
PREDICTION_REGIONS = ["US", "NE", "MW", "S", "W"]

# BLS area codes for Average Price (AP) and CPI series.
BLS_AREAS = {"US": "0000", "NE": "0100", "MW": "0200", "S": "0300", "W": "0400"}

AMS_REGION_NAMES = {
    "NATIONAL": "US",
    "NORTHEAST U.S.": "AMS_NORTHEAST", "NORTHEAST": "AMS_NORTHEAST",
    "SOUTHEAST U.S.": "AMS_SOUTHEAST", "SOUTHEAST": "AMS_SOUTHEAST",
    "MIDWEST U.S.": "AMS_MIDWEST", "MIDWEST": "AMS_MIDWEST",
    "SOUTH CENTRAL U.S.": "AMS_SOUTH_CENTRAL", "SOUTH CENTRAL": "AMS_SOUTH_CENTRAL",
    "SOUTHWEST U.S.": "AMS_SOUTHWEST", "SOUTHWEST": "AMS_SOUTHWEST",
    "NORTHWEST U.S.": "AMS_NORTHWEST", "NORTHWEST": "AMS_NORTHWEST",
}


@dataclass(frozen=True)
class Commodity:
    slug: str
    name: str
    category: str
    unit: str
    bls_item: str | None = None           # BLS AP item code, e.g. '711211' (bananas, per lb)
    bls_factor: float = 1.0               # multiply BLS price to get price per `unit`
    ams_names: tuple[str, ...] = ()       # commodity names as they appear in AMS reports (upper case)
    ams_units: tuple[str, ...] = ()       # AMS unit strings accepted for this commodity
    growing_regions: tuple[str, ...] = field(default=())  # keys of WEATHER_LOCATIONS


COMMODITIES = [
    Commodity("bananas", "Bananas", "fruit", "lb", "711211", ams_names=("BANANAS",),
              ams_units=("PER POUND", "LB"), growing_regions=("guayaquil_ec", "san_pedro_sula_hn")),
    Commodity("oranges_navel", "Oranges, navel", "fruit", "lb", "711311", ams_names=("ORANGES",),
              ams_units=("PER POUND", "LB"), growing_regions=("fresno_ca",)),
    Commodity("apples_red_delicious", "Apples, Red Delicious", "fruit", "lb", "711111",
              ams_names=("APPLES",), ams_units=("PER POUND", "LB"), growing_regions=("wenatchee_wa",)),
    Commodity("lemons", "Lemons", "fruit", "lb", "711412", ams_names=("LEMONS",),
              ams_units=("PER POUND", "LB"), growing_regions=("oxnard_ca",)),
    Commodity("grapes_thompson", "Grapes, Thompson seedless", "fruit", "lb", "711417",
              ams_names=("GRAPES",), ams_units=("PER POUND", "LB"), growing_regions=("fresno_ca",)),
    Commodity("strawberries", "Strawberries", "fruit", "12oz", "711415", ams_names=("STRAWBERRIES",),
              ams_units=("12 OZ", "12 OZ CONTAINER"), growing_regions=("salinas_ca", "oxnard_ca", "plant_city_fl")),
    Commodity("potatoes_white", "Potatoes, white", "vegetable", "lb", "712112", ams_names=("POTATOES",),
              ams_units=("PER POUND", "LB"), growing_regions=("idaho_falls_id",)),
    Commodity("lettuce_iceberg", "Lettuce, iceberg", "vegetable", "lb", "712211",
              ams_names=("LETTUCE, ICEBERG", "LETTUCE ICEBERG"), ams_units=("PER POUND", "LB"),
              growing_regions=("salinas_ca", "yuma_az")),
    Commodity("tomatoes_field", "Tomatoes, field grown", "vegetable", "lb", "712311",
              ams_names=("TOMATOES",), ams_units=("PER POUND", "LB"),
              growing_regions=("immokalee_fl", "culiacan_mx")),
    Commodity("peppers_sweet", "Peppers, sweet", "vegetable", "lb", "712406",
              ams_names=("PEPPERS, BELL", "PEPPERS BELL"), ams_units=("PER POUND", "LB"),
              growing_regions=("immokalee_fl", "culiacan_mx")),
]
COMMODITY_BY_SLUG = {c.slug: c for c in COMMODITIES}

# Producing areas whose weather moves supply. (lat, lon)
WEATHER_LOCATIONS = {
    "salinas_ca": (36.68, -121.66),
    "yuma_az": (32.69, -114.63),
    "oxnard_ca": (34.20, -119.18),
    "fresno_ca": (36.74, -119.79),
    "wenatchee_wa": (47.42, -120.31),
    "idaho_falls_id": (43.49, -112.04),
    "immokalee_fl": (26.42, -81.42),
    "plant_city_fl": (28.02, -82.12),
    "culiacan_mx": (24.81, -107.39),
    "guayaquil_ec": (-2.19, -79.89),
    "san_pedro_sula_hn": (15.50, -88.03),
}

# BLS CPI series (not seasonally adjusted). {region} is the 4-char BLS area code.
CPI_SERIES = {
    "CPI_FV": "CUUR{area}SAF113",      # Fruits and vegetables
    "CPI_FOOD_HOME": "CUUR{area}SAF11",  # Food at home
}

# EIA weekly retail diesel (all types), $/gal. National + PADD regions approximate census regions.
EIA_DIESEL_SERIES = {
    "US": "EMD_EPD2D_PTE_NUS_DPG",
    "NE": "EMD_EPD2D_PTE_R10_DPG",
    "MW": "EMD_EPD2D_PTE_R20_DPG",
    "S": "EMD_EPD2D_PTE_R30_DPG",
    "W": "EMD_EPD2D_PTE_R50_DPG",
}

# AMS report slugs to ingest. 3324 = National Retail Report - Specialty Crops (weekly advertised prices).
# Terminal-market (wholesale) reports are per city; find slugs with `fso ams-reports --search terminal`
# and add them here as (slug, price_type).
AMS_REPORTS = [("3324", "retail_advertised")]
