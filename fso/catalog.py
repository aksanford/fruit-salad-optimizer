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
    "SOUTH CENTRAL U.S.": "AMS_SOUTH_CENTRAL", "SOUTH CENTRAL": "AMS_SOUTH_CENTRAL", "SOUTHCENTRAL": "AMS_SOUTH_CENTRAL",
    "SOUTHCENTRAL U.S.": "AMS_SOUTH_CENTRAL",
    "SOUTHWEST U.S.": "AMS_SOUTHWEST", "SOUTHWEST": "AMS_SOUTHWEST",
    "NORTHWEST U.S.": "AMS_NORTHWEST", "NORTHWEST": "AMS_NORTHWEST",
}


@dataclass(frozen=True)
class AmsMatch:
    """Which rows of an AMS report describe this commodity.

    `commodity` is compared exactly (upper case) with the report's commodity name. `varieties` lists the
    accepted variety names (upper case, exact); empty means "the row has no variety" or any variety is fine
    for that commodity (bananas). Units are not listed here: `fso.ingest.ams.parse_pack` turns any weight-based
    pack ("per lb", "3 lb bag", "16 oz package") into a price per pound, and keeps "each" as its own pack.
    """
    commodity: str
    varieties: tuple[str, ...] = ()


@dataclass(frozen=True)
class Commodity:
    slug: str
    name: str
    category: str
    unit: str
    bls_item: str | None = None           # BLS AP item code, e.g. '711211' (bananas, per lb)
    bls_factor: float = 1.0               # multiply BLS price to get price per `unit`
    ams: tuple[AmsMatch, ...] = ()        # how to find this commodity in AMS reports
    unit_lb: float = 1.0                  # pounds in one `unit` (12oz -> 0.75), to convert AMS per-lb prices
    growing_regions: tuple[str, ...] = field(default=())  # keys of WEATHER_LOCATIONS


# Variety names below were read off the AMS National Retail Report (FVWRETAIL) of 2026-12-04.
# BLS discontinued some Average Price series (e.g. Red Delicious apples after 2017, sweet peppers after 2020,
# most regional strawberry series after 2020). `fso diagnose` lists which series are current; commodities
# with no current BLS series get no prediction rather than one anchored on a years-old price.
COMMODITIES = [
    Commodity("bananas", "Bananas", "fruit", "lb", "711211", ams=(AmsMatch("BANANAS"),),
              growing_regions=("guayaquil_ec", "san_pedro_sula_hn")),
    Commodity("oranges_navel", "Oranges, navel", "fruit", "lb", "711311",
              ams=(AmsMatch("ORANGES", ("NAVEL",)),), growing_regions=("fresno_ca",)),
    Commodity("apples_red_delicious", "Apples, Red Delicious", "fruit", "lb", "711111",
              ams=(AmsMatch("APPLES", ("RED DELICIOUS",)),), growing_regions=("wenatchee_wa",)),
    Commodity("lemons", "Lemons", "fruit", "lb", "711412", ams=(AmsMatch("LEMONS"),),
              growing_regions=("oxnard_ca",)),
    # BLS "Thompson seedless" = green/white seedless table grapes.
    Commodity("grapes_thompson", "Grapes, Thompson seedless", "fruit", "lb", "711417",
              ams=(AmsMatch("GRAPES", ("WHITE SEEDLESS TYPE", "WHITE SEEDLESS", "GREEN SEEDLESS")),),
              growing_regions=("fresno_ca",)),
    Commodity("strawberries", "Strawberries", "fruit", "12oz", "711415", ams=(AmsMatch("STRAWBERRIES"),),
              unit_lb=0.75, growing_regions=("salinas_ca", "oxnard_ca", "plant_city_fl")),
    # BLS "white potatoes" covers russet and round white; it excludes red, yellow and fingerling.
    Commodity("potatoes_white", "Potatoes, white", "vegetable", "lb", "712112",
              ams=(AmsMatch("POTATOES", ("RUSSET", "ROUND WHITE")),), growing_regions=("idaho_falls_id",)),
    Commodity("lettuce_iceberg", "Lettuce, iceberg", "vegetable", "lb", "712211",
              ams=(AmsMatch("LETTUCE", ("ICEBERG",)), AmsMatch("LETTUCE, ICEBERG")),
              growing_regions=("salinas_ca", "yuma_az")),
    # Field-grown slicing tomatoes; AMS calls these "vine ripes" (greenhouse and cluster types excluded).
    Commodity("tomatoes_field", "Tomatoes, field grown", "vegetable", "lb", "712311",
              ams=(AmsMatch("TOMATOES", ("VINE RIPES",)),), growing_regions=("immokalee_fl", "culiacan_mx")),
    Commodity("peppers_sweet", "Peppers, sweet", "vegetable", "lb", "712406",
              ams=(AmsMatch("PEPPERS (BELL TYPE)", ("GREEN",)), AmsMatch("PEPPERS, BELL", ("GREEN",))),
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
