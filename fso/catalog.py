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
# USDA AMS terminal (wholesale) markets, each rolled up to its census region. Added to REGIONS below.
# The three report slugs are the market's daily Fruit, Vegetables, and Onions and Potatoes reports
# (found with `fso ams-reports --search terminal`). Discontinued markets are kept for their history.
TERMINAL_MARKETS = {
    # code: (name, census region, (fruit, vegetables, onions & potatoes))
    "TM_ATLANTA": ("Atlanta terminal market", "S", ("2277", "2278", "2279")),
    "TM_BALTIMORE": ("Baltimore terminal market", "S", ("2281", "2282", "2283")),
    "TM_BOSTON": ("Boston terminal market", "NE", ("2285", "2286", "2287")),
    "TM_CHICAGO": ("Chicago terminal market", "MW", ("2290", "2291", "2292")),
    "TM_COLUMBIA": ("Columbia SC terminal market", "S", ("2294", "2295", "2296")),
    "TM_DALLAS": ("Dallas terminal market (ended 2022)", "S", ("2298", "2299", "2300")),
    "TM_DETROIT": ("Detroit terminal market", "MW", ("2302", "2303", "2304")),
    "TM_LOS_ANGELES": ("Los Angeles terminal market", "W", ("2306", "2307", "2308")),
    "TM_MIAMI": ("Miami terminal market", "S", ("2310", "2311", "2312")),
    "TM_NEW_YORK": ("New York terminal market", "NE", ("2314", "2315", "2316")),
    "TM_PHILADELPHIA": ("Philadelphia terminal market", "NE", ("2318", "2319", "2320")),
    "TM_SAN_FRANCISCO": ("San Francisco terminal market (ended 2025)", "W", ("2322", "2323", "2324")),
    "TM_SAINT_LOUIS": ("Saint Louis terminal market (ended 2017)", "MW", ("2326", "2327", "2328")),
    "TM_ASHEVILLE": ("Asheville NC terminal market", "S", ("3913", "3914", "3915")),
}
REGIONS += [(code, name, "metro", census) for code, (name, census, _) in TERMINAL_MARKETS.items()]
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
    # Terminal-market (wholesale) rows: which daily report holds the item (0 fruit, 1 vegetables, 2 onions and
    # potatoes) and which commodity/variety names count. Matched like `ams`; prices stay per shipping package.
    terminal_report: int | None = None
    terminal: tuple[AmsMatch, ...] = ()
    # BLS Producer Price Index for the item: what US growers were paid (national, monthly). Not set for
    # bananas, which are imported and have no PPI.
    ppi_series: str | None = None


# Only produce that every data source covers: a current BLS Average Price series (the model's target) and USDA AMS
# report 3324 advertised prices (its weekly signal). Checked December 2026: BLS has stopped Red Delicious apples
# (2017), sweet peppers (2020), Thompson grapes (2021), Anjou pears and cherries (2019), peaches and broccoli (2020),
# so they are left out even though AMS still lists them. Several items are current nationally but not in every
# region (`fso diagnose` lists each series); a regional check then falls back to the national price.
# Variety names below were read off the AMS National Retail Report (FVWRETAIL) of 2026-12-04.
COMMODITIES = [
    Commodity("bananas", "Bananas", "fruit", "lb", "711211", ams=(AmsMatch("BANANAS"),),
              terminal_report=0, terminal=(AmsMatch("BANANAS", ("N/A",)),),
              growing_regions=("guayaquil_ec", "san_pedro_sula_hn")),
    Commodity("oranges_navel", "Oranges, navel", "fruit", "lb", "711311",
              ams=(AmsMatch("ORANGES", ("NAVEL",)),), growing_regions=("fresno_ca",),
              ppi_series="WPU01110106", terminal_report=0, terminal=(AmsMatch("ORANGES", ("NAVEL",)),)),
    Commodity("lemons", "Lemons", "fruit", "lb", "711412", ams=(AmsMatch("LEMONS"),),
              growing_regions=("oxnard_ca",), ppi_series="WPU01110104", terminal_report=0, terminal=(AmsMatch("LEMONS"),)),
    # BLS prices all grapefruit (red and white) per lb; AMS lists them as varieties of one commodity.
    Commodity("grapefruit", "Grapefruit", "fruit", "lb", "711411", ams=(AmsMatch("GRAPEFRUIT"),),
              growing_regions=("fort_pierce_fl", "mcallen_tx"), ppi_series="WPU01110101", terminal_report=0, terminal=(AmsMatch("GRAPEFRUIT"),)),
    Commodity("strawberries", "Strawberries", "fruit", "12oz", "711415", ams=(AmsMatch("STRAWBERRIES"),),
              unit_lb=0.75, growing_regions=("salinas_ca", "oxnard_ca", "plant_city_fl"),
              ppi_series="WPU01110222", terminal_report=0, terminal=(AmsMatch("STRAWBERRIES"),)),
    # BLS "white potatoes" covers russet and round white; it excludes red, yellow and fingerling.
    Commodity("potatoes_white", "Potatoes, white", "vegetable", "lb", "712112",
              ams=(AmsMatch("POTATOES", ("RUSSET", "ROUND WHITE")),), growing_regions=("idaho_falls_id",),
              ppi_series="WPU011306", terminal_report=2, terminal=(AmsMatch("POTATOES", ("RUSSET", "ROUND WHITE")),)),
    Commodity("lettuce_iceberg", "Lettuce, iceberg", "vegetable", "lb", "712211",
              ams=(AmsMatch("LETTUCE", ("ICEBERG",)), AmsMatch("LETTUCE, ICEBERG")),
              growing_regions=("salinas_ca", "yuma_az"), ppi_series="WPU01130215", terminal_report=1, terminal=(AmsMatch("LETTUCE, ICEBERG"),)),
    # Whole heads only. Romaine hearts are a different product (dearer per lb) and come in count packs.
    Commodity("lettuce_romaine", "Lettuce, romaine", "vegetable", "lb", "FL2101",
              ams=(AmsMatch("LETTUCE", ("ROMAINE",)), AmsMatch("LETTUCE, ROMAINE", ("",))),
              growing_regions=("salinas_ca", "yuma_az"),
              ppi_series="WPU01130215", terminal_report=1, terminal=(AmsMatch("LETTUCE, ROMAINE", ("N/A",)),)),
    # Field-grown slicing tomatoes; AMS calls these "vine ripes" (greenhouse and cluster types excluded).
    Commodity("tomatoes_field", "Tomatoes, field grown", "vegetable", "lb", "712311",
              ams=(AmsMatch("TOMATOES", ("VINE RIPES",)),), growing_regions=("immokalee_fl", "culiacan_mx"),
              # wholesale: field-grown round tomatoes, picked green or vine ripe (greenhouse rows are dropped)
              ppi_series="WPU01130217", terminal_report=1, terminal=(AmsMatch("TOMATOES", ("VINE RIPES", "MATURE GREENS")),)),
]
COMMODITY_BY_SLUG = {c.slug: c for c in COMMODITIES}

# Producing areas whose weather moves supply. (lat, lon)
WEATHER_LOCATIONS = {
    "salinas_ca": (36.68, -121.66),
    "yuma_az": (32.69, -114.63),
    "oxnard_ca": (34.20, -119.18),
    "fresno_ca": (36.74, -119.79),
    "idaho_falls_id": (43.49, -112.04),
    "immokalee_fl": (26.42, -81.42),
    "plant_city_fl": (28.02, -82.12),
    "fort_pierce_fl": (27.45, -80.33),     # Indian River citrus district
    "mcallen_tx": (26.20, -98.23),         # Rio Grande Valley citrus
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
# and add them here as (slug, price_type). Terminal markets have their own ingester (TERMINAL_MARKETS above).
AMS_REPORTS = [("3324", "retail_advertised")]

# Kroger shelf prices (fso.ingest.kroger): the stores nearest each ZIP code are sampled every day. Kroger's banners
# cover the South, Midwest and West; it has almost no stores in the Northeast, so that region gets no shelf check.
KROGER_ZIPS = {
    "W": ["90012", "92101", "80202", "85004", "97201", "98101", "84101", "89101"],
    "MW": ["45202", "43215", "46204", "60601", "53202", "67202", "48226", "63101"],
    "S": ["30303", "77002", "75201", "37203", "40202", "28202", "23219", "38103"],
}
KROGER_STORES_PER_ZIP = 2
STATE_REGION = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "NE"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "MW"),
    **dict.fromkeys(["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA",
                     "OK", "TX"], "S"),
    **dict.fromkeys(["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "W"),
}


@dataclass(frozen=True)
class KrogerMatch:
    """How to find an item in Kroger's product search: the search term, a pattern the description must match,
    and one it must not (organic, other varieties, processed products). Only prices that convert exactly to the
    item's BLS unit are kept: sold by the pound, or a package with its weight on it. Items sold only by the each
    (iceberg and romaine heads) can't be converted, so lettuce is not collected. When an item is not sold loose,
    the package closest to `pack_lb` pounds is used (the common size, so the price is comparable between stores)."""
    term: str
    include: str
    exclude: str
    pack_lb: float = 1.0


_NOT_FRESH = (r"organic|smoothie|dried|freeze|chips|juice|trail|protein|tray|salad|shredded|chopped|cup|snack|bread"
              r"|no sugar|greenhouse|hothouse")
KROGER_MATCH = {
    "bananas": KrogerMatch("bananas", r"\bbananas?\b", _NOT_FRESH + r"|plantain|burro|manzano|red banana|baby|pepper|leaves"),
    "oranges_navel": KrogerMatch("navel oranges", r"\bnavel", _NOT_FRESH + r"|cara|heirloom|blood|red navel|sugar gem",
                                 pack_lb=4),
    "lemons": KrogerMatch("lemons", r"\blemons?\b", _NOT_FRESH + r"|meyer", pack_lb=2),
    "grapefruit": KrogerMatch("grapefruit", r"grapefruit", _NOT_FRESH + r"|pummelo|sections", pack_lb=5),
    "strawberries": KrogerMatch("strawberries", r"strawberr",
                                _NOT_FRESH + r"|chocolate|yogurt|banana|sweetest batch|dreamberry|jam"),
    "potatoes_white": KrogerMatch("russet potatoes", r"russet|white potato",
                                  _NOT_FRESH + r"|microwave|seasoned|mashed|fries|tots|wrapped|sweet", pack_lb=5),
    "tomatoes_field": KrogerMatch("tomatoes", r"\bred tomato|vine ripe tomato|beefsteak",
                                  _NOT_FRESH + r"|on the vine|campari|cherry|grape|roma"),
}

# ---- Supply-side sources (fso.ingest.supply, fso.ingest.macro) -----------------------------------------------
# USDA field-office shipping-point price reports (what packers and importers charge, F.O.B.) that quote at least
# one of our items: office -> report slugs (fruit; vegetables; onions and potatoes; imports). Found with
# `fso ams-reports --search "shipping point"`. Discontinued reports are kept for their history.
SHIPPING_POINT_REPORTS = {
    "fresno": ("2390", "2391"),            # California citrus, strawberries, Salinas/San Joaquin lettuce
    "phoenix": ("2402", "2403"),           # Arizona/Imperial lettuce, Mexican crossings (lemons, tomatoes)
    "orlando": ("2399", "2400", "2401"),   # Florida citrus, strawberries, tomatoes; Florida fruit imports
    "miami": ("2395", "2396"),             # imports through Florida ports (bananas, citrus)
    "idaho_falls": ("2393",),              # Idaho / Washington potatoes
    "benton_harbor": ("2388",),            # Midwest potatoes
    "raleigh": ("2405", "2406"),           # Carolina tomatoes, potatoes
    "thomasville": ("2410", "2411"),       # Georgia / Florida vegetables
    "columbia": ("2389",),
    "onley": ("2397", "2398"),             # Virginia Eastern Shore tomatoes and potatoes
}
# Daily shipment volumes. Imports come from the national report (WA_FV170, every port of entry); domestic
# shipments from each field office's report, which covers its own growing districts. Taking imports from one and
# domestic rows from the others means no load is counted twice.
MOVEMENT_IMPORT_REPORT = "3283"
MOVEMENT_DOMESTIC_REPORTS = ("2899", "3127", "3119", "3105", "2925", "3123", "3031", "2768", "3165", "2793",
                             "2717", "2762", "3332", "3170", "3125")
TRUCK_RATE_REPORT = "2375"     # FVWTRK: national weekly truck rates by district and destination city

# Which rows of the supply reports describe each item. Broader than the terminal matchers: shipping-point and
# movement reports often give no variety, or name field tomatoes by shape ("ROUND TYPE").
SUPPLY_MATCH = {
    "bananas": (AmsMatch("BANANAS", ("",)),),          # plain bananas; not manzano, burro, red, baby
    "oranges_navel": (AmsMatch("ORANGES", ("NAVEL", "")),),
    "lemons": (AmsMatch("LEMONS"),),
    "grapefruit": (AmsMatch("GRAPEFRUIT"),),
    "strawberries": (AmsMatch("STRAWBERRIES"),),
    "potatoes_white": (AmsMatch("POTATOES", ("RUSSET", "ROUND WHITE", "")),),
    "lettuce_iceberg": (AmsMatch("LETTUCE, ICEBERG"),),
    "lettuce_romaine": (AmsMatch("LETTUCE, ROMAINE", ("",)),),   # whole heads (hearts are a variety)
    "tomatoes_field": (AmsMatch("TOMATOES", ("VINE RIPES", "MATURE GREENS", "ROUND TYPE", "ROUND", "")),),
}

# U.S. Drought Monitor: the main growing states of each item (bananas are imported). State FIPS codes are what
# the Drought Monitor API takes.
DROUGHT_STATES = {
    "oranges_navel": ("CA",),
    "lemons": ("CA", "AZ"),
    "grapefruit": ("FL", "TX", "CA"),
    "strawberries": ("CA", "FL"),
    "potatoes_white": ("ID", "WA"),
    "lettuce_iceberg": ("CA", "AZ"),
    "lettuce_romaine": ("CA", "AZ"),
    "tomatoes_field": ("FL", "CA"),
}
STATE_FIPS = {"AZ": "04", "CA": "06", "FL": "12", "ID": "16", "TX": "48", "WA": "53"}
