"""Extract evidence-backed feature candidates from the v2 page text."""

import re


def pattern(expression):
    return re.compile(expression, re.IGNORECASE)


COVER = pattern(
    r"духов(?:ой|ые) шкаф\w*|микроволнов\w+ печь|кофемашин\w*|мультиварк\w*|"
    r"стиральн\w+ машин\w*|посудомоечн\w+ машин\w*|варочн\w+ панел\w*|"
    r"робот[ -]пылесос\w*|пылесос\w*|увлажнител\w*|кондиционер\w*|"
    r"газов\w+ кот[её]л|холодильник\w*|утюг\w*|блендер\w*|мясорубк\w*|"
    r"аэрогрил\w*|хлебопеч\w*|рисоварк\w*|тостер\w*|подогревательн\w+ ящик\w*|"
    r"\b(?:coffee machine|espresso machine|dishwasher|washing machine|refrigerator|"
    r"(?:robot )?vacuum cleaner|air fryer|rice cooker|breadmaker|bread maker|"
    r"(?:microwave )?oven|hand blender|steam iron|warming drawer|food processor|"
    r"(?:gas )?boiler|heat pump|toaster|cooktop|humidifier|air conditioner|3d printer)\b"
)
PURPOSE = pattern(
    r"^(?:[•*]\s*)?(?:данн\w+ )?(?:прибор|устройство|машина) предназначен\w* (?:только )?для\s+\S"
    r"|^(?:this|the) (?:appliance|device|machine|product) is (?:only )?(?:designed|intended) "
    r"(?:only )?(?:for|to)\s+\S"
)
LEADER = re.compile(r"\.{3,}|…{2,}|·{3,}")
DECORATION = re.compile(r"^[\s\-–•*]+|[\u2060\u200b\ufeff]")
ITEM = re.compile(r"^\d{1,2}[.)]\s+(.+)$")
TOC_LINE = re.compile(r"(?:\.{3,}|…{2,}|·{3,})\s*\d+\s*$")
LABEL = re.compile(r"\s*[:：]\s*|\s*(?:\.{3,}|…{2,}|·{3,})\s*")
UNIT = pattern(
    r"\d(?:[\d.,–−×x\s-])*\s*(?:°\s*[cfсф]|м(?:л|м|³)|к(?:вт|г)|вт|гц|в|л|бар|"
    r"kwh|kw|hz|w|v|kg|lbs?|l|ml|mm|cm|m³|bar|psi|rpm|qt|db|дб)\b"
)
SPEC_LABEL = pattern(
    r"(?:[\w/-]+\s+){0,2}(?:мощность|напряжение|частота|[оё]бъ[её]м|ёмкость|емкость|"
    r"вместимость|габариты|габаритные размеры|размеры|масса|вес|давление|загрузка|"
    r"уровень шума|производительность|power|voltage|frequency|capacity|size|dimensions|"
    r"weight|pressure|load|noise level)(?:\s+[\w()×/-]+){0,6}"
)
SPEC_HEADING = pattern(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:технические (?:данные|характеристики)|"
    r"technical (?:data|specifications)|(?:product )?specifications)\s*[:：]?$"
)
SPEC_EXCLUDE = pattern(r"\b(?:рекомендованн\w*|recommended|when|if|for test)\b")
PRODUCTION = pattern(
    r"(?:год (?:выпуска|изготовления|производства)|период производства|"
    r"(?:production|manufacturing) (?:year|period)|year of manufacture)\s*[:：]?\s*"
    r"(?:19|20)\d{2}(?:\s*[-–]\s*(?:19|20)\d{2})?\b"
)
PANEL = pattern(
    r"панел[ьи] управлени[яе] с дисплеем|сенсорн\w+ панел[ьи] управлени[яе]|"
    r"(?:touchscreen|touch screen|touch control) (?:display|panel)|(?:led|lcd) display|"
    r"(?:светодиодн\w+|жидкокристаллическ\w+|сенсорн\w+) диспле[йя]"
)

# The matched words stay in their original language. Keys group evidence within a profile.
FEATURE_RULES = {
    "Кофемашина": (
        (
            "function",
            "milk_drinks",
            r"приготовление (?:молочн\w+ напитков|напитков с молоком)|milk[- ]based (?:drinks|beverages)",
        ),
        (
            "function",
            "pre_ground_coffee",
            r"приготовление кофе из .*молотого кофе|making coffee (?:using|with) pre-ground coffee",
        ),
        (
            "function",
            "grind_adjustment",
            r"регулировка (?:степени помола|кофемолки)|adjusting the (?:coffee mill|grinder)",
        ),
        ("function", "descaling", r"удаление накипи|descaling"),
        (
            "component",
            "removable_brew_unit",
            r"(?:выдвижной|с[ъь][её]мный) заварочный (?:узел|блок)|removable (?:brewing unit|infuser|brew group)",
        ),
        (
            "component",
            "milk_carafe",
            r"описание (?:кувшина|контейнера) для молока|description of the milk (?:container|carafe)",
        ),
        (
            "component",
            "grounds_container",
            r"контейнер для (?:кофейной )?гущи|coffee grounds container",
        ),
        ("component", "water_filter", r"фильтр смягчения воды|water softener filter"),
        (
            "program_or_mode",
            "espresso",
            r"\b(?:espresso|эспрессо)\b(?!\s+(?:lungo|лунго))",
        ),
        (
            "program_or_mode",
            "cappuccino",
            r"\b(?:cappuccino|капучино)\b(?!\s*\+|\s+mix)",
        ),
        ("program_or_mode", "cappuccino_mix", r"\bcappuccino\s*mix\b"),
        (
            "program_or_mode",
            "latte_macchiato",
            r"\b(?:latte macchiato|латте макиато)\b",
        ),
        ("program_or_mode", "cold_brew", r"\bcold brew\b"),
        ("program_or_mode", "flat_white", r"\b(?:flat white|фл[эе]т уайт)\b"),
    ),
    "Встраиваемый духовой шкаф": (
        (
            "program_or_mode",
            "convection",
            r"гриль с конвекцией|\bконвекция\b|[34]D\s+hot air\b",
        ),
        ("program_or_mode", "gentle_hot_air", r"\bhot air gentle\b"),
        ("program_or_mode", "convection_grill", r"\bhot air grilling\b"),
        ("program_or_mode", "pizza", r"\bpizza setting\b|режим пиццы|режим для пиццы"),
        ("function", "rapid_heating", r"быстрый нагрев|rapid heating"),
        (
            "program_or_mode",
            "top_bottom_heat",
            r"верхний\s*/\s*нижний жар|верхний и нижний нагрев|top/bottom heating",
        ),
        (
            "program_or_mode",
            "grill",
            r"гриль (?:малой|большой) площади|full-surface grill|grill, (?:large|small) area",
        ),
        (
            "function",
            "pyrolysis",
            r"пиролитическ\w+ (?:очистк\w+|самоочистк\w+)|pyrolytic (?:self-)?cleaning",
        ),
        (
            "function",
            "catalytic_cleaning",
            r"каталитическ\w+ (?:очистк\w+|самоочистк\w+)|catalytic (?:self-)?cleaning",
        ),
        ("function", "ecoclean", r"программа ecoclean|ecoclean direct"),
        (
            "function",
            "microwave",
            r"режим (?:микроволн|свч)|микроволнов\w+ мощност\w*|microwave power(?: settings)?",
        ),
        (
            "component",
            "telescopic_rails",
            r"телескопическ\w+ направляющ\w+|telescopic (?:rails|runners|shelves)",
        ),
    ),
    "Стиральная машина": (
        (
            "program_or_mode",
            "steam",
            r"антиаллергенн\w+ с паром|паровая программа|steam programme|steam refresh",
        ),
        ("function", "delay_start", r"отсрочка пуска|отсрочка старта|delay start"),
        ("function", "extra_rinse", r"дополнительное полоскание|extra rinse"),
    ),
    "Робот-пылесос": (
        (
            "function",
            "wet_cleaning",
            r"влажная уборка|wet mopping|vacuuming and mopping",
        ),
        (
            "function",
            "self_emptying",
            r"автоматическ\w+ (?:выгрузка|опорожнение)|auto[- ]empty(?:ing)?",
        ),
        ("component", "water_tank", r"резервуар для воды|water tank"),
        ("component", "dock", r"зарядная станция|док-станция|charging dock"),
    ),
    "Мультиварка": (
        (
            "function",
            "keep_warm",
            r"поддержание температуры готовых блюд|\bавтоподогрев\b",
        ),
        ("function", "delay_start", r"отсрочка (?:пуска|старта)|отложенный старт"),
        ("function", "masterchef_lite", r"мастершеф лайт"),
        (
            "component",
            "removable_steam_valve",
            r"с[ъь][её]мный паровой клапан|removable steam valve",
        ),
    ),
    "Комбинированная СВЧ-печь": (
        (
            "program_or_mode",
            "convection",
            r"convection bake|convection cooking|режим конвекции",
        ),
        ("program_or_mode", "broil", r"\bbroil\b|режим гриля"),
        ("function", "sensor_cook", r"sensor cook(?:ing)?|auto cook \(sensor\)"),
    ),
    "Аэрогриль": (
        ("program_or_mode", "air_fry", r"\bair fry\b|аэрофритюр"),
        ("program_or_mode", "dehydrate", r"\bdehydrate\b|дегидратация"),
        ("program_or_mode", "reheat", r"\breheat\b|разогрев"),
        ("component", "viewing_window", r"viewing window|смотровое окно"),
    ),
    "Газовый котел / Водонагреватель": (
        (
            "program_or_mode",
            "central_heating",
            r"central heating (?:mode|operation)|режим отопления",
        ),
        (
            "program_or_mode",
            "domestic_hot_water",
            r"domestic hot water (?:mode|operation)|режим гвс",
        ),
        (
            "function",
            "frost_protection",
            r"frost protection (?:mode|function)|защита от замерзания",
        ),
    ),
    "Холодильник": (
        (
            "function",
            "rapid_freeze",
            r"power freeze|super freezing|быстрое замораживание",
        ),
        ("component", "ice_maker", r"\bice[ -]?maker\b|льдогенератор"),
    ),
    "Увлажнитель (ультразвуковой)": (
        ("function", "warm_mist", r"warm mist|т[её]плый пар"),
        (
            "function",
            "humidity_setting",
            r"установка (?:уровня )?влажности|humidity setting",
        ),
        ("function", "wifi", r"настройка подключения wi[- ]?fi|wi[- ]?fi setup"),
        (
            "component",
            "remote_control",
            r"пульт дистанционного управления|remote control",
        ),
    ),
}
RULES = {
    category: tuple((kind, key, pattern(expr)) for kind, key, expr in rules)
    for category, rules in FEATURE_RULES.items()
}
CAUTION_OR_SCOPE = pattern(
    r"\b(?:дополнительно|опционально|на некоторых моделях|в зависимости от модели|"
    r"не поддержива\w*|отсутству\w*|не предусмотрен\w*|запрещ\w*|cannot|"
    r"on (?:some|selected) models|depending on the model|optional|not supported|"
    r"not available|not equipped)\b|\*"
)


def evidence(page, diagnostics, quote, term):
    return {
        "source": "corpus_v2_page_text",
        "page_id": page["page_id"],
        "page_num": page["page_num"],
        "text_source": diagnostics["text_source"],
        "page_language": diagnostics["language"],
        "quote": quote,
        "matched_text": term,
        "status": "automatic_candidate",
    }


def add_feature(best, kind, key, item, priority):
    current = best.get((kind, key))
    if current is None or priority < current[0]:
        best[kind, key] = (priority, item)


def extract_line_features(page, diagnostics, category, best):
    """Prefer explicit cover labels, specifications, and short lists or headings."""
    program_list = False
    spec_block = 0
    previous_item = 0
    for raw in page["text"].splitlines():
        quote = raw.strip()
        if not quote:
            continue
        line = DECORATION.sub("", quote)
        if TOC_LINE.search(line):
            continue
        if SPEC_HEADING.fullmatch(line):
            spec_block = 25
        else:
            spec_block = max(0, spec_block - 1)

        def record(kind, key, term, priority, quote=quote):
            add_feature(
                best, kind, key, evidence(page, diagnostics, quote, term), priority
            )

        if line.casefold() in {"программы", "programmes", "programs"}:
            program_list = True
            previous_item = 0
            continue
        item = ITEM.fullmatch(line)
        if (
            program_list
            and item
            and int(line.split(maxsplit=1)[0][:-1]) == previous_item + 1
        ):
            term = item[1].strip()
            if len(term.split()) <= 5 and not CAUTION_OR_SCOPE.search(term):
                record("program_or_mode", term.casefold(), term, 0)
                previous_item += 1
                continue
        program_list = False

        if len(line) > 245:
            continue
        if match := PURPOSE.search(line):
            record("purpose", "explicit_use", match[0], 0)
        if (
            page["page_num"] <= 3
            and len(line) <= 105
            and not LEADER.search(line)
            and (match := COVER.search(line))
            and (page["page_num"] == 1 or match.start() <= 8)
        ):
            record("purpose", "cover_device_type", match[0], 1)
        if match := PRODUCTION.fullmatch(line):
            record("production_period", "production_period", match[0], 0)
        spec = LABEL.split(line, maxsplit=1)
        if (
            len(spec) == 2
            and (spec_block or LEADER.search(line) or len(spec[0].split()) <= 3)
            and SPEC_LABEL.fullmatch(spec[0])
            and not SPEC_EXCLUDE.search(spec[0])
            and UNIT.search(spec[1])
        ):
            record(
                "technical_specification",
                spec[0].casefold(),
                spec[0],
                0 if spec_block else 1,
            )

        if len(line) > 130 or CAUTION_OR_SCOPE.search(line) or LEADER.search(line):
            continue
        if match := PANEL.search(line):
            record("control_panel", match[0].casefold(), match[0], len(line))
        for kind, key, expression in RULES.get(category, ()):
            if match := expression.search(line):
                if kind == "program_or_mode" and len(line) - len(match[0]) > 18:
                    continue
                record(kind, key, match[0], len(line) - len(match[0]))


LIMITS = {
    "purpose": 2,
    "technical_specification": 10,
    "program_or_mode": 18,
    "control_panel": 4,
}


def extract_features(pages, diagnostics, category):
    best = {}
    for page in pages:
        diag = diagnostics[page["page_id"]]
        if not diag["indexable_after"] or diag["severe_after"]:
            continue
        if diag["language"] not in {"ru", "en", "mixed", "unknown"}:
            continue
        extract_line_features(page, diag, category, best)

    by_kind = {}
    for (kind, key), (_, item) in best.items():
        by_kind.setdefault(kind, []).append({"key": key, **item})
    return {kind: items[: LIMITS.get(kind, 8)] for kind, items in by_kind.items()}
