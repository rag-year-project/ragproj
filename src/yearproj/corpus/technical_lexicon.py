"""Build a corpus-attested Russian–English glossary without reading evaluation data."""

import re
import unicodedata
from collections import defaultdict

BOILER = ("Газовый котел / Водонагреватель", "Газовый котел (Схемы узлов)")
DISHWASHER = ("Посудомоечная машина",)
HOB = ("Варочная панель", "Варочная панель / Плита")
FRIDGE = ("Холодильник",)
COFFEE = ("Кофемашина",)
PRINTER = ("3D-принтер",)
MULTICOOKER = ("Мультиварка", "Мультиварка-скороварка")
IRON = ("Утюг / Парогенератор", "Паровой утюг")
WASHER = ("Стиральная машина",)
MICROWAVE = ("Микроволновая печь", "Комбинированная СВЧ-печь")
PROCESSOR = ("Кухонный комбайн", "Кухонная машина", "Погружной блендер")
FRYER = ("Аэрогриль",)
OVEN = ("Встраиваемый духовой шкаф",)
ROBOT = ("Робот-пылесос",)
VACUUM = ROBOT + ("Вертикальный пылесос",)
AC = (
    "Кондиционер (сплит-система)",
    "Кондиционер (мобильный)",
    "Тепловой насос / Климат-система",
)
HEATER = ("Обогреватель (инфракрасный)", "Обогреватель (конвектор)")
HUMIDIFIER = ("Увлажнитель (ультразвуковой)",)
GRINDER = ("Мясорубка",)
BREAD = ("Хлебопечка",)
RICE = ("Рисоварка",)
TOASTER = ("Тостер",)
WARMING = ("Подогревательный ящик",)

# The first form is canonical. Remaining forms can be alternatives or inflections.
# A form must be attested within the category before it can trigger expansion.
# An unattested equivalent is a human-authored lexical proposal with review pending.
SPECS = (
    (
        "descaling",
        COFFEE + IRON + HUMIDIFIER,
        "maintenance",
        ("удаление накипи", "очистка от накипи", "декальцинация", "удаления накипи"),
        ("descaling", "scale removal", "descale"),
    ),
    (
        "brew_unit",
        COFFEE,
        "component",
        (
            "заварочный узел",
            "заварочный блок",
            "заварочный механизм",
            "заварочного узла",
        ),
        ("brewing unit", "brew unit", "brew group", "infuser"),
    ),
    (
        "removable_brew_unit",
        COFFEE,
        "component",
        (
            "съёмный заварочный блок",
            "съёмный заварочный узел",
        ),
        ("removable brewing unit", "removable infuser", "removable brew group"),
    ),
    (
        "coffee_drip_tray",
        COFFEE,
        "component",
        (
            "поддон для капель",
            "каплесборник",
            "поддон для сбора капель",
            "поддона для капель",
        ),
        ("drip tray",),
    ),
    (
        "coffee_grounds_container",
        COFFEE,
        "component",
        (
            "контейнер для кофейной гущи",
            "контейнер для гущи",
            "контейнер для отработанного кофе",
            "контейнера для кофейной гущи",
        ),
        ("coffee grounds container", "grounds container"),
    ),
    (
        "milk_carafe",
        COFFEE,
        "component",
        (
            "кувшин для молока",
            "контейнер для молока",
            "молочный кувшин",
            "кувшина для молока",
            "контейнера для молока",
        ),
        ("milk carafe", "milk container"),
    ),
    (
        "water_softener_filter",
        COFFEE,
        "component",
        ("фильтр смягчения воды", "фильтр для смягчения воды"),
        ("water softener filter", "water softening filter"),
    ),
    (
        "grind_adjustment",
        COFFEE,
        "control",
        ("регулировка степени помола", "регулировка кофемолки", "настройка помола"),
        ("grind adjustment", "adjusting the coffee mill", "adjusting the grinder"),
    ),
    (
        "ground_coffee",
        COFFEE,
        "operation",
        ("молотый кофе", "молотого кофе"),
        ("ground coffee", "pre-ground coffee", "preground coffee"),
    ),
    (
        "milk_froth",
        COFFEE,
        "operation",
        ("молочная пена", "вспененное молоко", "молочной пены"),
        ("milk froth", "frothed milk", "milk foam"),
    ),
    (
        "milk_frother",
        COFFEE,
        "component",
        ("вспениватель молока", "капучинатор"),
        ("milk frother",),
    ),
    (
        "child_lock",
        DISHWASHER + HOB + WASHER + MICROWAVE + OVEN + MULTICOOKER + HEATER,
        "function",
        ("блокировка от детей", "защита от детей", "детская блокировка"),
        ("child lock", "child safety lock", "childproof lock", "child-proof lock"),
    ),
    (
        "rinse_aid",
        DISHWASHER,
        "consumable",
        ("ополаскиватель", "ополаскивателя"),
        ("rinse aid", "rinse-aid"),
    ),
    (
        "spray_arm",
        DISHWASHER,
        "component",
        ("разбрызгиватель", "разбрызгиватели", "коромысло разбрызгивателя"),
        ("spray arm", "spray arms"),
    ),
    (
        "water_hardness",
        DISHWASHER + COFFEE,
        "specification",
        ("жёсткость воды", "жёсткости воды"),
        ("water hardness",),
    ),
    (
        "dishwasher_salt",
        DISHWASHER,
        "consumable",
        ("соль для посудомоечной машины", "регенерирующая соль"),
        ("dishwasher salt", "regenerating salt"),
    ),
    (
        "cutlery_basket",
        DISHWASHER,
        "component",
        ("корзина для столовых приборов", "корзинка для столовых приборов"),
        ("cutlery basket", "silverware basket"),
    ),
    (
        "drain_filter",
        WASHER,
        "component",
        ("фильтр сливного насоса", "сливной фильтр", "фильтра сливного насоса"),
        ("drain pump filter", "drain filter", "pump filter"),
    ),
    (
        "drain_hose",
        DISHWASHER + WASHER,
        "component",
        ("сливной шланг", "шланг слива", "сливного шланга"),
        ("drain hose", "water drain hose"),
    ),
    (
        "inlet_hose",
        DISHWASHER + WASHER,
        "component",
        ("заливной шланг", "шланг подачи воды", "шланга подачи воды"),
        ("water inlet hose", "inlet hose", "water supply hose"),
    ),
    (
        "spin_speed",
        WASHER,
        "specification",
        ("скорость отжима", "скорости отжима", "обороты отжима"),
        ("spin speed", "spinning speed"),
    ),
    (
        "delay_start",
        WASHER + DISHWASHER + MULTICOOKER + BREAD + RICE,
        "function",
        ("отложенный старт", "отсрочка старта", "отсрочка запуска", "задержка запуска"),
        ("delay start", "delayed start", "start delay"),
    ),
    (
        "steam_valve",
        MULTICOOKER + RICE,
        "component",
        ("паровой клапан", "клапан для выпуска пара"),
        ("steam valve", "steam release valve"),
    ),
    (
        "keep_warm",
        MULTICOOKER + RICE + WARMING,
        "function",
        ("поддержание тепла", "поддержание блюда тёплым"),
        ("keep warm", "keep-warm", "keep food warm", "keeping food warm"),
    ),
    (
        "automatic_keep_warm",
        MULTICOOKER + RICE,
        "function",
        ("автоподогрев", "автоматическое поддержание тепла"),
        ("automatic keep warm", "auto keep warm"),
    ),
    (
        "convection_grill",
        OVEN,
        "mode",
        ("гриль с конвекцией", "гриль с вентилятором"),
        ("hot air grilling", "fan-assisted grill"),
    ),
    (
        "pizza_mode",
        OVEN,
        "mode",
        ("режим пиццы", "режим для пиццы", "режим приготовления пиццы"),
        ("pizza setting", "pizza mode", "pizza function"),
    ),
    (
        "rapid_heating",
        OVEN,
        "function",
        ("быстрый нагрев", "быстрый разогрев"),
        ("rapid heating", "rapid heat-up", "rapid preheating"),
    ),
    (
        "top_bottom_heat",
        OVEN,
        "mode",
        ("верхний и нижний нагрев", "верхний/нижний жар", "верхний/нижний нагрев"),
        ("top/bottom heating", "top and bottom heating"),
    ),
    (
        "induction_cooking_zone",
        HOB,
        "component",
        ("индукционная конфорка", "индукционная зона нагрева", "индукционные конфорки"),
        ("induction cooking zone", "induction cooking zones"),
    ),
    (
        "residual_heat_indicator",
        HOB,
        "component",
        ("индикатор остаточного тепла", "индикатора остаточного тепла"),
        ("residual heat indicator",),
    ),
    (
        "flame_failure_device",
        HOB,
        "component",
        ("устройство контроля пламени", "газ-контроль", "газ-контроля"),
        ("flame failure device", "flame supervision device"),
    ),
    (
        "steam_burst",
        IRON,
        "function",
        ("паровой удар", "парового удара"),
        ("shot of steam", "steam burst", "burst of steam", "steam boost"),
    ),
    (
        "anti_drip",
        IRON,
        "function",
        ("противокапельная система", "система капля-стоп"),
        ("anti-drip system", "drip-stop system", "anti-drip function"),
    ),
    (
        "iron_soleplate",
        IRON,
        "component",
        ("подошва утюга", "подошвы утюга"),
        ("soleplate", "sole plate"),
    ),
    (
        "frost_protection",
        BOILER + AC,
        "function",
        ("защита от замерзания", "предотвращение замерзания"),
        ("frost protection", "anti-freeze protection", "freeze protection"),
    ),
    (
        "domestic_hot_water",
        BOILER,
        "mode",
        ("горячее водоснабжение", "гвс", "горячего водоснабжения"),
        ("domestic hot water", "dhw"),
    ),
    (
        "central_heating",
        BOILER,
        "mode",
        ("центральное отопление", "центрального отопления"),
        ("central heating",),
    ),
    (
        "expansion_vessel",
        BOILER,
        "component",
        ("расширительный бак", "расширительного бака"),
        ("expansion vessel", "expansion tank"),
    ),
    (
        "heat_exchanger",
        BOILER,
        "component",
        ("теплообменник", "теплообменника", "теплообменники"),
        ("heat exchanger", "heat exchangers"),
    ),
    (
        "circulation_pump",
        BOILER,
        "component",
        ("циркуляционный насос", "циркуляционного насоса"),
        ("circulation pump", "circulating pump", "circulator pump"),
    ),
    (
        "flame_detection",
        BOILER,
        "function",
        ("контроль пламени", "обнаружение пламени"),
        ("flame detection", "flame sensing"),
    ),
    (
        "defrost_cycle",
        FRIDGE,
        "mode",
        ("цикл оттаивания", "цикл размораживания"),
        ("defrost cycle", "defrosting cycle"),
    ),
    (
        "ice_maker",
        FRIDGE,
        "component",
        ("льдогенератор", "генератор льда", "устройство для приготовления льда"),
        ("ice maker", "ice-maker"),
    ),
    (
        "door_alarm",
        FRIDGE,
        "function",
        ("сигнал открытой двери", "сигнализация открытой двери"),
        ("door alarm", "door open alarm"),
    ),
    (
        "quick_freeze",
        FRIDGE,
        "mode",
        ("быстрая заморозка", "быстрое замораживание", "суперзаморозка"),
        ("quick freeze", "fast freeze", "power freeze"),
    ),
    (
        "wet_mopping",
        ROBOT,
        "mode",
        ("влажная уборка", "влажной уборки", "влажную уборку"),
        ("wet mopping", "mopping"),
    ),
    (
        "charging_dock",
        VACUUM,
        "component",
        ("зарядная станция", "станция зарядки", "зарядной станции"),
        ("charging dock", "charging station", "recharging dock"),
    ),
    (
        "dust_container",
        VACUUM,
        "component",
        ("контейнер для пыли", "контейнер-пылесборник", "контейнера для пыли"),
        ("dust bin", "dust container", "dust cup", "dustbin"),
    ),
    (
        "side_brush",
        ROBOT,
        "component",
        ("боковая щётка", "боковой щётки", "боковые щётки"),
        ("side brush", "side brushes"),
    ),
    (
        "hepa_filter",
        VACUUM,
        "component",
        ("фильтр hepa", "хепа фильтр", "хепа-фильтр"),
        ("hepa filter",),
    ),
    (
        "sleep_mode",
        AC,
        "mode",
        ("режим сна", "ночной режим"),
        ("sleep mode", "night mode"),
    ),
    (
        "dry_mode",
        AC,
        "mode",
        ("режим осушения", "режим осушения воздуха"),
        ("dry mode", "dehumidification mode"),
    ),
    (
        "air_filter",
        AC,
        "component",
        ("воздушный фильтр", "фильтр воздуха", "воздушного фильтра"),
        ("air filter",),
    ),
    (
        "remote_control",
        AC + HUMIDIFIER + HEATER,
        "control",
        (
            "пульт дистанционного управления",
            "пульт ду",
            "пульта дистанционного управления",
        ),
        ("remote control", "remote controller"),
    ),
    (
        "warm_mist",
        HUMIDIFIER,
        "mode",
        ("тёплый пар", "режим тёплого пара"),
        ("warm mist",),
    ),
    (
        "water_tank",
        COFFEE + HUMIDIFIER + VACUUM + IRON,
        "component",
        (
            "резервуар для воды",
            "бак для воды",
            "ёмкость для воды",
            "резервуара для воды",
        ),
        ("water tank", "water reservoir"),
    ),
    (
        "humidity_level",
        HUMIDIFIER,
        "specification",
        ("уровень влажности", "уровня влажности"),
        ("humidity level",),
    ),
    (
        "tip_over_protection",
        HEATER,
        "function",
        ("защита от опрокидывания", "отключение при опрокидывании"),
        ("tip-over protection", "tip over protection"),
    ),
    (
        "overheat_protection",
        HEATER,
        "function",
        ("защита от перегрева",),
        ("overheat protection", "overheating protection"),
    ),
    (
        "air_fry",
        FRYER,
        "mode",
        ("обжаривание горячим воздухом", "жарка горячим воздухом"),
        ("air fry", "air frying"),
    ),
    (
        "dehydrate",
        FRYER,
        "mode",
        ("сушка продуктов", "дегидратация"),
        ("dehydrate", "dehydrating", "dehydration"),
    ),
    (
        "turntable",
        MICROWAVE,
        "component",
        ("поворотный столик", "вращающийся поддон", "поворотный стол"),
        ("turntable",),
    ),
    (
        "microwave_power",
        MICROWAVE,
        "specification",
        ("мощность микроволн", "мощность свч"),
        ("microwave power",),
    ),
    (
        "blend_whisk",
        PROCESSOR,
        "component",
        ("венчик для взбивания", "насадка-венчик"),
        ("whisk attachment", "whisk accessory"),
    ),
    (
        "meat_grinder_screw",
        GRINDER,
        "component",
        ("шнек мясорубки", "шнек"),
        ("grinder screw", "grinder auger", "feed screw"),
    ),
    (
        "sausage_attachment",
        GRINDER + PROCESSOR,
        "component",
        (
            "насадка для колбас",
            "насадка для приготовления колбас",
            "насадка для колбасок",
        ),
        ("sausage attachment", "sausage stuffing attachment", "sausage nozzle"),
    ),
    (
        "kneading_paddle",
        BREAD,
        "component",
        (
            "лопасть для замешивания",
            "лопатка для замешивания",
            "лопасть для замеса теста",
        ),
        ("kneading paddle", "kneading blade"),
    ),
    (
        "crumb_tray",
        TOASTER,
        "component",
        ("поддон для крошек", "поддон для сбора крошек"),
        ("crumb tray",),
    ),
    (
        "warming_plates",
        WARMING,
        "mode",
        ("подогрев посуды", "подогрева посуды"),
        (
            "preheating tableware",
            "preheating crockery",
            "preheat cookware",
            "pre-heating cookware",
        ),
    ),
    (
        "room_thermostat",
        BOILER + ("Плата / Контроллер котла",),
        "control",
        ("комнатный термостат", "комнатного термостата"),
        ("room thermostat",),
    ),
    (
        "pressure_relief_valve",
        BOILER,
        "component",
        ("клапан сброса давления", "клапан для сброса давления"),
        ("pressure relief valve", "pressure release valve"),
    ),
    (
        "wall_mounting_bracket",
        AC + HEATER,
        "installation",
        (
            "кронштейн для крепления на стену",
            "настенный монтажный кронштейн",
            "кронштейн для настенного монтажа",
        ),
        ("wall mounting bracket", "wall-mount bracket"),
    ),
    (
        "open_window_detection",
        HEATER,
        "function",
        (
            "функция открытого окна",
            "функция «открытое окно»",
            "функции «открытое окно»",
        ),
        ("open window detection", "open window function"),
    ),
    (
        "mixing_bowl",
        PROCESSOR,
        "component",
        ("чаша для смешивания", "чаша для перемешивания"),
        ("mixing bowl",),
    ),
    (
        "universal_blade",
        PROCESSOR,
        "component",
        ("универсальный нож", "универсальное лезвие"),
        ("universal blade", "universal knife"),
    ),
    (
        "water_leak",
        WASHER + DISHWASHER,
        "troubleshooting",
        ("утечка воды", "протечка воды", "утечки воды"),
        ("water leak", "water leakage"),
    ),
    (
        "bed_leveling",
        PRINTER,
        "adjustment",
        ("выравнивание печатной платформы", "калибровка стола", "выравнивание стола"),
        ("bed leveling", "bed levelling", "build plate leveling"),
    ),
    (
        "filament_sensor",
        PRINTER,
        "component",
        ("датчик окончания филамента", "датчик наличия филамента"),
        ("filament runout sensor", "filament run-out sensor"),
    ),
    (
        "printing_bed",
        PRINTER,
        "component",
        ("печатная платформа", "стол для печати"),
        ("build plate", "print bed", "printing bed"),
    ),
)

# These can be logged as competing interpretations without using them as expansion terms.
AMBIGUOUS = {
    "coffee_drip_tray": {"ru": ("поддон",)},
    "milk_carafe": {"en": ("carafe",)},
    "charging_dock": {"ru": ("док-станция",), "en": ("dock",)},
    "dust_container": {"ru": ("пылесборник",)},
    "keep_warm": {"ru": ("поддержание температуры",)},
    "tip_over_protection": {"en": ("safety switch", "tip-over switch")},
    "printing_bed": {"en": ("bed",)},
}

# Aliases with a meaningful boundary or equipment-specific interpretation are opt-in.
MEDIUM_CONFIDENCE = {
    "air_fry",
    "flame_failure_device",
    "iron_soleplate",
    "sleep_mode",
    "warm_mist",
    "wet_mopping",
}


def normalize_with_spans(text):
    """NFKC, case-fold and fold whitespace while tracking exact input offsets."""
    characters = []
    spans = []
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.category(text[end]).startswith("M"):
            end += 1
        chunk = text[start:end]
        if not chunk.isascii():
            chunk = unicodedata.normalize("NFKC", chunk)
        for char in chunk.casefold().replace("ё", "е"):
            if char.isspace():
                if characters and characters[-1] == " ":
                    spans[-1] = (spans[-1][0], end)
                    continue
                char = " "
            characters.append(char)
            spans.append((start, end))
        start = end
    left = int(bool(characters) and characters[0] == " ")
    right = len(characters) - int(bool(characters) and characters[-1] == " ")
    return "".join(characters[left:right]), spans[left:right]


def normalize(text):
    """Normalize a glossary form for lexical matching without changing source text."""
    if text.isascii():
        return " ".join(text.casefold().split())
    return normalize_with_spans(text)[0]


def _hint_sources(features, profiles):
    """Index v2.2 term leads separately from primary page-text evidence."""
    hints = defaultdict(list)
    for row in features:
        for group in row["features"].values():
            for candidate in group:
                if candidate.get("page_id") and candidate.get("matched_text"):
                    hints[candidate["page_id"]].append(
                        ("device_features_v2.2", normalize(candidate["matched_text"]))
                    )
    for row in profiles:
        for candidate in row.get("sections", []) + row.get(
            "operation_and_maintenance", []
        ):
            if candidate.get("page_id") and candidate.get("title"):
                hints[candidate["page_id"]].append(
                    ("manual_profiles_v2.2", normalize(candidate["title"]))
                )
    return hints


def _form_index():
    by_category = defaultdict(lambda: defaultdict(list))
    for concept_id, scope, _, ru, en in SPECS:
        for lang, terms in (("ru", ru), ("en", en)):
            for term in (*terms, *AMBIGUOUS.get(concept_id, {}).get(lang, ())):
                for category in scope:
                    by_category[category][normalize(term)].append(
                        (concept_id, lang, term)
                    )
    patterns = {}
    for category, forms in by_category.items():
        # One lookahead per word start allows nested forms to be attested independently.
        # A group per normalized width prevents a shorter form from hiding a longer one.
        by_width = defaultdict(list)
        for form in forms:
            by_width[len(form)].append(form)
        patterns[category] = [
            re.compile(
                r"(?=(?<!\w)(" + "|".join(map(re.escape, sorted(group))) + r")(?!\w))"
            )
            for group in by_width.values()
        ]
    return by_category, patterns


def _quote(text, start, end):
    """Keep a short verbatim window around the attested form."""
    left = max(text.rfind("\n", 0, start) + 1, start - 65)
    right = text.find("\n", end)
    if right == -1:
        right = len(text)
    return text[left : min(right, end + 65)].strip()


def build_lexicon(pages, categories, *, features=(), profiles=()):
    """Return deterministic JSON-ready concepts using v2 page text as primary evidence.

    categories maps document identifiers to exact metadata category labels. The
    optional v2.2 inputs identify discovery leads, never replace quotations.
    """
    profiles = tuple(profiles)
    hints = _hint_sources(features, profiles)
    ineligible = {"MAN-19"} | {
        row["doc_id"] for row in profiles if row.get("eligible_for_index") is False
    }
    by_category, patterns = _form_index()
    attested = defaultdict(dict)
    for page in sorted(
        pages, key=lambda row: (row["doc_id"], row["page_num"], row["page_id"])
    ):
        doc_id, page_id = page["doc_id"], page["page_id"]
        category = categories.get(doc_id)
        if doc_id in ineligible or category not in patterns:
            continue
        source = page["text"]
        if not source.strip():
            continue
        normalized, offsets = normalize_with_spans(source)
        for pattern in patterns[category]:
            for match in pattern.finditer(normalized):
                key = match[1]
                for concept_id, language, term in by_category[category][key]:
                    evidence_group = attested[(concept_id, language, term)]
                    if category in evidence_group:
                        continue
                    start = offsets[match.start(1)][0]
                    end = offsets[match.end(1) - 1][1]
                    matched = source[start:end]
                    if re.search(r"\n[^\S\n]*\n", matched):
                        continue
                    evidence_group[category] = {
                        "doc_id": doc_id,
                        "page_id": page_id,
                        "page_num": page["page_num"],
                        "quote": _quote(source, start, end),
                        "span": [start, end],
                        "matched_text": matched,
                        "language": language,
                        "term": term,
                        "category": category,
                        "text_source": page.get("text_source"),
                        "source": "corpus_v2_page_text",
                        "discovery_sources": sorted(
                            {
                                hint_source
                                for hint_source, phrase in hints[page_id]
                                if re.search(
                                    r"(?<!\w)" + re.escape(key) + r"(?!\w)", phrase
                                )
                            }
                        ),
                    }
    lexicon = []
    for concept_id, scope, kind, ru, en in SPECS:
        lexical_forms = {"ru": [], "en": []}
        evidence = []
        for lang, terms in (("ru", ru), ("en", en)):
            ambiguous_terms = AMBIGUOUS.get(concept_id, {}).get(lang, ())
            for i, term in enumerate((*terms, *ambiguous_terms)):
                groups = attested[(concept_id, lang, term)]
                evidence_ids = []
                for category, entry in sorted(groups.items()):
                    evidence_ids.append(len(evidence))
                    evidence.append(entry)
                lexical_forms[lang].append(
                    {
                        "term": term,
                        "role": "canonical" if i == 0 else "alias",
                        "attested": bool(groups),
                        "attested_categories": sorted(groups),
                        "ambiguous": term in ambiguous_terms,
                        "provenance": "corpus_attested"
                        if groups
                        else "expert_proposal",
                        "evidence_ids": evidence_ids,
                    }
                )
        if not any(
            form["attested"] and not form["ambiguous"]
            for forms in lexical_forms.values()
            for form in forms
        ):
            continue
        lexicon.append(
            {
                "concept_id": concept_id,
                "category_scope": list(scope),
                "kind": kind,
                "canonical": {"ru": ru[0], "en": en[0]},
                "aliases": {"ru": list(ru[1:]), "en": list(en[1:])},
                "status": "corpus_attested",
                "confidence": "medium" if concept_id in MEDIUM_CONFIDENCE else "high",
                "correspondence_status": "expert_review_pending",
                "review_required": True,
                "forms": lexical_forms,
                "evidence": evidence,
            }
        )
    return lexicon


def build_review_queue(lexicon):
    """Return review rows stratifiable by category, kind, language, risk and length."""
    rows = []
    for concept in lexicon:
        for language, forms in concept["forms"].items():
            for form in forms:
                examples = {
                    concept["evidence"][i]["category"]: concept["evidence"][i]
                    for i in form["evidence_ids"]
                }
                for category in concept["category_scope"]:
                    example = examples.get(category, {})
                    rows.append(
                        {
                            "category": category,
                            "kind": concept["kind"],
                            "language": language,
                            "concept_id": concept["concept_id"],
                            "term": form["term"],
                            "term_length": "short"
                            if len(form["term"].split()) == 1
                            else "multiword",
                            "ambiguous": form["ambiguous"],
                            "attested_in_category": bool(example),
                            "page_id": example.get("page_id", ""),
                            "page_num": example.get("page_num", ""),
                            "quote": example.get("quote", ""),
                            "review_status": "pending",
                        }
                    )
    order = (
        "category",
        "kind",
        "language",
        "term_length",
        "ambiguous",
        "concept_id",
        "term",
    )
    return sorted(rows, key=lambda row: tuple(row[key] for key in order))
