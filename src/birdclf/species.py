"""The 50 European species used in this project.

Keys are the class names exactly as they appear in the BIRDS 525 dataset
(including its typos, e.g. "MANDRIN DUCK", "WALL CREAPER"); values are the
clean English name and the German name shown in the demo.
"""

SPECIES: dict[str, tuple[str, str]] = {
    "ALPINE CHOUGH": ("Alpine chough", "Alpendohle"),
    "BAR-TAILED GODWIT": ("Bar-tailed godwit", "Pfuhlschnepfe"),
    "BARN OWL": ("Barn owl", "Schleiereule"),
    "BARN SWALLOW": ("Barn swallow", "Rauchschwalbe"),
    "BEARDED REEDLING": ("Bearded reedling", "Bartmeise"),
    "BLACK-NECKED GREBE": ("Black-necked grebe", "Schwarzhalstaucher"),
    "CASPIAN TERN": ("Caspian tern", "Raubseeschwalbe"),
    "COMMON FIRECREST": ("Common firecrest", "Sommergoldhähnchen"),
    "COMMON HOUSE MARTIN": ("Common house martin", "Mehlschwalbe"),
    "COMMON STARLING": ("Common starling", "Star"),
    "DUNLIN": ("Dunlin", "Alpenstrandläufer"),
    "EGYPTIAN GOOSE": ("Egyptian goose", "Nilgans"),
    "EURASIAN BULLFINCH": ("Eurasian bullfinch", "Gimpel"),
    "EURASIAN GOLDEN ORIOLE": ("Eurasian golden oriole", "Pirol"),
    "EURASIAN MAGPIE": ("Eurasian magpie", "Elster"),
    "EUROPEAN GOLDFINCH": ("European goldfinch", "Stieglitz"),
    "EUROPEAN TURTLE DOVE": ("European turtle dove", "Turteltaube"),
    "GLOSSY IBIS": ("Glossy ibis", "Sichler"),
    "GOLDEN EAGLE": ("Golden eagle", "Steinadler"),
    "GRAY PARTRIDGE": ("Grey partridge", "Rebhuhn"),
    "GREAT GRAY OWL": ("Great grey owl", "Bartkauz"),
    "GREY PLOVER": ("Grey plover", "Kiebitzregenpfeifer"),
    "HAWFINCH": ("Hawfinch", "Kernbeißer"),
    "HOOPOES": ("Hoopoe", "Wiedehopf"),
    "HOUSE SPARROW": ("House sparrow", "Haussperling"),
    "JACK SNIPE": ("Jack snipe", "Zwergschnepfe"),
    "LONG-EARED OWL": ("Long-eared owl", "Waldohreule"),
    "MALLARD DUCK": ("Mallard", "Stockente"),
    "MANDRIN DUCK": ("Mandarin duck", "Mandarinente"),
    "MERLIN": ("Merlin", "Merlin"),
    "NORTHERN FULMAR": ("Northern fulmar", "Eissturmvogel"),
    "NORTHERN GANNET": ("Northern gannet", "Basstölpel"),
    "NORTHERN GOSHAWK": ("Northern goshawk", "Habicht"),
    "NORTHERN SHOVELER": ("Northern shoveler", "Löffelente"),
    "OSPREY": ("Osprey", "Fischadler"),
    "PARUS MAJOR": ("Great tit", "Kohlmeise"),
    "PEREGRINE FALCON": ("Peregrine falcon", "Wanderfalke"),
    "PUFFIN": ("Atlantic puffin", "Papageitaucher"),
    "RAZORBILL": ("Razorbill", "Tordalk"),
    "RED CROSSBILL": ("Red crossbill", "Fichtenkreuzschnabel"),
    "RED KNOT": ("Red knot", "Knutt"),
    "RING-NECKED PHEASANT": ("Common pheasant", "Fasan"),
    "ROCK DOVE": ("Rock dove", "Straßentaube"),
    "ROUGH LEG BUZZARD": ("Rough-legged buzzard", "Raufußbussard"),
    "RUDDY SHELDUCK": ("Ruddy shelduck", "Rostgans"),
    "SAND MARTIN": ("Sand martin", "Uferschwalbe"),
    "SNOWY OWL": ("Snowy owl", "Schnee-Eule"),
    "WALL CREAPER": ("Wallcreeper", "Mauerläufer"),
    "WHIMBREL": ("Whimbrel", "Regenbrachvogel"),
    "WILLOW PTARMIGAN": ("Willow ptarmigan", "Moorschneehuhn"),
}

# Stable order = our label ids 0..49.
CLASSES: list[str] = sorted(SPECIES)
ENGLISH: list[str] = [SPECIES[c][0] for c in CLASSES]
GERMAN: list[str] = [SPECIES[c][1] for c in CLASSES]
