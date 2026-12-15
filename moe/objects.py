"""Which COCO object classes a caption mentions, and which words of a caption carry content.

COCO has no link between caption words and objects, so the link is made here with a word list: a caption
mentions a class when it contains one of the class's words (or phrases). The list is hand-written for this
project and deliberately short. It covers all 80 classes (evalkit.CLASS_WORDS covers 37 and is used only for
the caption-quality numbers).
"""

# class name -> words or phrases (lowercase, no punctuation) that count as a mention
CLASS_WORDS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "child",
               "children", "kid", "kids", "guy", "guys", "lady", "ladies", "baby", "toddler", "player", "players",
               "skier", "skiers", "surfer", "surfers", "snowboarder", "skateboarder", "rider", "riders", "pitcher",
               "batter", "catcher", "crowd"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes"],
    "car": ["car", "cars", "taxi", "cab", "suv", "sedan", "van", "minivan"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes", "moped", "scooter"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "jet", "jets", "airliner", "aircraft"],
    "bus": ["bus", "buses"],
    "train": ["train", "trains", "locomotive", "subway"],
    "truck": ["truck", "trucks"],
    "boat": ["boat", "boats", "ship", "ships", "sailboat", "sailboats", "canoe", "kayak"],
    "traffic light": ["traffic light", "traffic lights", "stop light", "stoplight", "traffic signal"],
    "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"],
    "parking meter": ["parking meter", "parking meters"],
    "bench": ["bench", "benches"],
    "bird": ["bird", "birds", "seagull", "seagulls", "pigeon", "pigeons", "duck", "ducks", "goose", "geese",
             "parrot", "owl"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty"],
    "dog": ["dog", "dogs", "puppy", "puppies"],
    "horse": ["horse", "horses", "pony"],
    "sheep": ["sheep", "lamb", "lambs"],
    "cow": ["cow", "cows", "cattle", "bull", "bulls", "calf", "ox", "oxen"],
    "elephant": ["elephant", "elephants"],
    "bear": ["bear", "bears"],
    "zebra": ["zebra", "zebras"],
    "giraffe": ["giraffe", "giraffes"],
    "backpack": ["backpack", "backpacks"],
    "umbrella": ["umbrella", "umbrellas"],
    "handbag": ["handbag", "handbags", "purse", "purses"],
    "tie": ["tie", "ties", "necktie"],
    "suitcase": ["suitcase", "suitcases", "luggage"],
    "frisbee": ["frisbee", "frisbees"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard", "snowboards"],
    "sports ball": ["ball", "balls", "soccer ball", "tennis ball"],          # "baseball" etc. name the game
    "kite": ["kite", "kites"],
    "baseball bat": ["baseball bat", "bat", "bats"],
    "baseball glove": ["baseball glove", "glove", "mitt"],
    "skateboard": ["skateboard", "skateboards"],
    "surfboard": ["surfboard", "surfboards"],
    "tennis racket": ["tennis racket", "tennis racquet", "racket", "racquet"],
    "bottle": ["bottle", "bottles"],
    "wine glass": ["wine glass", "wine glasses"],
    "cup": ["cup", "cups", "mug", "mugs"],
    "fork": ["fork", "forks"],
    "knife": ["knife", "knives"],
    "spoon": ["spoon", "spoons"],
    "bowl": ["bowl", "bowls"],
    "banana": ["banana", "bananas"],
    "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwiches", "burger", "hamburger"],
    "orange": ["orange", "oranges"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot", "carrots"],
    "hot dog": ["hot dog", "hot dogs", "hotdog", "hotdogs"],
    "pizza": ["pizza", "pizzas"],
    "donut": ["donut", "donuts", "doughnut", "doughnuts"],
    "cake": ["cake", "cakes", "cupcake", "cupcakes"],
    "chair": ["chair", "chairs"],
    "couch": ["couch", "couches", "sofa", "sofas"],
    "potted plant": ["potted plant", "potted plants", "plant", "plants", "houseplant"],
    "bed": ["bed", "beds"],
    "dining table": ["dining table", "table", "tables"],
    "toilet": ["toilet", "toilets"],
    "tv": ["tv", "television", "televisions", "monitor", "monitors"],
    "laptop": ["laptop", "laptops"],
    "mouse": ["mouse"],
    "remote": ["remote", "remotes", "remote control"],
    "keyboard": ["keyboard", "keyboards"],
    "cell phone": ["cell phone", "cellphone", "phone", "phones", "smartphone"],
    "microwave": ["microwave"],
    "oven": ["oven", "ovens", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink", "sinks"],
    "refrigerator": ["refrigerator", "fridge"],
    "book": ["book", "books"],
    "clock": ["clock", "clocks"],
    "vase": ["vase", "vases"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddy bears", "teddy", "stuffed bear"],
    "hair drier": ["hair drier", "hair dryer", "hairdryer", "blow dryer"],
    "toothbrush": ["toothbrush", "toothbrushes"],
}

# phrase (tuple of words) -> class name; longer phrases are tried first, so "hot dog" is never read as "dog"
_PHRASES = {}
for _name, _words in CLASS_WORDS.items():
    for _w in _words:
        _PHRASES.setdefault(tuple(_w.split()), _name)
_MAX_PHRASE = max(len(p) for p in _PHRASES)


def find_mentions(words):
    """words: a tokenized caption (data.tokenize). Returns class name -> indices of the words that mention it.
    Greedy longest match from left to right; a word belongs to at most one mention."""
    toks = [t.split("'")[0] for t in words]  # "dog's" counts as "dog"
    out = {}
    i = 0
    while i < len(toks):
        for n in range(min(_MAX_PHRASE, len(toks) - i), 0, -1):
            name = _PHRASES.get(tuple(toks[i:i + n]))
            if name is not None:
                out.setdefault(name, []).extend(range(i, i + n))
                i += n
                break
        else:
            i += 1
    return out


# words ignored when two captions are compared (Experiment A)
STOPWORDS = frozenset("""
a an the of on in at to with and or is are was be being by for from up down out off over under near next
into onto as it its his her their there that this these those while has have had some one two three very
other each another top side front back along around through behind above below between across
""".split())


def content_words(words):
    """The words of a tokenized caption without the stop words."""
    return {w for w in (t.split("'")[0] for t in words) if w not in STOPWORDS}
