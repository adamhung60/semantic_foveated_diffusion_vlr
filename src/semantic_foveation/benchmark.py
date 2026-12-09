"""60-prompt small-object benchmark: wide scenes where one small object carries the meaning of the image."""

import csv
import os
from typing import Dict, List

_RAW = {
    "animal": [
        ("A wide shot of a quiet city park with green lawns and trees, a red fox sitting on a wooden bench on the right side", "a red fox"),
        ("A snowy pine forest clearing in winter, a small snowy owl perched on a fence post in the lower left", "a snowy owl"),
        ("A vast golden wheat field under a blue sky, a hare standing upright in the middle distance", "a hare"),
        ("A kitchen counter with pots, jars and a window, an orange tabby cat curled up on the windowsill", "an orange tabby cat"),
        ("A misty river valley at dawn, a grey heron standing in the shallow water near the far bank", "a grey heron"),
        ("A tropical beach with palm trees and turquoise water, a small sea turtle crawling on the sand in the foreground", "a sea turtle"),
        ("A garden with rows of colorful tulips, a single monarch butterfly resting on a yellow tulip", "a monarch butterfly"),
        ("A rocky mountain slope with scattered boulders, a mountain goat standing on a ledge near the top right", "a mountain goat"),
        ("A cozy living room with a sofa, rug and bookshelves, a small beagle puppy sleeping on the rug", "a beagle puppy"),
        ("An autumn forest floor covered in orange leaves, a red squirrel holding an acorn on a tree stump", "a red squirrel"),
        ("A calm lake surrounded by reeds at sunset, a white swan floating on the water in the distance", "a white swan"),
        ("A savanna with acacia trees and tall dry grass, a cheetah resting under a tree on the left", "a cheetah"),
        ("A coral reef underwater scene with blue water, a small clownfish peeking out of a sea anemone", "a clownfish"),
        ("A farmyard with a red barn and hay bales, a rooster standing on top of a wooden fence", "a rooster"),
        ("A desert landscape with sand dunes and a clear sky, a small fennec fox on top of a dune", "a fennec fox"),
    ],
    "object": [
        ("A cluttered wooden desk seen from above, with papers, books and coffee mugs, and a gold pocket watch with an engraved face near the corner", "a gold pocket watch"),
        ("A sunny picnic blanket on grass with fruit and sandwiches, a glass bottle of lemonade standing on the edge", "a glass bottle of lemonade"),
        ("A messy workshop bench with tools and wood shavings, a small brass compass lying among the tools", "a brass compass"),
        ("A wide view of a library reading room with tall shelves, an open red leather book on a table in the distance", "a red leather book"),
        ("A minimalist white bathroom, a small green succulent plant in a ceramic pot on the sink", "a succulent in a pot"),
        ("A rainy city street at night with reflections, a yellow umbrella lying open on the sidewalk", "a yellow umbrella"),
        ("A kitchen table with plates and cutlery, a single slice of strawberry cake on a small plate", "a slice of strawberry cake"),
        ("A sandy beach with footprints, a colorful seashell lying near the waterline", "a seashell"),
        ("A cozy bedroom with a bed and nightstand, a vintage alarm clock on the nightstand", "a vintage alarm clock"),
        ("A grassy football field seen from the stands, a white soccer ball near the goal post", "a soccer ball"),
        ("An office desk with a laptop, papers and pens, a small blue coffee mug with steam rising", "a blue coffee mug"),
        ("A forest trail covered in moss, a red mushroom with white spots growing beside a log", "a red mushroom with white spots"),
        ("A wooden dock on a calm lake, a classic film camera resting on the edge of the dock", "a film camera"),
        ("A snowy front porch with a wooden door, a small wrapped gift box with a red ribbon on the doormat", "a gift box with a red ribbon"),
        ("A bright art studio with canvases and easels, a paint palette with colorful paint blobs on a stool", "a paint palette"),
    ],
    "person": [
        ("A vast desert with towering red rock formations, a lone hiker with a blue backpack walking on the trail", "a hiker with a blue backpack"),
        ("A wide snowy mountain landscape, a skier in a red jacket descending the slope in the distance", "a skier in a red jacket"),
        ("A large empty city square with pigeons and old buildings, a street musician playing a violin near a fountain", "a violinist"),
        ("A misty pier stretching into the ocean, a fisherman in a yellow raincoat at the end of the pier", "a fisherman in a yellow raincoat"),
        ("A sunflower field at golden hour, a little girl in a white dress standing among the sunflowers", "a girl in a white dress"),
        ("A wide ocean view with big waves, a surfer riding a wave in the middle distance", "a surfer"),
        ("A large rooftop garden with plants and city skyline, an old man reading a newspaper on a bench", "an old man reading a newspaper"),
        ("A green valley with a winding river, a person paddling a red kayak on the river", "a person in a red kayak"),
        ("A quiet train station platform with benches, a woman in a green coat holding a suitcase", "a woman in a green coat"),
        ("A wide grassy hill under a cloudy sky, a boy flying a kite at the top of the hill", "a boy flying a kite"),
        ("A large kitchen in a restaurant with steel counters, a chef in a white hat plating a dish", "a chef in a white hat"),
        ("A frozen lake surrounded by forest, an ice skater in a purple outfit spinning on the ice", "an ice skater"),
        ("A busy farmers market street with stalls, a vendor holding a basket of red apples", "a vendor holding a basket of apples"),
        ("A rocky cliff face above the sea, a rock climber with a red helmet halfway up the cliff", "a rock climber"),
        ("A wide park with autumn trees, a jogger in a bright orange shirt running on the path", "a jogger in an orange shirt"),
    ],
    "structure": [
        ("A large empty beach at sunset with gentle waves, a small lighthouse on a rocky outcrop in the distance", "a lighthouse"),
        ("A vast green countryside with rolling hills, a small white chapel with a bell tower on a hill", "a white chapel"),
        ("A wide alpine lake surrounded by mountains, a small red wooden cabin on the shore", "a red wooden cabin"),
        ("A misty rice terrace landscape, a small wooden hut with a thatched roof among the terraces", "a thatched hut"),
        ("A wide prairie under a dramatic sky, an old windmill standing alone in the field", "an old windmill"),
        ("A calm harbor with water and hills, a small red sailboat moored near the dock", "a red sailboat"),
        ("A snowy mountain pass, a yellow cable car hanging from a wire in the middle of the image", "a yellow cable car"),
        ("A long country road through autumn trees, a red vintage car parked on the side of the road", "a red vintage car"),
        ("A wide desert highway at dusk, a small neon-lit diner on the side of the road", "a neon diner"),
        ("A dense green jungle canopy seen from above, a small stone temple ruin peeking through the trees", "a stone temple ruin"),
        ("A frozen tundra landscape, a small orange tent pitched near a frozen lake", "an orange tent"),
        ("A wide river with forested banks, a small wooden footbridge crossing the river in the distance", "a wooden footbridge"),
        ("A large green field at dusk, a hot air balloon with rainbow stripes floating low above the field", "a hot air balloon"),
        ("A wide sandy beach, a colorful lifeguard tower standing near the water", "a lifeguard tower"),
        ("A quiet railway through a green valley, a small red steam train crossing a stone viaduct", "a red steam train"),
    ],
}

BENCHMARK_PROMPTS: List[Dict] = [
    {"id": i, "category": cat, "prompt": prompt, "focus_prompt": focus, "seed": 100 + i}
    for i, (cat, prompt, focus) in enumerate(
        (cat, prompt, focus) for cat, items in _RAW.items() for prompt, focus in items
    )
]


# Large foreground subject on a plain, uninteresting background.
_LARGE_RAW = [
    ("A close-up portrait of an old fisherman with a weathered face and white beard, wearing a knitted wool hat, against a plain grey wall", "an old fisherman"),
    ("A tabby cat sitting upright and looking at the camera, filling most of the frame, in front of a plain beige wall", "a tabby cat"),
    ("A vintage red motorcycle with chrome details parked in front of a plain white studio backdrop", "a red motorcycle"),
    ("A colorful scarlet macaw perched on a branch in the foreground, against a clear pale blue sky", "a scarlet macaw"),
    ("A large bowl of ramen with egg, pork and green onions on a plain wooden table, seen from a low angle", "a bowl of ramen"),
    ("A golden retriever sitting on a plain grey studio floor with a plain grey background, looking at the camera", "a golden retriever"),
    ("A close-up of a sunflower in full bloom filling the frame, against a plain overcast white sky", "a sunflower"),
    ("A young woman with curly red hair and freckles, head and shoulders portrait, against a plain dark green background", "a woman with curly red hair"),
    ("An antique brass telescope on a tripod in the foreground, against a plain dark navy wall", "a brass telescope"),
    ("A large green chameleon on a branch filling most of the frame, against a plain smooth light grey background", "a chameleon"),
    ("A vintage leather boot with laces standing on a plain white surface, against a plain white background", "a leather boot"),
    ("A barn owl standing on a wooden post in the foreground, against a plain foggy grey background", "a barn owl"),
]

LARGE_SUBJECT_PROMPTS: List[Dict] = [
    {"id": 100 + i, "category": "large_subject", "prompt": prompt, "focus_prompt": focus, "seed": 200 + i}
    for i, (prompt, focus) in enumerate(_LARGE_RAW)
]

PROMPT_SETS = {"small": BENCHMARK_PROMPTS, "large": LARGE_SUBJECT_PROMPTS}


# Multi-object benchmark: 2-3 focus objects per scene, mixing near/large and far/small objects.
# Each focus entry is (focus phrase, scale "near"|"far", expected instance count, 0 = unspecified).
_MULTI_RAW = {
    "near_far": [
        ("Two people talking closely on a park bench in the foreground, and in the far background three children playing cricket on a grassy playground",
         [("two people talking", "near", 2), ("children playing cricket", "far", 3)]),
        ("A chef plating a dish in the foreground of an open restaurant kitchen, and a waiter carrying a tray near the far door",
         [("a chef plating a dish", "near", 1), ("a waiter carrying a tray", "far", 1)]),
        ("A golden retriever sitting in the foreground of a large meadow, and a small red kite flying high in the sky in the distance",
         [("a golden retriever", "near", 1), ("a red kite", "far", 1)]),
        ("A woman reading a book on a balcony in the foreground, overlooking a harbor with a small sailboat far out on the water",
         [("a woman reading a book", "near", 1), ("a sailboat", "far", 1)]),
        ("An old man feeding pigeons on a bench in the foreground of a city square, and a street musician playing a violin on the far side of the square",
         [("an old man feeding pigeons", "near", 1), ("a street musician playing a violin", "far", 1)]),
        ("A cyclist adjusting a helmet in the foreground, and a small hot air balloon floating above distant hills",
         [("a cyclist adjusting a helmet", "near", 1), ("a hot air balloon", "far", 1)]),
        ("A girl holding an ice cream cone in the foreground of a beach, and a lifeguard tower far down the shore",
         [("a girl holding an ice cream cone", "near", 1), ("a lifeguard tower", "far", 1)]),
        ("A farmer leaning on a wooden fence in the foreground, and a small red tractor working in a distant field",
         [("a farmer leaning on a fence", "near", 1), ("a red tractor", "far", 1)]),
        ("A cat sitting on a windowsill in the foreground, looking out over a city street where a yellow taxi is parked far below",
         [("a cat on a windowsill", "near", 1), ("a yellow taxi", "far", 1)]),
        ("Two hikers resting on a rock in the foreground, and a small wooden cabin on the far shore of a mountain lake",
         [("two hikers", "near", 2), ("a wooden cabin", "far", 1)]),
        ("A barista pouring latte art at the counter in the foreground of a large cafe, and a man typing on a laptop at a table in the far corner",
         [("a barista pouring latte art", "near", 1), ("a man typing on a laptop", "far", 1)]),
        ("A horse grazing in the foreground of a wide green pasture, and a small windmill on a distant hilltop",
         [("a horse", "near", 1), ("a windmill", "far", 1)]),
    ],
    "two_far": [
        ("A wide snowy valley, a skier in a red jacket on the left slope and a snowboarder in a green jacket on the right slope",
         [("a skier in a red jacket", "far", 1), ("a snowboarder in a green jacket", "far", 1)]),
        ("A wide city park, a man walking a dog on the left path and a woman jogging on the right path",
         [("a man walking a dog", "far", 1), ("a woman jogging", "far", 1)]),
        ("A wide harbor at sunset, a red fishing boat on the left and a white sailboat on the right",
         [("a red fishing boat", "far", 1), ("a white sailboat", "far", 1)]),
        ("A large empty beach, a child building a sandcastle on the left and a person flying a kite on the right",
         [("a child building a sandcastle", "far", 1), ("a person flying a kite", "far", 1)]),
        ("A wide savanna at golden hour, a giraffe on the left horizon and a group of zebras on the right",
         [("a giraffe", "far", 1), ("zebras", "far", 0)]),
        ("A grand library hall with tall shelves, a librarian on a ladder on the left and a student reading at a table on the right",
         [("a librarian on a ladder", "far", 1), ("a student reading at a table", "far", 1)]),
    ],
    "three": [
        ("A town square with a fountain in the center, a street vendor selling balloons on the left, and a couple sitting at a cafe table on the right",
         [("a fountain", "far", 1), ("a balloon vendor", "far", 1), ("a couple at a cafe table", "far", 2)]),
        ("A wide farm scene, a red barn on the left, a black and white cow in the middle field, and a scarecrow on the right",
         [("a red barn", "far", 1), ("a black and white cow", "far", 1), ("a scarecrow", "far", 1)]),
        ("A wide beach scene, a surfer riding a wave on the left, a lifeguard tower in the middle, and a dog chasing a ball on the right",
         [("a surfer riding a wave", "far", 1), ("a lifeguard tower", "far", 1), ("a dog chasing a ball", "far", 1)]),
        ("A large playground, two children on the swings on the left, a boy on the slide in the middle, and a parent sitting on a bench on the right",
         [("children on the swings", "far", 2), ("a boy on the slide", "far", 1), ("a parent sitting on a bench", "far", 1)]),
        ("A busy train platform, a conductor with a whistle on the left, a woman with a red suitcase in the middle, and a man reading a newspaper on the right",
         [("a conductor with a whistle", "far", 1), ("a woman with a red suitcase", "far", 1), ("a man reading a newspaper", "far", 1)]),
        ("A wide mountain lake, a fisherman in a rowboat on the left, a deer drinking at the shore in the middle, and a tent on the right bank",
         [("a fisherman in a rowboat", "far", 1), ("a deer drinking", "far", 1), ("a tent", "far", 1)]),
    ],
}

MULTI_OBJECT_PROMPTS: List[Dict] = []
for _cat, _items in _MULTI_RAW.items():
    for _prompt, _foci in _items:
        _i = len(MULTI_OBJECT_PROMPTS)
        MULTI_OBJECT_PROMPTS.append({
            "id": 200 + _i, "category": _cat, "prompt": _prompt, "seed": 300 + _i,
            "focus_prompts": [f[0] for f in _foci],
            "focus_scales": [f[1] for f in _foci],
            "focus_counts": [f[2] for f in _foci],
        })


def save_multi_object_csv(prompts: List[Dict], out_csv: str) -> None:
    """Focus lists are stored '|'-separated."""
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "category", "prompt", "focus_prompts", "focus_scales", "focus_counts", "seed"])
        writer.writeheader()
        for p in prompts:
            writer.writerow({**{k: p[k] for k in ("id", "category", "prompt", "seed")},
                             "focus_prompts": "|".join(p["focus_prompts"]),
                             "focus_scales": "|".join(p["focus_scales"]),
                             "focus_counts": "|".join(str(c) for c in p["focus_counts"])})


def save_benchmark_csv(prompts: List[Dict], out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "category", "prompt", "focus_prompt", "seed"])
        writer.writeheader()
        writer.writerows(prompts)


if __name__ == "__main__":
    save_benchmark_csv(BENCHMARK_PROMPTS, "data/small_object_benchmark_60.csv")
    save_benchmark_csv(LARGE_SUBJECT_PROMPTS, "data/large_subject_12.csv")
    save_multi_object_csv(MULTI_OBJECT_PROMPTS, "data/multi_object_24.csv")
