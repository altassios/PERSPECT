def top_labels(entries, k):
    return [label for label, _ in entries[:k]]


# Readable forms of the labels that occur among readers' top-3 categories and topics and that
# cannot be derived by removing a prefix (e.g. "travelnews" would become "news").
READABLE = {
    "newsus": "US news", "newsworld": "world news", "newscrime": "crime", "newspolitics": "politics",
    "newsopinion": "opinion", "newstrends": "news trends",
    "newsscienceandtechnology": "science and technology",
    "tv": "television", "tv-celebrity": "TV celebrities", "tvnews": "television news",
    "entertainment-celebrity": "celebrities", "movies-celebrity": "movie stars",
    "music-celebrity": "musicians", "celebrity": "celebrities",
    "movienews": "movie news", "musicnews": "music news", "popculture": "pop culture",
    "basketball_nba": "NBA basketball", "basketball_ncaa": "college basketball",
    "football_nfl": "NFL football", "football_ncaa": "college football",
    "baseball_mlb": "MLB baseball", "baseball_mlb_videos": "MLB baseball videos",
    "icehockey_nhl": "NHL ice hockey", "soccer_fifa_wwc": "Women's World Cup soccer",
    "more_sports": "sports",
    "lifestylebuzz": "lifestyle trends", "lifestyleroyals": "royal family",
    "lifestyledidyouknow": "trivia", "lifestylesmartliving": "smart living",
    "lifestylehomeandgarden": "home and garden",
    "foodanddrink": "food and drink", "foodnews": "food news",
    "restaurantsandnews": "restaurants", "tipsandtricks": "cooking tips",
    "autos": "cars", "autosnews": "car news", "autosenthusiasts": "car enthusiasts",
    "travelnews": "travel news", "traveltripideas": "travel ideas", "travelarticle": "travel",
    "traveltips": "travel tips",
    "health-news": "health news", "medical": "medicine", "weightloss": "weight loss",
    "finance-companies": "companies", "finance-real-estate": "real estate",
    "finance-retirement": "retirement", "finance-savemoney": "saving money",
    "weathertopstories": "weather", "viral": "viral stories", "voices": "opinion", "videos": "video",
}


def plain_label(label: str, categories=("news", "sports", "lifestyle", "tv", "finance",
                                         "entertainment", "music", "movies", "health",
                                         "travel", "foodanddrink", "autos", "weather",
                                         "video", "kids")) -> str:
    text = label.lower()
    if text in READABLE:
        return READABLE[text]
    for category in categories:
        if text.startswith(category) and len(text) > len(category):
            rest = text[len(category):].strip("-_")
            # Generic remainders are meaningless without their category.
            text = f"{category} {rest}" if rest in {"news", "video", "videos", "s", "tips"} else rest
            break
    return text.replace("_", " ").replace("-", " ").strip()
