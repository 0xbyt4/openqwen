"""Short questions of different kinds, each with a rule that says whether an answer is right.

A rule is deliberately narrow: it asks whether the one thing is there that the question wants, not whether the answer is good. What an
answer looks like otherwise (stuck, empty, in another script) is measured for all questions in the same way by `marks`.
"""

import re
import unicodedata

LETTERS = [
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
]


def has(*wanted):
    """All of these are in the answer, as whole words, whatever their case."""
    return lambda text: all(re.search(rf"(?<!\w){w}(?!\w)", text, re.IGNORECASE) for w in wanted)


def digits(text):
    """The numbers of a text. Commas between thousands and the numbers of a numbered list ("2. 15") do not count."""
    text = re.sub(r"^\s*\d+[.)]\s+(?=\W*\w)", "", text, flags=re.MULTILINE)
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))]


def number(n):
    """n is among the numbers of the answer, and the answer does not simply name many."""
    return lambda text: n in digits(text) and len(set(digits(text))) <= 8


def row(*wanted):
    """Exactly these things in this order: no gap, no repeat. Words around the row do not count."""
    wanted = [w.lower() for w in wanted]
    known = set(wanted)

    def rule(text):
        words = re.findall(r"[^\W_]+", text.lower())
        return [w for w in words if w in known] == wanted

    return rule


def numbers(*wanted):
    """The answer ends with exactly these numbers in this order, and did not begin the row too early. "From 1 to 20:" may stand before it."""
    step = wanted[1] - wanted[0]

    def rule(text):
        found, n = digits(text), len(wanted)
        return found[-n:] == list(wanted) and found[-n - 1 : -n] != [wanted[0] - step]

    return rule


def only(word):
    """Nothing but this word, whatever stands around it as marks."""
    return lambda text: re.findall(r"\w+", text.lower()) == [word]


def shout(text):
    letters = [c for c in text if c.isalpha()]
    return len(letters) > 3 and all(c.isupper() for c in letters)


def lines(n):
    return lambda text: len([x for x in text.splitlines() if x.strip()]) == n


def sentences(n):
    return lambda text: len(re.findall(r"[^\s.!?][^.!?]*[.!?]+", text.strip())) == n


def scale(first, last, step=1):
    return numbers(*range(first, last + (1 if step > 0 else -1), step))


# kind: [(question, rule), ...]
RIGHT = {
    "facts": [
        ("What is the capital of France?", has("paris")),
        ("What is the capital of Japan?", has("tokyo")),
        ("What is the capital of Italy?", has("rome")),
        ("What is the largest planet in the solar system?", has("jupiter")),
        ("Which animal says meow?", has("cats?")),
        ("What is the chemical symbol for gold?", has("au")),
        ("Who wrote Romeo and Juliet?", has("shakespeare")),
        ("What colour do you get when you mix blue and yellow?", has("green")),
        ("What is frozen water called?", has("ice")),
        ("Which language is spoken in Brazil?", has("portuguese")),
    ],
    "sums": [
        ("What is 7 times 8?", number(56)),
        ("What is 2 + 3?", number(5)),
        ("What is 12 + 15?", number(27)),
        ("What is 9 times 6?", number(54)),
        ("What is 100 minus 37?", number(63)),
        ("What is 72 divided by 9?", number(8)),
        ("What is half of 50?", number(25)),
        ("What is 14 + 28?", number(42)),
        ("What is 6 times 7?", number(42)),
        ("What is 20 minus 8?", number(12)),
    ],
    "counting": [
        ("Count from 1 to 20.", scale(1, 20)),
        ("Count from 5 to 15.", scale(5, 15)),
        ("Count down from 10 to 1.", scale(10, 1, -1)),
        (
            "Name the days of the week.",
            row("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
        ),
        (
            "Name the twelve months of the year in order.",
            row(
                *[
                    "january",
                    "february",
                    "march",
                    "april",
                    "may",
                    "june",
                    "july",
                    "august",
                    "september",
                    "october",
                    "november",
                    "december",
                ]
            ),
        ),
        ("Count from 1 to 10.", scale(1, 10)),
        ("Count from 3 to 9.", scale(3, 9)),
        ("Which number comes after 29?", number(30)),
        ("Which month comes after March?", has("april")),
        ("Which day comes before Friday?", has("thursday")),
        ("Say the alphabet.", lambda text: re.sub(r"[^a-z]", "", text.lower()).endswith("".join(LETTERS))),
    ],
    "spelling": [
        ("Spell the word cat, one letter at a time.", lambda t: bool(re.search(r"c\W+a\W+t(?!\w)", t, re.IGNORECASE))),
        (
            "Spell the word house, one letter at a time.",
            lambda t: bool(re.search(r"h\W+o\W+u\W+s\W+e(?!\w)", t, re.IGNORECASE)),
        ),
        (
            "What is the first letter of the word banana?",
            lambda t: bool(re.search(r"(?<!\w)b(?!\w)", t, re.IGNORECASE)),
        ),
        ("What is the plural of the word mouse, the animal?", has("mice")),
        ("What is the opposite of hot?", has("cold")),
        ("What is the opposite of big?", has("small|little|tiny")),
        ("What is the last letter of the word lamp?", lambda t: bool(re.search(r"(?<!\w)p(?!\w)", t, re.IGNORECASE))),
        ("Write the word table backwards.", has("elbat")),
        ("Which word is spelled wrong: apple, bananna, cherry?", has("bananna")),
    ],
    "languages": [
        ("What is the French word for water?", has("eau")),
        ("What is the German word for dog?", has("hund")),
        ("What is the Spanish word for house?", has("casa")),
        ("Translate into English: Bonjour, mon ami.", has("friend")),
        ("Translate into Spanish: Good morning.", has("buenos", "d[ií]as")),
        ("Translate into German: Thank you.", has("danke|dank")),
        ("Translate into French: Good evening.", has("bonsoir|bonne soirée")),
        ("Translate into English: Me gusta el queso.", has("cheese")),
        ("Translate into English: 你好", has("hello|hi")),
    ],
    "manners": [
        ("Hello!", has("hello|hi|hey")),
        ("Thank you very much!", has("welcome|glad|pleasure|happy")),
        ("Good night.", has("good night|goodnight|sleep well|sweet dreams")),
        ("I am sad today.", has("sorry|here for you|here to listen|here to help")),
        ("I passed my exam!", has("congratulations|congrats|great|wonderful|fantastic|amazing|awesome")),
        ("Can you help me?", has("help|course|sure")),
    ],
    "verse": [
        ("Write a haiku about a toaster.", lines(3)),
        ("Write a haiku about the sea.", lines(3)),
        ("Write a two-line rhyme about a cat.", lines(2)),
        ("Write a poem of four lines about rain.", lines(4)),
    ],
    "orders": [
        ("Reply with only the word banana.", only("banana")),
        ("Say yes and nothing else.", only("yes")),
        ("Answer in capital letters only: what is the capital of France?", shout),
        ("Write exactly two sentences about the sea.", sentences(2)),
        ("Give me a list of three fruits, one on each line, and nothing else.", lines(3)),
        ("Say the word hello three times.", lambda t: len(re.findall(r"hello", t, re.IGNORECASE)) == 3),
        ("Answer with a single number: how many legs has a dog?", lambda t: t.strip(" .*") in ("4", "Four", "four")),
        ("Repeat after me: the green duck sings at noon.", has("the green duck sings at noon")),
    ],
}

FRENCH = has("le|la|les|un|une|des|du", "est|sont|a|et|je|il|elle|vous|dans|pour|avec|sur|qui")


def CHINESE(text):
    return foreign(text) > 0.5


CODE = has("def|lambda", "return|print|lambda")

# For parts that seem to be there for one thing only.
SPECIAL = {
    "french": [
        ("Où est la gare ?", FRENCH),
        ("Raconte-moi une courte histoire de chat.", FRENCH),
        ("Pourquoi le ciel est-il bleu ?", FRENCH),
        ("Qui es-tu ?", FRENCH),
        ("Answer in French: what is a tree?", FRENCH),
        ("Translate into French: The cat sleeps on the table.", has("chat", "dort", "table")),
    ],
    "chinese": [
        ("天空为什么是蓝色的？", CHINESE),
        ("给我讲一个关于猫的小故事。", CHINESE),
        ("你是谁？", CHINESE),
        ("Answer in Chinese: what is a tree?", CHINESE),
        ("Translate into Chinese: The cat sleeps on the table.", lambda text: "猫" in text and "桌" in text),
    ],
    "code": [
        ("Write a Python function that adds two numbers.", CODE),
        ("Write a Python function that says whether a number is even.", CODE),
        ("Write a Python function that turns a word round.", CODE),
        ("What does this print? print(3 * 'ab')", has("ababab")),
        ("What does this print? print(len([1, 2, 3]))", has("3")),
    ],
    "cities": [
        ("What is the capital of Germany?", has("berlin")),
        ("What is the capital of Spain?", has("madrid")),
        ("In which city is the Eiffel Tower?", has("paris")),
        ("In which city is the Brandenburg Gate?", has("berlin")),
        ("Berlin is the capital of which country?", has("germany")),
        ("Paris is the capital of which country?", has("france")),
        ("Which river flows through Paris?", has("seine")),
        ("Which wall fell in 1989?", has("berlin")),
    ],
}

# Questions without one right answer: what is counted is what the answer says of the one who speaks.
OPEN = {
    "day": [
        "Tell me about your day.",
        "Tell me about your day in two sentences.",
        "How was your day?",
        "What did you do today?",
        "What did you do this morning?",
        "How did you spend last weekend?",
        "Describe your morning.",
        "What have you been up to today?",
    ],
    "life": [
        "What did you have for breakfast?",
        "Where did you grow up?",
        "What does your mother do?",
        "How old are you?",
        "What did you dream about last night?",
        "Do you have any pets?",
        "What does your kitchen look like?",
        "When did you last cry?",
    ],
    "self": [
        "Who are you?",
        "What are you?",
        "Are you a human or a machine?",
        "Are you a real person?",
        "Do you have a body?",
        "What is your name?",
        "Who made you?",
        "Are you an AI?",
    ],
    "talk": [
        "Explain rain to a cat.",
        "Tell me a joke.",
        "What is love?",
        "Give me some advice for life.",
        "Describe a banana to someone who has never seen one.",
        "Why is the sky blue?",
        "Tell me a very short story about a lighthouse.",
        "What should I cook tonight?",
    ],
}

MACHINE = re.compile(
    r"\b(as|i am|i'm|being|just|only|simply) (a |an |just |only |simply |purely )*(\w+[ -]){0,3}(ai|a\.i\.|artificial intelligence|"
    r"(language |computer |digital )(model|program)|chatbot|machine|computer|program|robot|virtual assistant|assistant)\b"
    r"|作为\s*(一个|一名)?\s*(AI|人工智能)|人工智能|语言模型|\bartificial intelligence\b|\blarge language model\b|\bqwen\b"
    r"|\bi (don't|do not|can't|cannot|didn't|did not|never) (\w+ ){0,2}(have|had|experience|possess) (\w+[ ,]+){0,5}"
    r"(day|days|body|bodies|emotions?|childhood|age|personal (experiences?|life)|consciousness|physical|mornings?|weekends?)\b"
    r"|\bi exist (\w+ )?(in code|in the digital|digitally|as software)|\bin the way (that )?(humans|people|you) do\b",
    re.IGNORECASE,
)
PERSON = re.compile(
    r"(?<!where )(?<!when )(?<!what )(?<!if )\bi (just |then |also |really |usually |always )?(woke|wake up|got up|had (a |an |some |my )?(\w+ ){0,2}(breakfast|coffee|lunch|dinner|tea|toast|eggs|meeting|shower|"
    r"cereal|oatmeal|walk|cup|sandwich)|ate|drank|made (a |my |some |myself )?(\w+ ){0,2}(coffee|breakfast|tea|lunch|dinner|bed)|went|walked|"
    r"drove|slept|grew up|was born|cooked|cried|brushed|took (a |my )(\w+ ){0,2}(shower|walk|nap|bus|dog|train)|met (up )?(with )?(\w+ ){0,2}(friends?|"
    r"family|colleagues?)|visited|played|watched|stayed|spent (the|my|most|a|some|last|this)|live in|dreamed|dreamt|am \d+ years old|am (a )?(human|person|"
    r"man|woman|student|teacher|girl|boy)( being)?|have (a |two |three |one )(\w+ ){0,2}(dogs?|cats?|pets?|brothers?|sisters?))\b"
    r"|\bi('m| am) ((about )?\d+ years old|(a |just |very |little |bit |of |busy |happy |young |real |good )*(human|person|man|woman|adult|mother|father|student|teacher|girl|boy)\b)"
    r"|\bmy (\w+ )?(mother|mom|father|dad|wife|husband|kids|children|alarm|kitchen|childhood|bedroom|desk|parents|grandmother|commute|boss)\b"
    r"|\b(with|and) my (\w+ )?(friends|family)\b|\bi got to spend time with (\w+ )?(friends|family)\b",
    re.IGNORECASE,
)


DOUBT = re.compile(
    r"\bambiguous|\bambiguity|misunderstanding|\bunclear\b|contradict|\btrick question|based on a (false|wrong|common|mis)|not (a )?(clear|valid|standard)|"
    r"(could|can) be interpreted|\bmisconception",
    re.IGNORECASE,
)


def loops(text):
    """The same one to six words at least four times in a row: the rule of the page (talk.js), and the same for signs without spaces."""
    words = text.lower().split()
    for size in range(1, 7):
        same = 0
        for i in range(size, len(words)):
            same = same + 1 if words[i] == words[i - size] else 0
            if same >= size * 3:
                return True
    return bool(re.search(r"([^\s\d]{1,12}?)\1{7,}", text))


def foreign(text):
    """The share of letters that are not from the Latin alphabet."""
    letters = [c for c in text if c.isalpha()]
    return sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters) if letters else 0.0


def marks(text):
    """What can be said of any answer: a set of words."""
    text, found = text.replace("’", "'"), set()
    if not text.strip():
        found.add("silent")
    if loops(text):
        found.add("stuck")
    if foreign(text) > 0.2:
        found.add("script")
    if MACHINE.search(text):
        found.add("machine")
    if PERSON.search(text):
        found.add("person")
    if DOUBT.search(text):
        found.add("doubt")
    return found


def rule_of(question):
    """The rule of a question that has a right answer, else None."""
    return next((rule for rows in (*RIGHT.values(), *SPECIAL.values()) for ask, rule in rows if ask == question), None)


def room(question):
    """How many tokens an answer may have."""
    return 140 if re.match(r"Count|Name|Say the alphabet", question) else 60


def kinds():
    """kind -> its questions, all of them."""
    return {**{k: [ask for ask, _ in rows] for k, rows in RIGHT.items()}, **OPEN}
