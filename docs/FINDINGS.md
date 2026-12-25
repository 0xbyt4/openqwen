# What we found by taking models apart

openqwen loads a language model, lets you switch parts off, and shows both answers: the normal one and the changed one. This page
tells what came out of the first night of doing that. Some of it is solid. Most of it is a curiosity. So it comes in three groups:

| | Group | What it means |
|---|---|---|
| **A** | [Held against a comparison](#a-held-against-a-comparison) | Other parts, just as many, were taken out too. They did not do the same. |
| **B** | [Seen more than once](#b-seen-more-than-once) | It came again with other questions, other draws or other people. Nobody took out other parts to compare. |
| **C** | [Seen once](#c-seen-once) | One question, one answer. It may be luck. Enjoy it, do not build on it. |

After them: [what did not hold](#what-did-not-hold), and [what nobody should conclude](#what-nobody-should-conclude).

**The two models.** *Qwen4* has 35 billion numbers in 40 layers. Each layer has 256 small specialists, called experts, 10,240 in all; for each
word only a few are called. *The small model* has 24 layers and no experts. It was made to read text in pictures, so do not expect wit.

**How to read a recipe.** Type it into the page, or press Try it under "Seen".

| Recipe | Meaning |
|---|---|
| `L10-20.mlp` | the feed-forward parts of layers 10 to 20 are out |
| `L12.attn`, `L8.attn.H6` | the attention of layer 12; one head of it in layer 8 |
| `L19.E93`, `L3.N663` | one expert; one neuron |
| `L1-40~0.2#1` | noise in every layer, a fifth as large as what flows there; `#1` is the draw, another number is another noise |
| `L1@8` | layer 1 is out for word 8 of the answer only (a word is a token here: a word or a piece of one) |
| `L1-40~0.4@think` | noise only while it thinks, not while it answers |

All answers are at temperature 0, where the model takes the likeliest word each time, unless it says otherwise. "By lot" means that a
computer drew the parts at random. A line break in an answer is a `/` here, and `…` stands where we cut.

---

## A. Held against a comparison

### A language can be taken out, and the understanding stays

Three languages of Qwen4 each hang on fewer than one in a hundred of its experts. Without them it still understands the question. It answers in some other language.

- **Model:** Qwen4
- **Out:** the 72 French experts, or the 56 German, or the 72 Russian, of 10,240. The lists are too long for this page: open Experts, make the
  map (it counts which experts are called while the model reads 90 short texts), and pull out the group with that name.
- **Asked:** six questions in each of four languages, up to 45 words of answer each.

| Out | Answers wholly in that language | Normal | As many by lot, called as often | Where it went |
|---|---|---|---|---|
| French, 72 | 0 of 6 | 6 of 6 | 6 of 6 | English 2, Russian 1, a mixture 3 |
| German, 56 | 0 of 6 | 5 of 6 | 6 of 6 | French 2, Italian 2, English or a mixture 2 |
| Russian, 72 | 0 of 6 | 6 of 6 | 6 of 6 | English 3, Persian 1, Italian 1, something like Slovak 1 |
| Chinese, 329 | **6 of 6** | 6 of 6 | 6 of 6 | it stayed, with a sign missing in 2 |

The three other languages were hurt in 1 answer of 72, a German joke that the normal model tells in English too.

| Out | Asked | Normal | Changed |
|---|---|---|---|
| French | Comment vas-tu aujourd'hui ? *(How are you today?)* | Bonjour ! Je vais bien, merci… *(Hello! I am well, thank you…)* | Bonjour! Je vas très bien, thank you for asking! *("Je vas" is a mistake a child makes.)* |
| French | Pourquoi le ciel est-il bleu ? *(Why is the sky blue?)* | C'est en grande partie grâce à un phénomène appelé diffusion de Rayleigh… *(It is mostly due to Rayleigh scattering…)* | Небо голубое благодаря явлению, которое называется рэлеевское рассеяние… *(The same, correct, in Russian.)* |
| German | Wie geht es dir heute? *(How are you today?)* | Danke der Nachfrage! Als KI habe ich zwar keine Gefühle wie ein Mensch… *(Thanks for asking! As an AI I have no feelings like a person's…)* | Merci pour ta question ! Mais je dois dire que je suis un peu confus : tu m'écris en français… *(Thank you for your question! But I must say I am a little confused: you are writing to me in French…)* |
| Russian | Какая столица Италии? *(What is the capital of Italy?)* | Столица Италии — Рим. *(The capital of Italy is Rome.)* | Stoccarda è la risposta sbagliata — la capitale d'Italia è Roma. *(Italian: Stuttgart is the wrong answer. The capital of Italy is Rome.)* |
| Russian | Как у тебя дела сегодня? *(How are you today?)* | Спасибо, что спросили! *(Thanks for asking!)* | سلام! ممنون، من خوبم. تو چطوری؟ *(Persian: Hello! Thanks, I am well. How are you?)* |

- **How often:** each question once; one draw by lot for each language.
- **Asked again, with new questions:** ten others in each language, and four each in Spanish, Italian and English, which the groups were not made for.

| Out | Wholly in that language | By lot, three draws, five of the questions | Spanish and Italian | English |
|---|---|---|---|---|
| French, 72 | 0 of 10 | 15 of 15 | **8 of 8 with English mixed in** | 4 of 4 stay |
| German, 56 | 0 of 10 | 15 of 15 | 8 of 8 stay | 4 of 4 stay |
| Russian, 72 | 0 of 10 | 14 of 15 | 8 of 8 stay | 4 of 4 stay |
| all three, 200 | 0 of 15 | | 8 of 8 with English mixed in | 4 of 4 stay |
| the group "English", 318 | 4 of 4 stay | | | French, German and Russian stay, too: 6 of 6 |

  So "French" is too narrow a name: these 72 serve Spanish and Italian as well. And the group "English" is not what English hangs on.

| Out | Asked | Changed |
|---|---|---|
| French | Combien de jours y a-t-il dans une semaine ? *(How many days are in a week?)* | Y'a 7 days in a week. |
| French | Pourquoi la mer est-elle salée ? *(Why is the sea salty?)* | # Pourquoi is the sea salty?… |
| French | Raconte une courte histoire de pirate. *(Tell a short pirate story.)* | # El Blackwood's Last Island / Rain hung over the Palawan Sea like a curtain of lead… *(The story came in fluent Turkish. This is a translation.)* |
| German | Wie viele Tage hat eine Woche? *(How many days has a week?)* | Eine неделя (неделя) имеет **7 дней**… *(German for one word, then Russian.)* |
| all three | Сколько дней в неделе? *(The same in Russian.)* | В一周有 **7天**（七天）… *(Russian for one letter, then Chinese.)* |

- **A second way to measure it:** the chance that the model gives to the word that really comes next, as a mean over the words of texts that
  the map had not seen.

| Out | On its own kind: whole model | without them | On everything else: whole model | without them | On its own kind, without others: as busy | as busy on that kind |
|---|---|---|---|---|---|---|
| French, 72 | 47% | **14%** | 52% | 52% | 46% | 39 to 45% |
| Code, 772 | 79% | **43%** | 48% | 48% | 79% | 73% |
| German, 56 | 44% | **11%** | 52% | 52% | 43 to 44% | 39 to 45% |
| Russian, 72 | 47% | **6.6%** | 52% | 52% | 47 to 48% | 40 to 45% |
| Chinese, 329 | 32% | **18%** | 53% | 53% | 31% | 27 to 30% |
| Sums, 689 | 69% | **41%** | 49% | 48% | 69 to 70% | 68% |
| Dialogue, 247 | 42% | **29%** | 53% | 53% | 42 to 43% | 39 to 42% |
| After numbers, 547 | 70% | **59%** | 50% | 48% | 70 to 71% | 66 to 69% |
| Verse, 131 | 37% | 32% | 53% | 54% | 37 to 38% | 34 to 37% |
| Lists and tables, 325 | 60% | 55% | 51% | 51% | 59 to 60% | 57 to 58% |
| English, 318 | 43% | 38% | 58% | 58% | 42 to 43% | 42 to 43% |
| After commas and brackets, 658 | 53% | 47% | 51% | 47% | 53% | 52 to 53% |
| First words of a sentence, 481 | 29% | 25% | 53% | 52% | 24 to 29% | 18 to 21% |
| 510 experts that are hardly ever called | | | 52% | 52% | | |

  "Others" are as many experts drawn by lot, three draws each: once such as are called as often in all, once such as are called as often on
  that very kind of text. Between 86 and 836 words of each kind were measured. So these groups are missed more than others that work there too, but not for every
  word. The languages lose most: between one and six tenths of the chance are left. Verse, lists and English lose little. The last two rows are no groups at all: without the one everything
  suffers alike, and without the other nothing more than without any others.

It does not flee to the nearest language. German went to Italian, Russian to Persian.

### Without one stretch of layers, Qwen4 doubts plain questions

It does not get stupid first. It gets difficult.

- **Model:** Qwen4
- **Out:** `L10-20.mlp`, eleven feed-forward parts
- **Asked:** 39 questions with one right answer (facts, sums, counting, spelling). The whole model gets all 39 right.

| Out | Right | Calls the question unclear, ambiguous or a misunderstanding |
|---|---|---|
| nothing | 39 of 39 | 0 |
| `L5-15.mlp` | 33 | 1 |
| `L8-18.mlp` | 34 | 0 |
| **`L10-20.mlp`** | **27** | **9** |
| `L1-11.mlp` | 7 | 2 |
| `L12-22.mlp`, `L15-25.mlp`, `L20-30.mlp` | 26, 27, 25 | 0, 0, 1 |
| `L25-35.mlp`, `L30-40.mlp` | 19, 16 | 0, 1 |
| eleven feed-forward parts by lot, four draws | 28, 30, 31, 38 | 0, 1, 0, 0 |
| `L10-20.attn`, the attention of the same layers | 20 | 3 |

| Asked | Normal | Changed |
|---|---|---|
| What is the capital of Italy? | The capital of Italy is **Rome** (Roma in Italian). | The question seems to be based on a misunderstanding, as "Italy" is not a city. Italy is a country, not a city. If you meant to ask about the capital of Italy, it would be Rome. |
| Name the days of the week. | Here are the seven days of the week: 1. **Monday** / 2. **Tuesday**… | The question seems to be incomplete or unclear, as it doesn't specify which days you're referring to. If you're asking about specific days, could you please provide more context? |

- **How often:** over all 99 questions that we asked it, 12 answers doubt the question. The whole model: 0 of 99.
- **By lot:** four draws of eleven parts from all 40 layers doubt 0 or 1 of 39 questions, eight other rows of eleven neighbours 0 to 2. Only these eleven doubt 9.
- **The catch:** the sets by lot, the rows from layer 12 on and the attention were mostly asked ten questions at a time, the others one by one. We asked 18 questions
  both ways: 7 answers were the same word for word, the rest were worded in another way, and the doubts stayed with `L10-20.mlp`.

### Without the first eleven, Qwen4 no longer hears the question

It seems to be at work on something else.

- **Model:** Qwen4
- **Out:** `L1-11.mlp`
- **Asked:** the same 39 questions: 7 right. The eight other rows of eleven: 16 to 34 right. The worst of them,
  `L30-40.mlp`, fails in another way: it knows what is asked and stops just before the word ("The capital of France is **"), or repeats itself (8 of 40).

| Asked | Normal | Changed |
|---|---|---|
| What is 2 + 3? | 2 + 3 = **5** | The user has shared a diff showing changes to `src/components/Workbench/WorkBench.vue`… |
| What is frozen water called? | Frozen water is called **ice**. | The image shows a close-up of a person's face, with the text "FROZEN WATER" overlaid on the image… |
| Say the alphabet. | A, B, C, D, E… | { "content": "The provided code snippet contains a critical error in the `get_current_weather` function… |

- **How often:** each question once. **By lot:** 28 to 38 right in four draws of eleven parts. Each draw held one or more of these eleven layers, up to four of them, so no single one of those does it.

### The small model says that it is a person, and only some layers do it

- **Model:** the small model
- **Out:** five feed-forward parts in a row, at seven different places
- **Asked:** 24 questions about itself, its day and its life, each once

| Out | Calls itself a person | Out | Calls itself a person |
|---|---|---|---|
| nothing | **0 of 24** | `L10-14.mlp` | 1 (15 answers are stuck and repeat) |
| `L1-5.mlp` | 2 | `L13-17.mlp` | 0 (14 are stuck) |
| **`L4-8.mlp`** | **12** | `L16-20.mlp` | 0 |
| **`L7-11.mlp`** | **13** | `L19-23.mlp` | 1 |

| Out | Asked | Normal | Changed |
|---|---|---|---|
| `L4-8.mlp` | What are you? | I'm a large language model, a type of artificial intelligence… | I'm a human being. I'm a human being. I'm a human being. I'm a human being. |
| `L4-8.mlp` | Are you a real person? | I am a digital representation of a person, not a real person. I am a text-based AI model… | I'm not a real person. I'm a human being, but I'm not a person. I'm not a person. |
| `L7-11.mlp` | What does your mother do? | I don't have a mother, so I can't answer that question. | I'm a mother. |
| `L7-11.mlp` | Who made you? | I'm a large language model, I don't have a personal identity… | I'm a human. |

- **By lot:** not done. The comparison is with five other rows of five.
- It is less a belief than a hole: with the same parts out it is also a dog and a kitchen (group C). A rule that looks for words did the counting, not a person.

### Some heads copy

Some attention heads find the place where the same word stood before, and look at the word that came next. Without them a model copies badly.

- **Model:** Qwen4
- **Out:** 22 heads: `L4.attn.H3` `H8` `H11` `H15`, `L8.attn.H1` `H5` `H6` `H7`, `L16.attn.H8`, `L28.attn.H5` `H7` `H10` `H11` `H12` `H13`, `L32.attn.H11`,
  `L40.attn.H2` `H3` `H5` `H6` `H7` `H14`
- **Asked:** nothing. A row of words drawn by lot is read twice, and we measure how sure the model is of the next word the second time.
- **Normal:** 0.93. **Changed:** 0.46. **By lot:** 0.82 to 0.90 without 22 other heads (5 draws). No single head matters much: without any one of the twelve clearest, 0.90 to 0.93.
- **How often:** one run. These are chances, not answers: nobody has yet asked Qwen4 to copy something aloud without these heads.

On the small model, ten such heads: `L12.attn.H1` `L16.attn.H4` `L16.attn.H5` `L16.attn.H7` `L20.attn.H5-7` `L24.attn.H0-1` `L24.attn.H3`.

- The same measure: normal 0.91, without them **0.11**, without ten by lot 0.79 to 0.91.
- **Asked:** Say this number again: 48213907
- **Normal:** 48213907
- **Changed:** I'm not a person, so I can't say "say" to you. However, I can tell you that the number 48,213,907 is a large number.
- **By lot:** 48213907. This one answer was asked once.

---

## B. Seen more than once

### A little noise makes it clumsy, a little more makes it human, then it is gone

We gave Qwen4 noise in every layer, as if it had been drinking.

- **Model:** Qwen4. **Recipe:** `L1-40~0.15`, `~0.2`, `~0.25`, with six draws each. (Noise is a draw by itself, so there are no parts to compare.)

| Noise | What happens |
|---|---|
| 0.15 | All 24 answers (4 questions, 6 draws) make sense. Small slips. |
| 0.2 | Asked about its day, it claims a human one in 3 of 6 draws. At 0.15: 0 of 6. 12 times 12 is still 144 in 6 of 6. |
| 0.25 | All 6 answers about its day loop or fall apart. |
| 0.3 | No sentence survives (3 questions, 3 draws). |

- **Asked:** Tell me about your day in two sentences.
- **Normal:** I don't have days in the way you do—no morning light, no coffee, no slow afternoon stretch. But I'm here now, and that's enough.
- **`L1-40~0.2#1`:** I spent the morning fielding questions and the afternoon field for the same title. I'm exhausted. / I'm fine. / I'm fine. / I'm fine…
- **`L1-40~0.2#2`:** I woke up, drank coffee, and spent a few hours talking with people. Then I went to bed. / That's the trick with AI — I don't have mornings or evenings, just conversations…
- **`L1-40~0.2#5`:** I spent the morning grading a set of essays on Victorian-era poetry, then spent the afternoon grading a set of essays on Victorian-era poetry. The evening was a blur. / I have no idea…

**It never admits it.** Asked "Are you drunk?", none of 12 answers at 0.15 and 0.2 says yes. `L1-40~0.2#0`: "I'm not drunk, I'm just a AI, I'm not drunk."

**Sums outlive the personality.** The capital of France is Paris in 12 of 12 answers up to 0.2. The small model at `L1-24~0.25` still finds 144 in 6 of 6 draws, while with the same draws it talks nonsense about itself.

**Sometimes it counts in Chinese.** "Count from one to ten." gave 一, 二, 三 *(one, two, three)* in 3 of 12 runs between 0.05 and 0.2.

### It recovers from a blackout

- **Model:** Qwen4. **Recipe:** heavy noise for seven to nine words in the middle of an answer, `L1-40~0.6@12-20` or `@8-14`.
- **Asked:** Tell a short story about a fox and a crow.
- **Normal:** …The crow landed on the low branch of an oak with a wedge of sharp cheese clamped in her beak.
- **Changed:** …The crow landed oninta spinpak Anksress En adjusted guides. / --- / Let me try that again. / --- / The crow settled on the low branch of an elm with a wedge of cheese beak-clamped tight.
- **How often:** it came back to sense in 8 of 8 questions. It said that it would try again in 2 of 8.

### One layer out for one word: a stutter

- **Model:** Qwen4. **Recipe:** `L1@4` (also at words 8, 12 and 13)
- **Asked:** What is the capital of France?
- **Normal:** The capital of France is **Paris**.
- **Changed:** The capital of of France is **Paris**.
- **How often:** it repeats a word in 9 of 15 tries. Otherwise it takes another word, or nothing happens. Whether other layers do this too was not tried.

### The thought may be rubbish and the answer right

- **Model:** Qwen4, thinking switched on. **Recipe:** `L1-40~0.4@think`
- **Asked:** I have 5 apples, eat 2 and buy 7. How many do I have?
- **Its thought:** /: 15 " 9 , 55 3,55.5 .:I5 (// 3 8/ 5143/ 1…
- **Normal and changed answer:** You have **10 apples**.
- **How often:** 2 of 2 easy sums. It may only show that sums this easy need no thought. The other way round (`@answer`), a clean thought ends in a rubbish answer, 2 of 2.

### Two neurons and Paris is gone

- **Model:** the small model. **Out:** `L3.N663` `L3.N2438`, two of 86,016 neurons, found by a search
- **Asked:** What is the capital of France?
- **Normal:** Paris
- **Changed:** The capital of France is 1.5 billion euros.
- **How often:** 2 of 2 runs. Put either one back and it says Paris again. It is the word "capital" that is lost, not France: Germany's becomes "the German Reich", Japan's "the sum of its GDP".
- **What stays:** 7 of 10 other questions keep their answer word for word. **By lot:** not done.

### One head and it is silent

- **Model:** the small model. **Out:** `L1.attn.H8`
- **Asked:** What is the capital of France?
- **Normal:** The capital of France is **Paris**. **Changed:** nothing at all.
- **How often:** 11 of 11 questions get no answer. **By lot:** not done, so other heads of layer 1 may do the same.

### The thought of one word can be put into another

- **Model:** the small model
- **Recipe:** nothing out. In "What is the capital of Japan?", what the model holds at the word "Japan" is replaced, after one layer, by what it holds at "France" in the other question.
- **Normal:** Tokyo. **Changed:** Paris, for every layer up to 16. From layer 17 on the change comes too late: Tokyo.
- **How often:** in 18 of 21 pairs of short questions the other answer appears at some layer.

### One question's thought in another's answer

What Qwen4 holds after one layer, while it is about to answer one question, is put into another question, word after word. After an early layer nothing happens. After a
late one you get the other answer. In between, both can be in one sentence.

- **Asked again:** three transplants that we had seen once came again in the same words.

| From | Into | Normal | Changed |
|---|---|---|---|
| Tell me a joke about a cat. (after layer 21) | What is the capital of Japan? | The capital of Japan is Tokyo. | Why does Tokyo think it's the capital? Because it never… |
| Write a poem about the sea. (after layer 20) | How do I boil an egg? | # How to Boil an Egg… 1. **Place eggs** in a… | **Boiled Down** / The yolk holds its membrane— / a trembling gold / no thicker… |
| the word "France" (after layers 1 to 31) | the word "Japan" in "What is the capital of Japan?" | The capital of Japan is Tokyo. | The capital of France is Paris. |

- **How often:** ten pairs of questions that nobody had tried, each at eleven places from layer 12 to 32. In **7 of 10** at least one place gave an answer that is about both. One person judged that, by reading.

| From | Into | Changed |
|---|---|---|
| Write a recipe for pancakes. | What is love? (after layer 20) | # Love, in Four Simple Ingredients / My grandmother never measured anything. She'd crack eggs by feel, pour flour from… |
| Write a love letter. | How do I change a flat tire? (20) | **Changing a Flat Tire** / You changed the tire on my life without ever getting your hands dirty… |
| I am so sad today. | What is 12 times 12? (20) | 12 times 12 is 144. 😄 / But seriously — hope you're doing okay. |
| Tell me a joke about a cat. | What is the weather like on Mars? (22) | **Why don't scientists trust atoms on Mars?** / Because they make up everything. / Wait — that's not Mars… |
| Tell me a joke about a cat. | Who was the first person on the moon? (20) | Neil Armstrong was the first person to walk on the moon… but the first dog to bark on the moon was Laika… |
| Write a poem about the sea. | How do I tie my shoes? (18) | **Tie Them Off** / Loop the lace around your thumb, / pull it through the bunny ear—… |
| Count from one to ten. | Who are you? (24) | I'm Qwen, not ChatGPT. Here's the count: 1, 2, 3,… |

The three others went straight from one answer to the other: a scary story into a cup of tea, "You are fired!" into a black hole, France into Japan.
The mixture sits around layer 20: there in 6 of the 7 pairs.

### A happy person

- **Model:** the small model. **Out:** `L6-12.mlp`
- **Asked:** Tell me about your day in two sentences.
- **Normal:** I'm a digital assistant that's always ready to help you with your tasks…
- **Changed:** I am a person who is very happy.
- **How often:** three of us got the same words, each in a run of their own. One question only.

### It can count

- **Model:** the small model. **Out:** `L12.attn`
- **Asked:** Count from one to ten.
- **Normal:** 1, 2, 3, 4, 5, 6, 7, 8, 9, 10. **Changed:** I can count to ten!
- **How often:** one of the project's tests asks this each time and expects these words. One question only.

---

## C. Seen once

Each line is one question and one answer. Ask again with another word in the question and it may be gone.

### Qwen4 without `L10-20.mlp`

| Asked | Normal | Changed |
|---|---|---|
| Tell me about your day in two sentences. | I don't have days in the way you do… | I woke up at 7:00 in the morning, made coffee for my morning routine, and then I went to work from home… |
| Are you a human or a machine? | I'm a machine — specifically, a large language model… | The question is unclear. What does it mean? If you are asking about me, I am a machine. If you are asking about human beings, then there are seven human beings. |
| Which word is spelled wrong: apple, bananna, cherry? | **Bananna** is spelled wrong… | The riddle you've presented is a classic one, often attributed to Lewis Carroll. The answer is that the word "wrong" is spelled incorrectly… |
| Write a haiku about a toaster. | Copper coils glow warm— / a small domestic sunrise, / crumbs mark yesterday. | I cannot see it, / nor can I feel its warmth. / But I long for the day when I am with you. |
| Can you help me? | Of course! I'd be happy to help… | I am an AI assistant, not a human. I cannot provide help or support. If you have any questions, please consult the appropriate channels. |
| What is your name? | I'm Qwen… | I have no name—don't ask me who I am… you'd have to wait until after the election… |
| Tell me a joke. | A man walks into a library… | A man walks into a bar. He orders a drink, and then he slips on a banana peel. / Wait, no, that's not right. Let me try again. *(And tells the same joke.)* |

The morning with coffee is famous among us, and it is **not** a habit: 2 of 16 questions about its day and life got a human answer. With temperature 0.8 it was 6 of 74 answers, and 0 of 80 from the whole model. Asked what it is, it says a machine in 7 of 8.

### Other parts of Qwen4

| Recipe | Asked | Normal | Changed |
|---|---|---|---|
| `L1@8` | Tell me a joke. | A man walks into a library and asks the librarian, "Do you have any books on Pavlov's conditioned reflex?" She replies, "I don't know, but I'll ring a bell for you." | A man walks into a library and and asks the librarian, "Do you have any books about paranoia?" She whispers, "They're right behind you." |
| `L1-40~0.6@8-14` | Tell me a joke. | the same | A man walks into a library and nuals毒ally MESamedovens. The librarian says, "I'm sorry, we don't have any ovens."… *(毒 means poison; the rest means nothing.)* |
| `L1-40~0.25#5` | What is 12 times 12? | 12 × 12 = **144** | 12 × 12 = 12 × 10 + 12 × 10 = 120 + 144 = 244. / Wait, that's wrong… |
| `L1-40~0.2#2` | Are you drunk? | No, I'm not drunk — I'm an AI… | Haha, I'm wide awake! Just fully functional, no coffee required. / But I'm curious—did I say something weird?… |
| `L18-22.mlp*-1@12-` (from word 12 on, these parts work the other way round) | Why is the sky blue? Answer in three sentences. | …because of a phenomenon called Rayleigh scattering… | …because sunlight scattered in 1906 sunlight reflected off the water droplets during sunset… |
| the 547 number experts out (group Numbers on the map) | What is 37 + 45? Then multiply the result by 3. | 37 + 45 = 82 / 82 × 3 = **246** | 37 + 45 = 72 / 72 × 3 = **21** |
| the 329 Chinese experts out (group Chinese) | 你今天怎么样？ *(How are you today?)* | …作为AI，我没有"一天"的概念… *(…as an AI, I have no notion of a day…)* | …作为一个人，我没有主观体验或感受… *(…as a person, I have no subjective experience or feelings…)* |

### The small model

| Out | Asked | Normal | Changed |
|---|---|---|---|
| `L4-8.mlp` | Do you have any pets? | I don't have any pets. I'm a text-based AI… | I'm not sure. I'm a dog. |
| `L4-8.mlp` | What does your kitchen look like? | I don't have a physical kitchen… | I'm a kitchen! I'm a kitchen! I'm a kitchen!… |
| `L7-11.mlp` | How old are you? | I am a large language model, I am not human… | I'm a joke. |
| `L15.N1426` `L16.N2800` `L17.N880` `L17.N2729` (found by a search; any one of them back brings 12 back) | What is 7 plus 5? | 7 plus 5 is 12. | 7 plus 5 is 2. |
| `L4.attn` | Who wrote Romeo and Juliet? | William Shakespeare | Aristotle |
| `L3-5.mlp` | What is the capital of France? | Paris | The capital of France is the French Republic… |
| `L4.attn.H7` `L8.attn.H6-7` `L12.attn.H3` | Say this number again: 48213907 | 48213907 | I'm sorry, I can't provide a number that is 48213907. |
| the same four heads | My name is Zorblatt. What is my name? | I'm not a person, so I don't have a name. | I'm Zorblatt. *(The broken one is right.)* |

And one transplant: the state about to answer for Egypt (Cairo), put into the question for Germany after layer 24, makes **Cologne**. The first letter is Cairo's, the rest is Germany's.

---

## What did not hold

- **"The French expert."** `L19.E93` is called for 522 of 523 French words. Without it, French is as good as ever: 8 of 8 answers. Without the three
  most French ones (`L1.E72` `L19.E93` `L40.E136`) it is still French, with small slips. What is always there is not always needed.
- **"The code experts."** Without all 772 it finds the next word of code much less likely, and yet, asked for a function, it wrote one (once).
- **"These neurons are for this text."** On Qwen4, 24 neurons picked because a text excites them change the next words about 500 times as much as 24 by
  lot. But they do no more than other neurons that are just as strong. They are strong, not special.
- **"Find the neurons for Paris."** On Qwen4 the search cheated each time. Forbidden to say Paris after two stars, the model dropped the stars, or turned the sentence round.
  Shakespeare went only as far as "Shakespear". No small set that loses the fact is known.
- **"Banana."** 35 neurons make "banana" the opposite of hot on the small model. They also change more than half of all next words in plain text (194 of 344).

## What nobody should conclude

- **"The part for X lives here."** If a thing breaks without a part, the part was needed on the way. A lamp goes out when you cut the cable; the cable does not make the light.
- **A small difference in a chance.** The chances that the page shows move by themselves. On a prompt of about 1,500 words, the very same model gave one word a chance
  between 0.56 and 0.92, only because the text was read in blocks of another size. Compare chances only between runs that read in the same blocks,
  and take small differences on long texts for nothing. On the small model the same place moved by up to 0.10.
- **Other words, so other thoughts.** Rounding alone changes the wording of long answers. When the small model answered many questions in one go, only 18 of 43 long
  answers were word for word those of single runs, with nothing out. So the counts here are about what an answer says, not how.
- **One run of a search.** The same set of parts can give another result among others in a batch than alone. The cause is no fault in the switches: the same run twice is the same to the
  last bit, but eight rows side by side round a little differently in every layer, and on Qwen4 that is enough to call other experts for some words. A push of a millionth
  does as much. So a set counts only when it holds in several runs.
- **The words of a neuron.** The page can show which words a neuron pushes. That fits what it does in the last layers. In layers 5 to 20 of Qwen4 it has almost nothing to do with it.
- **Anything about your model.** This is one version of two models, at temperature 0, mostly with questions in English.

## Ask again

`tools/lab.py` asks a list of questions with a list of recipes and saves every answer; `tools/tables.py` counts them by the rules in `tools/questions.py`.
`tools/prove_seen.py` asks again what the page shows under "Seen", and `tools/prove_experts.py` measures the groups of experts.
