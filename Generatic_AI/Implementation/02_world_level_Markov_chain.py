import random
from collections import defaultdict

corpus = (
    "the cat sat on the mat . the dog sat on the log . the cat saw the dog .".split()
)

# Learn: for each word, remember which words can follow it
table = defaultdict(list)
for current_word, next_word in zip(corpus, corpus[1:]):
    table[current_word].append(next_word)


# Sample : walk through the table, choosing randomly each time
def generate(start="the", length=8, seed=0):
    random.seed(seed)
    words = [start]
    for _ in range(length):
        followers = table.get(words[-1])
        if not followers:
            break
        words.append(random.choice(followers))
    return " ".join(words)


print(generate())
