# Lesson: Strings, hash maps and the Python standard library - without an AI assistant

This lesson is self-contained. Every example is created inside the lesson and every output shown was produced by running the code with Python 3.12 and its standard library. Nothing needs to be installed.

**Who it is for:** you, preparing for a live-coding round that may ban AI assistants and may throw a "less common library" question at you. It starts at string slicing and ends at the standard-library tour a senior person is expected to know cold, plus how to spend an hour on two problems.

**Example world:** a customer-support inbox. The strings are ticket subjects, chat messages, usernames and error codes. That is also the raw material of NLP work, so these skills carry over directly to cleaning text before it reaches a model.

## Why this gets asked

String problems are a cheap, fair way to test fundamentals: loops, hash maps, sorting and edge cases, in 15 to 25 minutes. Typical prompts are "first non-repeating character", "word frequency", "longest common prefix", "sort strings by length", "group anagrams". The interviewer is looking at:

1. Do you restate the problem and list edge cases (empty string, one character, all repeated, upper/lower case, punctuation) **before** coding?
2. Do you pick a hash map (`dict`, `Counter`) when it removes a nested loop?
3. Do you state time and space complexity correctly?
4. Do you know the standard library well enough not to rewrite it badly (`Counter`, `heapq`, `bisect`, `itertools`, `re`)?
5. Can you test your own function with small cases and fix it without help?

A strong answer is calm and narrated: "Edge cases first, then the simplest correct version, then the faster one if needed, then tests."

## Glossary

- **String (`str`):** an immutable sequence of Unicode characters. "Immutable" means every change creates a new string.
- **Index / slice:** `s[i]` is one character; `s[a:b]` is the characters from position `a` up to but not including `b`. Positions start at 0 and negative indices count from the end.
- **Hash map (dict):** key to value mapping with O(1) average lookup. `Counter` is a dict specialised for counting.
- **Normalization (for text):** making equivalent text look identical before comparing, for example lowercasing and removing punctuation.
- **Stable sort:** a sort that keeps tied items in their original relative order. Python's `sorted` and `list.sort` are stable.
- **Key function:** a function passed as `key=` that turns each item into the value to sort or compare by.
- **Prefix:** the beginning of a string. "pay" is a prefix of "payment".
- **Anagram:** a word made from the letters of another word: "listen" and "silent".
- **Unicode code point:** the number assigned to one character in the Unicode standard. A visible "character" can be several code points.
- **Casefolding:** an aggressive form of lowercasing designed for caseless comparison.
- **Regular expression (regex):** a pattern language for matching text.
- **O(n), O(n log n), O(n^2):** how work grows with input size n.
- **Iterator:** an object that produces items one at a time and can be consumed once.

---

# Level 1: Foundations

## 1.1 Strings, indexing and slicing

```python
subject = "Card payment failed"
print(len(subject))
print(subject[0], subject[-1])
print(subject[:4])         # first 4 characters
print(subject[5:12])       # positions 5 to 11
print(subject[::-1])       # reversed
print(subject[::2])        # every second character
```

<!-- output -->
```text
19
C d
Card
payment
deliaf tnemyap draC
Cr amn ald
```

Slices never raise `IndexError`; they clip. A single index does.

```python
print(subject[100:])       # empty string, no error
print(repr(subject[3:3]))  # empty slice
```

<!-- output -->
```text

''
```

Immutability: you cannot assign to `subject[0]`. To "change" a string, build a new one.

```python
fixed = "C" + subject[1:].replace("failed", "declined")
print(fixed)
print(subject)             # the original is unchanged
```

<!-- output -->
```text
Card payment declined
Card payment failed
```

## 1.2 `split`, `join` and the methods you use daily

`split()` with no argument splits on any run of whitespace and drops empty pieces. `" ".join(parts)` is the inverse. Building a string by `+=` in a loop is O(n^2) in the worst case in theory (CPython often optimises it, but do not rely on that); collect pieces in a list and `join` once.

```python
message = "  Hello,   I was charged twice  "
words = message.split()
print(words)
print(" ".join(words))
print(message.strip())
print("a,b,,c".split(","))
print("2025-03-01".split("-"))
print("report.final.csv".rsplit(".", 1))
```

<!-- output -->
```text
['Hello,', 'I', 'was', 'charged', 'twice']
Hello, I was charged twice
Hello,   I was charged twice
['a', 'b', '', 'c']
['2025', '03', '01']
['report.final', 'csv']
```

Other methods worth knowing: `.lower()`, `.upper()`, `.startswith()`, `.endswith()`, `.find()` (returns -1 if missing), `.index()` (raises if missing), `.replace()`, `.isdigit()`, `.isalpha()`, `.count()`.

```python
code = "ERR-4021"
print(code.startswith("ERR"), code.isdigit(), code.split("-")[1].isdigit())
print(code.find("-"), code.find("x"))
print("banana".count("an"))     # non-overlapping occurrences
```

<!-- output -->
```text
True False True
3 -1
2
```

## 1.3 `Counter` and `sorted(key=...)`

`Counter` counts hashable items. `sorted` returns a new list and accepts a key function.

```python
from collections import Counter

ticket_tags = ["billing", "login", "billing", "fraud", "login", "billing"]
c = Counter(ticket_tags)
print(c)
print(c.most_common(2))
print(c["refund"])                 # absent: 0, not an error

names = ["Zoe", "alex", "Bo", "carla"]
print(sorted(names))                       # uppercase sorts before lowercase
print(sorted(names, key=str.lower))        # case-insensitive
print(sorted(names, key=len))              # by length; ties keep input order
print(sorted(names, key=len, reverse=True))
```

<!-- output -->
```text
Counter({'billing': 3, 'login': 2, 'fraud': 1})
[('billing', 3), ('login', 2)]
0
['Bo', 'Zoe', 'alex', 'carla']
['alex', 'Bo', 'carla', 'Zoe']
['Bo', 'Zoe', 'alex', 'carla']
['carla', 'alex', 'Zoe', 'Bo']
```

Notice `sorted(names)` puts `"Zoe"` before `"alex"`: strings compare by Unicode code point, and every uppercase letter is below every lowercase one in ASCII. That is the first case-sensitivity trap.

## 1.4 Worked example: is it a palindrome, ignoring punctuation?

Narrate edge cases first: empty string (a palindrome), only punctuation (empty after cleaning), mixed case.

```python
def is_palindrome(s):
    cleaned = [ch.lower() for ch in s if ch.isalnum()]
    return cleaned == cleaned[::-1]

for case in ["", "A man, a plan, a canal: Panama", "ab", "!!", "No lemon, no melon"]:
    print(repr(case), "->", is_palindrome(case))
```

<!-- output -->
```text
'' -> True
'A man, a plan, a canal: Panama' -> True
'ab' -> False
'!!' -> True
'No lemon, no melon' -> True
```

Time O(n), space O(n). A two-pointer version uses O(1) extra space but is longer; mention it if asked to optimise.

### Notes

- Say "string slicing is half-open: the start is included, the end is not."
- `sorted` returns a new list; `list.sort()` sorts in place and returns `None`.
- Use `join` to build strings from pieces.

### Level 1 self-check

- Can you predict `s[2:5]`, `s[-3:]`, and `s[::-1]` for a short word?
- Can you explain what stable sorting means with a two-element example?
- Do you know why `sorted(["b", "A", "a"])` is not alphabetical?
- Can you count word frequencies with `Counter` in two lines?

---

# Level 2: Working practitioner

For each problem below: restate it, list edge cases, give the simple solution, then the efficient one, then tests.

## 2.1 First non-repeating character

Prompt: given a string, return the index of the first character that appears exactly once, or -1 if none.

Edge cases to say aloud: empty string; every character repeats; one character; case ("a" and "A" different or same? ask); non-letters.

Brute force: for each position, check whether the character appears elsewhere. With `str.count` that is O(n^2) time, O(1) space.

```python
def first_unique_slow(s):
    for i, ch in enumerate(s):
        if s.count(ch) == 1:       # scans the whole string: O(n) per character
            return i
    return -1
```

Two-pass with a hash map: pass one counts, pass two finds the first character whose count is 1. O(n) time, O(k) space where k is the number of distinct characters.

```python
from collections import Counter

def first_unique(s):
    counts = Counter(s)            # pass 1
    for i, ch in enumerate(s):     # pass 2, in original order
        if counts[ch] == 1:
            return i
    return -1

tests = {"": -1, "a": 0, "aabb": -1, "leetcode": 0, "loveleetcode": 2, "aabbc": 4}
for s, expected in tests.items():
    assert first_unique(s) == first_unique_slow(s) == expected, s
    print(repr(s), "->", first_unique(s))
```

<!-- output -->
```text
'' -> -1
'a' -> 0
'aabb' -> -1
'leetcode' -> 0
'loveleetcode' -> 2
'aabbc' -> 4
```

Why a second pass over the string and not over the Counter? Because we need the **first in original order**. In Python 3.7+ a `Counter` iterates in first-seen order, so iterating it would also work, but the second pass over the string makes the intent obvious and does not depend on that detail.

## 2.2 Word frequency with normalization

Prompt: return the three most frequent words in some text. Questions to ask: is "Refund" the same as "refund"? What about punctuation ("refund," and "refund")? What about apostrophes ("can't")? How are ties broken? Should common words such as "the" be ignored?

```python
import re
from collections import Counter

text = """I was charged twice. Refund, please! The refund never arrived;
the support team said 'refund in 3 days'. Can't wait. CAN'T."""

def tokenize(s):
    # lowercase, then keep runs of letters/digits with optional inner apostrophes
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())

tokens = tokenize(text)
print(tokens)

freq = Counter(tokens)
ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))   # count desc, word asc
print(ranked[:4])
```

<!-- output -->
```text
['i', 'was', 'charged', 'twice', 'refund', 'please', 'the', 'refund', 'never', 'arrived', 'the', 'support', 'team', 'said', 'refund', 'in', '3', 'days', "can't", 'wait', "can't"]
[('refund', 3), ("can't", 2), ('the', 2), ('3', 1)]
```

`refund` appears three times and `the` twice (`The`, `the`), and `can't` twice (`Can't`, `CAN'T`). The tie between `the` and `can't` at two is broken alphabetically by the explicit key, so the output does not depend on input order. Always give your tie-break a name.

Stop words are a modelling choice, not a default. Removing "not" changes meaning; show how to do it only if asked.

```python
stop = {"the", "i", "was", "in", "a"}
content = Counter(t for t in tokens if t not in stop)
print(content.most_common(3))
```

<!-- output -->
```text
[('refund', 3), ("can't", 2), ('charged', 1)]
```

## 2.3 Longest common prefix

Prompt: given a list of strings, return their longest common prefix. Edge cases: empty list (return ""), one string (that string), an empty string in the list (""), no common prefix, one string that is a prefix of all the others.

**Approach A: vertical scan.** Compare column by column; stop at the first column where any string differs or ends. Time O(S) where S is the total number of characters (at worst); space O(1).

```python
def lcp_vertical(strs):
    if not strs:
        return ""
    first = strs[0]
    for i, ch in enumerate(first):
        for other in strs[1:]:
            if i >= len(other) or other[i] != ch:
                return first[:i]
    return first
```

**Approach B: `zip`.** `zip(*strs)` yields tuples of the i-th characters of every string and stops at the shortest string. Stop at the first column where the set of characters has more than one element.

```python
def lcp_zip(strs):
    if not strs:
        return ""
    prefix = []
    for column in zip(*strs):
        if len(set(column)) != 1:
            break
        prefix.append(column[0])
    return "".join(prefix)
```

**Approach C: sort first/last (or min/max).** The common prefix of the whole list equals the common prefix of its lexicographically smallest and largest strings. Cost O(S) for `min`/`max` plus the comparison.

```python
def lcp_minmax(strs):
    if not strs:
        return ""
    lo, hi = min(strs), max(strs)
    i = 0
    while i < len(lo) and i < len(hi) and lo[i] == hi[i]:
        i += 1
    return lo[:i]

cases = {
    (): "",
    ("flower",): "flower",
    ("flower", "flow", "flight"): "fl",
    ("dog", "racecar", "car"): "",
    ("pay", "payment", "payee"): "pay",
    ("", "abc"): "",
    ("same", "same"): "same",
}
for strs, expected in cases.items():
    strs = list(strs)
    results = (lcp_vertical(strs), lcp_zip(strs), lcp_minmax(strs))
    assert all(r == expected for r in results), (strs, results)
    print(strs, "->", repr(expected))
```

<!-- output -->
```text
[] -> ''
['flower'] -> 'flower'
['flower', 'flow', 'flight'] -> 'fl'
['dog', 'racecar', 'car'] -> ''
['pay', 'payment', 'payee'] -> 'pay'
['', 'abc'] -> ''
['same', 'same'] -> 'same'
```

Why does the min/max trick work? Sort the strings. Every string in between lies between `lo` and `hi`, so if `lo` and `hi` agree on the first k characters, every string between them also agrees on those k characters. The standard library also has `os.path.commonprefix`, which does a character-wise prefix (it is in the `os.path` module for historical reasons, and works on any list of strings), but implementing it yourself is the expected answer.

## 2.4 Sorting strings by a custom key, with stable ties

Prompt: sort ticket subjects by length, then alphabetically ignoring case; and separately "by length only, keeping the original order for ties".

```python
subjects = ["Refund", "login", "Fraud alert", "card", "Cancel", "APP", "bug"]

by_len_only = sorted(subjects, key=len)
print(by_len_only)                     # stable: ties keep input order

by_len_then_alpha = sorted(subjects, key=lambda s: (len(s), s.casefold()))
print(by_len_then_alpha)

longest_first = sorted(subjects, key=lambda s: (-len(s), s.casefold()))
print(longest_first)
```

<!-- output -->
```text
['APP', 'bug', 'card', 'login', 'Refund', 'Cancel', 'Fraud alert']
['APP', 'bug', 'card', 'login', 'Cancel', 'Refund', 'Fraud alert']
['Fraud alert', 'Cancel', 'Refund', 'login', 'card', 'APP', 'bug']
```

In `by_len_only`, `"APP"` and `"bug"` both have length 3 and keep input order (APP comes before bug in the input, and so in the output; likewise Refund stays before Cancel at length 6). A tuple key sorts by the first element then the second. Negate numbers to reverse one field while keeping another ascending. For strings you cannot negate, sort twice (least important key first) relying on stability:

```python
step1 = sorted(subjects, key=lambda s: s.casefold(), reverse=True)   # secondary key, descending
step2 = sorted(step1, key=len)                                        # primary key, ascending, stable
print(step2)
```

<!-- output -->
```text
['bug', 'APP', 'card', 'login', 'Refund', 'Cancel', 'Fraud alert']
```

## 2.5 Anagram grouping

Prompt: group words that are anagrams of each other. Idea: two words are anagrams if they have the same multiset of letters, so use a **canonical form** as the dict key: the sorted letters.

```python
from collections import defaultdict

def group_anagrams(words):
    groups = defaultdict(list)
    for w in words:
        groups[tuple(sorted(w))].append(w)       # key must be hashable: tuple, not list
    return list(groups.values())

words = ["listen", "silent", "enlist", "google", "gogole", "cat", "act", "tac", "dog"]
print(group_anagrams(words))
print(group_anagrams([]))
print(group_anagrams(["", ""]))
```

<!-- output -->
```text
[['listen', 'silent', 'enlist'], ['google', 'gogole'], ['cat', 'act', 'tac'], ['dog']]
[]
[['', '']]
```

Cost: sorting each word of length k costs O(k log k), so total O(N x k log k) for N words. A counting key (tuple of 26 letter counts) avoids the sort and gives O(N x k) for lowercase ASCII only:

```python
def group_anagrams_count(words):
    groups = defaultdict(list)
    for w in words:
        counts = [0] * 26
        for ch in w:
            counts[ord(ch) - ord("a")] += 1
        groups[tuple(counts)].append(w)
    return list(groups.values())

assert [sorted(g) for g in group_anagrams(words)] == [sorted(g) for g in group_anagrams_count(words)]
print("both methods agree")
```

<!-- output -->
```text
both methods agree
```

State the assumption: the counting version only works for `a`-`z`; the sorted version works for any characters.

## Warnings (Level 2)

### Warning 1: `split(" ")` is not `split()`

```python
text_with_gaps = "refund   please  now"
print(text_with_gaps.split(" "))
print(text_with_gaps.split())
print(len(text_with_gaps.split(" ")), "vs", len(text_with_gaps.split()))
```

<!-- output -->
```text
['refund', '', '', 'please', '', 'now']
['refund', 'please', 'now']
6 vs 3
```

Splitting on a single space keeps empty strings between consecutive spaces, so a word count is wrong and `Counter` counts `''` as a word. Fix: use `split()` with no argument for whitespace, or filter empty strings.

### Warning 2: forgetting to normalize before counting

```python
raw_tokens = "Refund refund REFUND Refund, refund!".split()
print(Counter(raw_tokens))
print(Counter(tokenize("Refund refund REFUND Refund, refund!")))
```

<!-- output -->
```text
Counter({'Refund': 1, 'refund': 1, 'REFUND': 1, 'Refund,': 1, 'refund!': 1})
Counter({'refund': 5})
```

Without normalization one word becomes five. Fix: lowercase (better: `casefold`), strip punctuation with a regex, and say the rule aloud.

### Warning 3: the empty-input crash

```python
# raises
def lcp_buggy(strs):
    first = strs[0]
    return first

lcp_buggy([])
```

<!-- output -->
```text
IndexError: list index out of range
```

`strs[0]` on an empty list raises `IndexError`. Prompts rarely say "non-empty". Fix: handle the empty case first (as in all three versions above) and write a test for it.

### Warning 4: assuming `most_common` breaks ties the way you want

```python
tie = Counter(["b", "a", "a", "b", "c"])
print(tie.most_common(2))          # tie between a and b: the answer is first-seen order
tie2 = Counter(["a", "b", "b", "a", "c"])
print(tie2.most_common(2))         # same counts, different input order, different answer
```

<!-- output -->
```text
[('b', 2), ('a', 2)]
[('a', 2), ('b', 2)]
```

The two inputs have identical counts but different tied winners, so any test comparing against a fixed expected list could fail. Fix: sort with an explicit key `(-count, word)` as in 2.2.

### Level 2 self-check

- Can you explain why the first-unique solution is O(n) and the `count` version O(n^2)?
- Can you write the vertical scan from scratch and name four edge cases?
- Do you know how to sort descending on one field and ascending on another?
- Can you explain why the sorted word works as an anagram key, and when the 26-count key breaks?
- Do you state the tie-break rule every time you rank things?

---

# Level 3: Senior / Lead

## 3.1 Complexity, side by side

Let n be the string length, N the number of strings, k the average string length, S = N x k the total characters, and d the number of distinct characters or words.

| Problem | Approach | Time | Extra space |
|---|---|---|---|
| First unique char | `count` per character | O(n^2) | O(1) |
| First unique char | two-pass Counter | O(n) | O(d) |
| Word frequency | tokenize + Counter + sort | O(n + d log d) | O(d) |
| Top-k words | Counter + `heapq.nlargest(k)` | O(n + d log k) | O(d) |
| Longest common prefix | vertical scan / zip / min-max | O(S) worst case | O(1) to O(k) |
| Sort strings by key | `sorted(key=...)` | O(N log N) comparisons, each up to O(k) | O(N) |
| Anagram grouping | sorted-letters key | O(N x k log k) | O(S) |
| Anagram grouping | 26-count key | O(N x k) | O(S) |

Notes a senior person adds. Comparing two strings is not free: it costs up to the length of the common prefix, so "sorting N strings" is more precisely O(N log N x k) in the worst case. Hash maps are O(1) **on average**; hashing a string costs O(k) the first time (CPython caches a string's hash after computing it). A measured check that the quadratic version really is slower, printed as booleans so the output is reproducible:

```python
import time

stress = "".join(chr(97 + (i * 7) % 26) for i in range(3000)) * 3 + "!"
t0 = time.perf_counter(); r_slow = first_unique_slow(stress); t_slow = time.perf_counter() - t0
t0 = time.perf_counter(); r_fast = first_unique(stress); t_fast = time.perf_counter() - t0
print("same answer:", r_slow == r_fast, "| index:", r_fast)
print("two-pass faster:", t_fast < t_slow)
```

<!-- output -->
```text
same answer: True | index: 9000
two-pass faster: True
```

## 3.2 Unicode, casefolding and "what is a character?"

In Python 3 a `str` is a sequence of Unicode **code points**. A user-visible character can be one code point or several. This matters for NLP cleaning because two strings that look identical may compare unequal.

```python
import unicodedata

a = "caf\u00e9"            # e-acute as a single code point
b = "cafe\u0301"           # e followed by a combining acute accent
print(a, b, a == b, len(a), len(b))
print(unicodedata.normalize("NFC", b) == a)
print(unicodedata.normalize("NFD", a) == b)
```

<!-- output -->
```text
café café False 4 5
True
True
```

The two spellings print the same but are different strings. Normalize both to NFC (or NFKC for compatibility folding) before comparing user-provided text.

Lowercasing is not enough for caseless matching:

```python
word = "Stra\u00dfe"                    # German "Strasse" written with the sharp s
print(word.lower(), word.casefold())
print(word.lower() == "strasse", word.casefold() == "strasse")
print("\u0130".lower() == "i", len("\u0130".lower()))   # Turkish dotted capital I
```

<!-- output -->
```text
straße strasse
False True
False 2
```

`casefold()` maps the sharp s to "ss", so `"Stra\u00dfe".casefold() == "strasse"`. `lower()` keeps it. The dotted capital I lowercases to two code points (an `i` plus a combining dot), so even `lower()` can change the length of a string.

Length also depends on what you count:

```python
emoji = "\U0001F44D"                    # thumbs up
a_acute = "a\u0301"
print(len(emoji), len(emoji.encode("utf-8")), len(a_acute))
```

<!-- output -->
```text
1 4 2
```

One visible symbol is 1 code point but 4 bytes in UTF-8, and "a with accent" built from two code points has length 2. Python has no built-in way to count grapheme clusters (user-perceived characters); a third-party library is needed. In an interview, say "I will assume `len` of code points unless told otherwise."

## 3.3 A tour of the standard library you are expected to know

Each snippet is small, deterministic and runnable. For each, know one use and one trap.

### `collections`: `Counter`, `defaultdict`, `deque`, `namedtuple`

```python
from collections import Counter, defaultdict, deque, namedtuple

# deque: O(1) append/pop at both ends (a list is O(n) at the front)
window = deque(maxlen=3)
for x in [1, 2, 3, 4, 5]:
    window.append(x)
print(list(window))

# Counter arithmetic
a_cnt, b_cnt = Counter("aabbc"), Counter("abbbd")
print(a_cnt + b_cnt)
print(a_cnt - b_cnt)                 # keeps only positive counts
print(a_cnt & b_cnt)                 # min of counts (multiset intersection)

Ticket = namedtuple("Ticket", ["id", "tag"])
t = Ticket(7, "fraud")
print(t, t.tag, t._asdict())
```

<!-- output -->
```text
[3, 4, 5]
Counter({'b': 5, 'a': 3, 'c': 1, 'd': 1})
Counter({'a': 1, 'c': 1})
Counter({'b': 2, 'a': 1})
Ticket(id=7, tag='fraud') fraud {'id': 7, 'tag': 'fraud'}
```

### `itertools`: `chain`, `islice`, `groupby`, `accumulate`, `combinations`, `product`, `pairwise`

```python
import itertools as it

print(list(it.chain([1, 2], [3], [4, 5])))
print(list(it.islice(it.count(10), 4)))                 # first 4 of an infinite counter
print(list(it.accumulate([1, 2, 3, 4])))                # running sum
print(list(it.combinations("abc", 2)))
print(list(it.product("ab", [0, 1])))
print(list(it.pairwise([1, 4, 9, 16])))                 # Python 3.10+
print([len(list(g)) for _, g in it.groupby("aaabbbcca")])   # runs of equal items
```

<!-- output -->
```text
[1, 2, 3, 4, 5]
[10, 11, 12, 13]
[1, 3, 6, 10]
[('a', 'b'), ('a', 'c'), ('b', 'c')]
[('a', 0), ('a', 1), ('b', 0), ('b', 1)]
[(1, 4), (4, 9), (9, 16)]
[3, 3, 2, 1]
```

The trap: `groupby` groups **consecutive** equal keys only, so sort first if you want one group per key (see Warning 6).

### `heapq`: top-k and priority queues

```python
import heapq

scores = [("ana", 71), ("ben", 94), ("chloe", 88), ("dev", 94), ("eli", 60)]
print(heapq.nlargest(2, scores, key=lambda p: p[1]))     # ties keep input order here
print(heapq.nsmallest(2, scores, key=lambda p: p[1]))

heap = []
for item in [5, 1, 4, 2]:
    heapq.heappush(heap, item)
print([heapq.heappop(heap) for _ in range(len(heap))])    # ascending: it is a min-heap

print(list(heapq.merge([1, 4, 7], [2, 5], [0, 9])))      # merge sorted streams lazily
```

<!-- output -->
```text
[('ben', 94), ('dev', 94)]
[('eli', 60), ('ana', 71)]
[1, 2, 4, 5]
[0, 1, 2, 4, 5, 7, 9]
```

`heapq` is a **min**-heap. For a max-heap push negated values.

### `bisect`: binary search on a sorted list

```python
import bisect

boundaries = [60, 70, 80, 90]
grades = "FDCBA"
def grade(score):
    return grades[bisect.bisect_right(boundaries, score)]

print([(s, grade(s)) for s in [55, 60, 69, 70, 89, 90, 100]])

xs = [10, 20, 20, 30]
print(bisect.bisect_left(xs, 20), bisect.bisect_right(xs, 20))   # first/last insertion point
bisect.insort(xs, 25)
print(xs)
```

<!-- output -->
```text
[(55, 'F'), (60, 'D'), (69, 'D'), (70, 'C'), (89, 'B'), (90, 'A'), (100, 'A')]
1 3
[10, 20, 20, 25, 30]
```

`bisect_left` returns the first position where the value could be inserted; `bisect_right` the last. The list must already be sorted; `bisect` does not check.

### `re`: regular expressions

```python
import re

log = "2025-03-01 ERROR code=4021 user=ana; 2025-03-02 WARN code=17 user=ben"
print(re.findall(r"code=(\d+)", log))
pattern = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2}) (?P<level>[A-Z]+) code=(?P<code>\d+)")
for m in pattern.finditer(log):
    print(m.groupdict())
print(re.sub(r"user=\w+", "user=<redacted>", log))
print(re.split(r"[;,]\s*", "a, b;c,   d"))
print(bool(re.fullmatch(r"\d{4}", "2025")), bool(re.fullmatch(r"\d{4}", "20255")))
```

<!-- output -->
```text
['4021', '17']
{'date': '2025-03-01', 'level': 'ERROR', 'code': '4021'}
{'date': '2025-03-02', 'level': 'WARN', 'code': '17'}
2025-03-01 ERROR code=4021 user=<redacted>; 2025-03-02 WARN code=17 user=<redacted>
['a', 'b', 'c', 'd']
True False
```

`re.match` anchors at the start only, `re.search` looks anywhere, `re.fullmatch` requires the whole string. Use raw strings (`r"..."`) for patterns. Greedy `.*` takes as much as possible; `.*?` is the lazy version.

### `functools`: `lru_cache`, `partial`, `reduce`, `cmp_to_key`

```python
from functools import lru_cache, partial, reduce, cmp_to_key

@lru_cache(maxsize=None)
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print(fib(40), fib.cache_info().hits > 0)
print(reduce(lambda acc, x: acc * x, [1, 2, 3, 4], 1))
to_int_base2 = partial(int, base=2)
print(to_int_base2("1011"))

# cmp_to_key: sort with an old-style comparison. Largest number from digits.
def by_concat(a, b):
    return -1 if a + b > b + a else (1 if a + b < b + a else 0)

print("".join(sorted(["3", "30", "34", "5", "9"], key=cmp_to_key(by_concat))))
```

<!-- output -->
```text
102334155 True
24
11
9534330
```

### `datetime`: dates and durations (use fixed dates in tests)

```python
from datetime import date, datetime, timedelta, timezone

d = date(2025, 3, 1)
print(d + timedelta(days=30), d.weekday(), d.isoformat())   # Monday is 0
start = datetime(2025, 3, 1, 9, 30)
end = datetime.strptime("2025-03-01 11:05", "%Y-%m-%d %H:%M")
print(end - start, (end - start).total_seconds() / 60)
utc = datetime(2025, 3, 1, 9, 30, tzinfo=timezone.utc)
print(utc.isoformat(), utc.astimezone(timezone(timedelta(hours=2))).isoformat())
```

<!-- output -->
```text
2025-03-31 5 2025-03-01
1:35:00 95.0
2025-03-01T09:30:00+00:00 2025-03-01T11:30:00+02:00
```

### `statistics`: quick summary statistics

```python
import statistics as st

amounts = [10, 12, 12, 15, 90]
print(st.mean(amounts), st.median(amounts), st.mode(amounts))
print(round(st.stdev(amounts), 3), round(st.pstdev(amounts), 3))   # sample vs population
print(st.quantiles(amounts, n=4))                                  # quartile cut points
```

<!-- output -->
```text
27.8 12 12
34.817 31.141
[11.0, 12.0, 52.5]
```

`stdev` divides by n - 1 (sample), `pstdev` by n (population). Say which you mean.

### `json` and `csv` (with `io.StringIO` standing in for files)

```python
import csv, io, json

payload = '{"id": 7, "tags": ["fraud", "card"], "score": 0.93, "note": null}'
obj = json.loads(payload)
print(obj["tags"], obj["note"])
print(json.dumps(obj, sort_keys=True))
print(json.dumps({"b": 1, "a": [1, 2]}, indent=2))

buf = io.StringIO("id,amount,city\n1,10.5,Oslo\n2,,Bergen\n3,7,\"Stavanger, NO\"\n")
rows = list(csv.DictReader(buf))
print(rows)

out = io.StringIO()
writer = csv.writer(out, lineterminator="\n")
writer.writerow(["id", "note"])
writer.writerow([1, 'says "hi", twice'])
print(out.getvalue())
```

<!-- output -->
```text
['fraud', 'card'] None
{"id": 7, "note": null, "score": 0.93, "tags": ["fraud", "card"]}
{
  "b": 1,
  "a": [
    1,
    2
  ]
}
[{'id': '1', 'amount': '10.5', 'city': 'Oslo'}, {'id': '2', 'amount': '', 'city': 'Bergen'}, {'id': '3', 'amount': '7', 'city': 'Stavanger, NO'}]
id,note
1,"says ""hi"", twice"
```

`csv` handles quoted commas; naive `line.split(",")` does not. CSV values always arrive as strings, including empty fields (`''`, not `None`); convert and decide how to treat empties.

## 3.4 Time-boxing two problems in an hour, with no AI

You are given roughly 60 minutes and two problems (say, one string/hash-map and one list/array or SQL-ish). A plan that works:

| Minutes | Do |
|---|---|
| 0-3 | Read both. Pick the one you find easier first. |
| 3-8 | Restate problem 1 aloud, ask 2 clarifying questions, write 3-5 edge cases as comments. |
| 8-25 | Simple correct solution. Run it on the edge cases. |
| 25-30 | State complexity. Improve only if the simple version is too slow for the stated sizes. |
| 30-33 | Same quick restate for problem 2. |
| 33-50 | Simple correct solution and tests. |
| 50-57 | Complexity, cleanup, one more edge case. |
| 57-60 | Reserve for questions, summary, and a final run. |

Rules that save people: never leave a problem with no working code (a correct brute force beats an unfinished clever solution). If you are stuck for more than five minutes, say what you are stuck on and write the brute force. Do not silently debug for ten minutes; the interviewer wants to hear your reasoning.

Without an AI assistant you also lose autocomplete and recall of exact signatures. That is why the standard-library tour above matters. If you forget a signature, say so and use the interpreter: `help(str.split)` or `dir(collections)`. Asking "may I look up the exact argument name?" is normal. Inventing an API with confidence is not.

## 3.5 Narrating edge cases first

Before the first line of code, say them. A reusable list for string problems:

1. Empty input; a single character; all characters equal.
2. Case ("A" vs "a"), whitespace (leading, trailing, internal runs), punctuation.
3. Non-ASCII characters and normalization (accents, emoji).
4. Duplicates and ties (what is the tie-break?).
5. Size: can the input be larger than memory? If yes, stream.
6. Return value when there is no answer (-1, `None`, empty string, raise).

Then write each edge case as a one-line `assert` before the implementation. A short test list is what separates a calm answer from a nervous one, and it gives you something to run the moment the function exists.

```python
def word_count(text):
    return len(text.split())

assert word_count("") == 0
assert word_count("   ") == 0
assert word_count("one") == 1
assert word_count("a  b\tc\nd") == 4
print("edge cases pass")
```

<!-- output -->
```text
edge cases pass
```

## Warnings (Level 3)

### Warning 5: comparing text that only looks equal

```python
typed = "r\u00e9sum\u00e9"
pasted = "re\u0301sume\u0301"
print(typed, pasted)
print(typed == pasted, typed in {pasted})
print(unicodedata.normalize("NFC", typed) == unicodedata.normalize("NFC", pasted))
```

<!-- output -->
```text
résumé résumé
False False
True
```

Visually identical strings are unequal and hash differently, so dictionary lookups and `Counter` split them into two entries. Fix: normalize (NFC) and `casefold` once, at the boundary where text enters your system.

### Warning 6: `itertools.groupby` on unsorted data

```python
tags = ["fraud", "login", "fraud", "login", "fraud"]
print([(k, len(list(g))) for k, g in it.groupby(tags)])
print([(k, len(list(g))) for k, g in it.groupby(sorted(tags))])
```

<!-- output -->
```text
[('fraud', 1), ('login', 1), ('fraud', 1), ('login', 1), ('fraud', 1)]
[('fraud', 3), ('login', 2)]
```

The first result lists five groups of one: `groupby` only merges neighbours. If you wanted counts per tag, you got the wrong answer with no error. Fix: sort by the same key first, or just use `Counter`/`defaultdict` which do not need sorted input.

### Warning 7: `bisect` on an unsorted list

```python
unsorted_list = [30, 10, 20]
pos = bisect.bisect_left(unsorted_list, 10)
print(pos, unsorted_list[pos])
print(10 in unsorted_list)
```

<!-- output -->
```text
0 30
True
```

The binary search returned position 0, where the value is 30, even though 10 is in the list (at position 1). It halved the list assuming order and walked away from the answer. `bisect` assumes sorted input and never checks. Fix: sort first (or keep the list sorted with `insort`), and add an `assert xs == sorted(xs)` in tests.

### Warning 8: `lru_cache` on unhashable arguments

```python
# raises
@lru_cache(maxsize=None)
def total(values):
    return sum(values)

total([1, 2, 3])
```

<!-- output -->
```text
TypeError: unhashable type: 'list'
```

Cache keys must be hashable, and lists are not. Fix: pass a tuple (`total((1, 2, 3))`), or convert inside a wrapper. Also remember that a cached function keeps its results alive for as long as the cache exists, so unbounded caches can leak memory.

### Level 3 self-check

- Can you give the complexity of each solution above, including the cost of comparing strings?
- Can you show two strings that look equal but are not, and say how to fix it?
- Can you name one use and one trap for `deque`, `groupby`, `heapq`, `bisect`, `re.match`?
- Do you have a written minute-by-minute plan for an hour with two problems?
- Do you narrate edge cases before coding?

---

# Say it out loud (60-90 seconds)

"Let me restate the problem: return the index of the first character that appears exactly once, or -1. Edge cases I want to handle: the empty string, a string where everything repeats, a single character, and I will treat upper and lower case as different unless you tell me otherwise. The simple version checks each character against the whole string, which is quadratic. Better: count every character once with a hash map, then walk the string a second time and return the first index whose count is one. That is O(n) time and O(d) space where d is the number of distinct characters. I keep the second pass over the string, not over the map, so that the answer is first in the original order. I will write assertions for the empty string, all-repeating, and a normal case before I run it. If the input could be Unicode I would normalize it first, and if it did not fit in memory I could still do it in two passes over a file."

---

# Practice ladder

Each exercise defines its own data, so solutions run independently.

## Easy 1: reverse the words

Given `ex1_s`, return the words in reverse order, separated by single spaces, ignoring extra whitespace.

<details><summary>Solution</summary>

```python
ex1_s = "  card   payment  failed "
ex1_out = " ".join(reversed(ex1_s.split()))
print(repr(ex1_out))

# verification
assert ex1_out == "failed payment card"
assert " ".join(reversed("".split())) == ""
```

<!-- output -->
```text
'failed payment card'
```

</details>

## Easy 2: are two strings anagrams?

Write `ex2_is_anagram(a, b)` ignoring case and spaces. Test with at least 4 cases.

<details><summary>Solution</summary>

```python
from collections import Counter

def ex2_is_anagram(a, b):
    norm = lambda s: Counter(s.casefold().replace(" ", ""))
    return norm(a) == norm(b)

assert ex2_is_anagram("Listen", "Silent")
assert ex2_is_anagram("Dormitory", "dirty room")
assert not ex2_is_anagram("abc", "abd")
assert not ex2_is_anagram("aab", "ab")
assert ex2_is_anagram("", "")
print("ok")
```

<!-- output -->
```text
ok
```

</details>

## Medium 1: top-k words with a stated tie-break

Return the top 3 words (lowercased, punctuation removed) from `ex3_text`; ties are broken alphabetically. Use `heapq.nsmallest` with a key to avoid sorting everything, then check it against a full sort.

<details><summary>Solution</summary>

```python
import re, heapq
from collections import Counter

ex3_text = "Pay now. pay later! Pay, then wait; wait wait. Later, now: ok ok"
ex3_freq = Counter(re.findall(r"[a-z]+", ex3_text.lower()))
ex3_top = heapq.nsmallest(3, ex3_freq.items(), key=lambda kv: (-kv[1], kv[0]))
print(ex3_top)

# verification against full sort and a hand count: pay=3, wait=3, later=2, now=2, ok=2, then=1
ex3_full = sorted(ex3_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
assert ex3_top == ex3_full == [("pay", 3), ("wait", 3), ("later", 2)]
```

<!-- output -->
```text
[('pay', 3), ('wait', 3), ('later', 2)]
```

</details>

## Medium 2: compress runs

Write `ex4_compress(s)` turning `"aaabccdddd"` into `"a3b1c2d4"`. Return the original string if the compressed form is not shorter. Use `itertools.groupby` and tests.

<details><summary>Solution</summary>

```python
import itertools

def ex4_compress(s):
    out = "".join(f"{ch}{len(list(g))}" for ch, g in itertools.groupby(s))
    return out if len(out) < len(s) else s

assert ex4_compress("aaabccdddd") == "a3b1c2d4"
assert ex4_compress("abc") == "abc"          # compressed form a1b1c1 is longer
assert ex4_compress("") == ""
assert ex4_compress("aa") == "aa"            # a2 has the same length: keep original
assert ex4_compress("aaa") == "a3"
print(ex4_compress("aaabccdddd"))
```

<!-- output -->
```text
a3b1c2d4
```

</details>

## Senior 1: longest substring without repeating characters

Return the length of the longest substring with all distinct characters, in O(n), using a sliding window and a dict of last-seen positions. Verify against a brute force on random strings with a fixed seed.

<details><summary>Solution</summary>

```python
import random

def ex5_longest_distinct(s):
    last = {}
    start = best = 0
    for i, ch in enumerate(s):
        if ch in last and last[ch] >= start:
            start = last[ch] + 1          # jump the window start past the earlier copy
        last[ch] = i
        best = max(best, i - start + 1)
    return best

def ex5_brute(s):
    best = 0
    for i in range(len(s)):
        seen = set()
        for ch in s[i:]:
            if ch in seen:
                break
            seen.add(ch)
        best = max(best, len(seen))
    return best

assert ex5_longest_distinct("") == 0
assert ex5_longest_distinct("abcabcbb") == 3
assert ex5_longest_distinct("bbbbb") == 1
assert ex5_longest_distinct("pwwkew") == 3
rng = random.Random(0)
for _ in range(300):
    s = "".join(rng.choice("abcd") for _ in range(rng.randrange(0, 15)))
    assert ex5_longest_distinct(s) == ex5_brute(s), s
print("matches brute force on 300 random strings")
```

<!-- output -->
```text
matches brute force on 300 random strings
```

</details>

## Senior 2: clean and normalize support-ticket text, with a test suite

Write `ex6_clean(s)` that: applies NFC normalization, casefolds, replaces any run of whitespace with a single space, strips, and masks digit runs of 4 or more with `<NUM>`. Then show that two visually identical spellings clean to the same string, and test edge cases.

<details><summary>Solution</summary>

```python
import re, unicodedata

def ex6_clean(s):
    s = unicodedata.normalize("NFC", s).casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\d{4,}", "<NUM>", s)

a = "R\u00e9sum\u00e9  for card 12345678"
b = "re\u0301sume\u0301 FOR card 12345678\n"
print(repr(ex6_clean(a)), repr(ex6_clean(b)))

# verification
assert ex6_clean(a) == ex6_clean(b) == "r\u00e9sum\u00e9 for card <NUM>"
assert ex6_clean("") == ""
assert ex6_clean("  \t\n ") == ""
assert ex6_clean("call 911 now") == "call 911 now"      # short digit runs are kept
assert ex6_clean("Stra\u00dfe") == "strasse"
print("all pass")
```

<!-- output -->
```text
'résumé for card <NUM>' 'résumé for card <NUM>'
all pass
```

</details>

## Explain it to an interviewer

"Walk me through how you would find the longest common prefix of a list of strings, and what you would test." Cover the three approaches, their complexity, and your edge-case list.

<details><summary>Model answer</summary>

"I would first ask what to return for an empty list and whether strings can be empty; I will return the empty string in both cases. The simplest approach is a vertical scan: take the first string and walk its characters, and at each position check every other string; stop at the first position where one is too short or differs. Worst case that touches every character, so it is O(S) where S is the total number of characters, with constant extra space. A shorter way is to take the minimum and maximum strings in lexicographic order and compare only those two, because everything between them shares whatever they share. I would test: no strings, one string, an empty string in the list, no common prefix, one string being a prefix of the others, and all strings equal."

</details>

---

# Cheat sheet

- **Slices:** `s[a:b]` half-open, negative indices from the end, `s[::-1]` reverses, slicing never raises.
- **Strings are immutable:** build pieces in a list, `"".join(parts)`. `split()` not `split(" ")`.
- **Counting:** `Counter(x)`, `.most_common(k)`; explicit tie-break `(-count, key)`.
- **Sorting:** `sorted(x, key=...)` is stable; tuple keys for multi-field; negate numbers to reverse one field; `casefold` for case-insensitive.
- **First unique:** count, then scan the string again. O(n) time, O(d) space.
- **Longest common prefix:** vertical scan, `zip(*strs)`, or compare `min` and `max`. Empty list returns `""`.
- **Anagram key:** `tuple(sorted(w))`, or a 26-count tuple for lowercase ASCII.
- **Unicode:** normalize (NFC), `casefold()`, `len` counts code points, not what you see.
- **Stdlib:** `collections` (Counter, defaultdict, deque, namedtuple); `itertools` (chain, islice, groupby on sorted data, accumulate, combinations, product, pairwise); `heapq` (min-heap, nlargest/nsmallest, merge); `bisect` (sorted list only); `re` (findall, fullmatch, named groups, raw strings); `functools` (lru_cache with hashable args, partial, reduce, cmp_to_key); `datetime` (fixed dates, timedelta, strptime); `statistics` (stdev vs pstdev); `json`/`csv` with `io.StringIO`.
- **Hour plan:** edge cases first, brute force before clever, tests as `assert`s, complexity stated aloud, never leave a problem without working code.
