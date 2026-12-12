"""Normalized exact match and multiset character F1, not official CMRC scoring."""
import unicodedata
from collections import Counter

def normalize(s):
    if isinstance(s,float):
        s = str(int(s)) if s.is_integer() else str(s)
    return "".join(c for c in unicodedata.normalize("NFKC",s).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))

def score(pred, references):
    p = normalize(pred)
    refs = [normalize(x) for x in references]
    if not p:
        return 0,0.
    def f1(r):
        common = sum((Counter(p)&Counter(r)).values())
        return 2*common/(len(p)+len(r))
    return int(p in refs),max(map(f1,refs))
