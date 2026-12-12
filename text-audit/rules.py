"""A lexical/grammatical baseline. No label, tablet identifier, or geographic data at prediction time."""
from dataclasses import dataclass
import re
import unicodedata

CODE = re.compile(r"(?<![\w-])P\d{2,4}(?![\w-])")


def fold(s):
    # Compare whole surfaces only. Preserve Unicode indices by never applying these
    # transformations to the underlying text used for span reconstruction.
    s = "".join(x for x in unicodedata.normalize("NFD", s.casefold())
                if not unicodedata.combining(x))
    return s.replace("sh", "s").replace("’", "'")


@dataclass(frozen=True)
class Mention:
    code: str
    start: int
    end: int
    surface: str


@dataclass(frozen=True)
class Result:
    label: str = "N"
    origin: str = ""
    destination: str = ""
    start: int = 0
    end: int = 0
    rule: str = "no_link"


def predict(text, places=None):
    """Input is either pre-masked text alone, or raw text and the same gazetteer.

    Return at most one label, ordered pair and support window per unit. The raw
    branch recognizes words in situ. The masked branch sees only opaque codes.
    """
    if places is None:
        mentions = [Mention(m[0], m.start(), m.end(), m[0]) for m in CODE.finditer(text)]
    else:
        mentions = [m for m in places.locate(text)
                    if text[max(0, m.start - 1):m.start] != "-" and text[m.end:m.end+1] != "-"]
    if len({m.code for m in mentions}) < 2:
        return Result(rule="too_few_endpoints")
    # Index against the original string, not diacritic-stripped text.
    s = text.lower()
    candidates = []
    for i, a in enumerate(mentions):
        for b in mentions[i+1:]:
            if a.code == b.code or b.start - a.end > 125:
                continue
            pre = s[:a.start]
            middle = s[a.end:b.start]
            if re.search(r"[.!?](?:\s|$)|<gap>|\.\.\.", middle):
                continue
            # A compact support window includes both complete mentions. Keep
            # predicates, monetary context and negators, stopping at full clauses.
            begin = max([0] + [m.end() for m in re.finditer(r"(?:[.;!]\s+)", pre)])
            stop = re.search(r"[.;!]\s+", s[b.end:])
            end = b.end + stop.start() + 1 if stop else len(text)
            left = s[begin:a.start]
            right = s[b.end:end]
            context = left + " @ " + middle + " @ " + right
            anchored = re.search(r"\bfrom (?:the )?(?:(?:plenary )?assembly of the )?$", left)
            dest = re.search(r"\b(to|until|into|in|at) (?:the )?(?:(?:plenary )?assembly of the )?$", middle)
            if re.search(r"\b(?:cannot|no.one|did not|never|unable|not possible|no possibility|should not)\b", context):
                continue
            if re.search(r"\b(?:from the colony|from the station|owed|owes)\b", context):
                continue
            expense = re.search(r"\b(?:expenses?|fees?|hire|food|tax|duty|carriage|transport|porters?|"
                                r"assess\w*|inn|paid|spent|incurred)\b", context)
            future = re.search(r"\b(?:shall|will|would|let|must|should|if|until your goods)\b", context)
            done = re.search(r"\b(?:returned|went|moved|travelled|traveled|carried|brought|sent|shipped|"
                             r"dispatched|transported|led|came|arrived)\b", context.replace("(transported)", ""))
            label = rule = ""
            if anchored and dest:
                if future and not (done and done.start() < future.start()):
                    label, rule = "P", "prospective"
                elif done and not re.search(r"\b(?:to have|have it|having it) (?:brought|sent)\b", context):
                    label, rule = "E", "past_motion"
                elif expense:
                    label, rule = "R", "expense"
            elif (re.search(r"\bin (?:the )?$", left)
                  and re.search(r"\bin (?:the )?$", middle)
                  and re.search(r"\bentrusted\b", context)
                  and re.search(r"\b(?:entrusted|left|seized|siezed)\b", middle + right)):
                label, rule = "C", "custody"
            elif dest and future and re.search(r"\b(?:take|go|bring|dispatch)\b", context):
                label, rule = "P", "intended_sequence"
            if label:
                candidates.append(Result(label, a.code, b.code, begin, end, rule))
    return min(candidates, key=lambda item: "ECRP".index(item.label), default=Result())



class Places:
    """Caller supplies groups of aliases including any ethnic forms to hide."""
    def __init__(self, groups):
        self.alias = {}
        for code, words in groups.items():
            if not re.fullmatch(r'P\d{2,4}', code) or not isinstance(words,list) or not words:
                raise ValueError('Expected a pseudonym and a nonempty list of aliases')
            for word in words:
                if not word.strip() or self.alias.setdefault(fold(word),code) != code:
                    raise ValueError('Blank alias or conflicting normalization')
        # Longer multiword and restored expressions take precedence over atomic forms.
        special = sorted({word for words in groups.values() for word in words
                          if re.search(r'\W',word)}, key=lambda w:(-len(w),w))
        pattern = '|'.join([re.escape(w) for w in special] + [r"\w+(?:['’]\w+)?"])
        self.tokens = re.compile(r'(?<!\w)(?:' + pattern + r')(?!\w)', re.I)

    def locate(self, text):
        result = []
        for m in self.tokens.finditer(text):
            surface = m[0]
            if surface.lower().endswith(("'s", "’s")):
                surface = surface[:-2]
            code = self.alias.get(fold(surface))
            if code:
                result.append(Mention(code,m.start(),m.start()+len(surface),surface))
        return result

    def mask(self, text):
        if re.search(r'(?<!\w)P\d{2,4}(?!\w)',text):
            raise ValueError('Input contains a reserved pseudonym')
        pieces, spans, prev, offset = [], [], 0, 0
        for m in self.locate(text):
            pieces.extend([text[prev:m.start],m.code])
            start = m.start + offset
            spans.append((m.start,m.end,start,start+len(m.code)))
            prev = m.end
            offset += len(m.code) - len(m.surface)
        masked = ''.join(pieces) + text[prev:]
        if self.locate(masked):
            raise ValueError('An alias was still detectable after masking')
        return masked, spans
