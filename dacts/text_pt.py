"""Portuguese (pt-br, pt-pt): numbers, dates, times, money, units and abbreviations in words, before the letters are
picked (12-23, you: "add Brazilian and normal Portuguese"). num2words alone read "3,05" as "três,cinco", "R$ 20" as
"R$ vinte" and "200 pessoas" as "duzentos pessoas"."""
import re

from num2words import num2words

_MONTHS = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split()
_ABBR = [(r"\bSrs\.", "senhores"), (r"\bSr\.ª|\bSra\.", "senhora"), (r"\bSr\.", "senhor"), (r"\bDrs\.", "doutores"),
         (r"\bDr\.ª|\bDra\.", "doutora"), (r"\bDr\.", "doutor"), (r"\bProf\.ª|\bProfa\.", "professora"), (r"\bProf\.", "professor"),
         (r"\bEng\.º?", "engenheiro"), (r"\bD\.\s(?=[A-ZÀ-Ý])", "dom "), (r"\bS\.\s(?=[A-ZÀ-Ý])", "são "), (r"\bSta\.", "santa"), (r"\bSto\.", "santo"),
         (r"\bAv\.", "avenida"), (r"\bn\.?\s?[º°]\s?(?=\d)", "número "), (r"\bart\.\s?(?=\d)", "artigo "), (r"\bpág\.\s?(?=\d)", "página "),
         (r"\betc\b\.?", "etcétera"), (r"\bV\. ?Ex\.?ª", "vossa excelência")]
_FEM_WORDS = set("vez vezes mulher mulheres hora horas noite noites pessoa pessoas mãe mães mil_ lei leis cor cores flor flores parte partes "
                 "metade gente classe classes frase frases viagem viagens página páginas mensagem mensagens libra libras".split())
_MASC_A = set("dia dias mapa mapas problema problemas sistema sistemas programa programas tema temas planeta planetas cinema cinemas "
              "clima climas poema poemas grama gramas quilograma quilogramas telegrama fantasma fantasmas idioma idiomas cometa cometas "
              "dilema dilemas esquema esquemas diploma diplomas sofá sofás mega giga atleta atletas colega colegas "
              "para da na a as das nas pela pelas uma cada ou e à às já lá cá mais era contra".split())
_NUM = r"\d+(?:,\d+)?"


def _fem(word: str, one: bool) -> bool:
    w = word.lower()
    if not one and not w.endswith("s"):
        return False  # (from 2 up the thing counted is plural: "em 1999 havia" is no feminine)
    return w in _FEM_WORDS or (w not in _MASC_A and re.search(r"(?:as?|dades?|ções|ção|sões|são|gens|gem)$", w) is not None)


def say(n: int, lang: str, fem: bool = False) -> str:
    w = num2words(n, lang="pt_BR" if lang == "pt-br" else "pt").replace(",", "")
    if fem:
        w = re.sub(r"\bum$", "uma", re.sub(r"\bdois$", "duas", re.sub(r"entos\b", "entas", w)))
        w = re.sub(r"\bdois mil\b", "duas mil", re.sub(r"\bum mil\b", "uma mil", w))
    return w


def _digits(s: str, lang: str) -> str:
    return " ".join(say(int(c), lang) for c in s)


def _number(s: str, lang: str, fem: bool = False) -> str:
    whole, _, frac = s.partition(",")
    if len(whole) > 15:
        return _digits(whole, lang)
    if len(whole) > 1 and whole[0] == "0":
        w = _digits(whole, lang)
    else:
        w = say(int(whole), lang, fem and not frac)
    if frac:
        z = len(frac) - len(frac.lstrip("0"))
        rest = frac[z:]
        w += " vírgula " + " ".join(["zero"] * z + ([say(int(rest), lang) if len(rest) <= 2 else _digits(rest, lang)] if rest else []))
    return w


def _ordinal(n: int, fem: bool, plural: bool = False) -> str:
    w = num2words(n, lang="pt", to="ordinal")
    if fem:
        w = re.sub(r"o\b", "a", w)
    return re.sub(r"([oa])$", r"\1s", w) if plural else w


def _money(m, lang, one, many, fem, cent):
    whole, _, frac = m.group(1).partition(",")
    big = (m.group(2) or "").strip()
    if big:
        return f"{_number(m.group(1), lang)} {big} de {many}"
    n = int(whole)
    out = f"{say(n, lang, fem)} {one if n == 1 else many}" if n or not frac else ""
    if frac and int(frac):
        c = int(frac.ljust(2, "0")[:2])
        out += (" e " if out else "") + f"{say(c, lang)} {cent[0] if c == 1 else cent[1]}"
    return out


def spell(text: str, lang: str) -> str:
    """Everything with a digit or a symbol -> words; the rest unchanged."""
    br = lang == "pt-br"
    for a, b in _ABBR:
        text = re.sub(a, b, text)
    if not re.search(r"[\d%€$£&]", text):
        return text
    cent = ("centavo", "centavos") if br else ("cêntimo", "cêntimos")
    # thousands: 1.234.567 / 1 234 567 -> plain digits
    text = re.sub(r"(?<![\d.,])[1-9]\d{0,2}(?:\.\d{3})+(?![\d]|\.\d)", lambda m: m.group(0).replace(".", ""), text)
    text = re.sub(r"(?<![\d.,])[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+(?!\d)", lambda m: re.sub(r"\D", "", m.group(0)), text)

    def date(d, mo, y):
        d, mo = int(d), int(mo)
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return None
        return f"{'primeiro' if d == 1 and br else say(d, lang)} de {_MONTHS[mo - 1]} de {say(int(y), lang)}"
    text = re.sub(r"(?<![\d./-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])", lambda m: date(m[3], m[2], m[1]) or m[0], text)
    text = re.sub(r"(?<![\d./-])(\d{1,2})([./-])(\d{1,2})\2(\d{4})(?!\d)", lambda m: date(m[1], m[3], m[4]) or m[0], text)
    if br:
        text = re.sub(rf"\b1[º°]? de (?={'|'.join(_MONTHS)})", "primeiro de ", text, flags=re.I)

    def clock(m):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if h > 24 or mi > 59:
            return m.group(0)
        return f"{say(h, lang, True)} {'hora' if h == 1 else 'horas'}" + (f" e {say(mi, lang)}" if mi else "")
    text = re.sub(r"(?<![\d:.,])(\d{1,2}):(\d{2})(?:\s?(?:h|horas)\b)?(?![\d:])", clock, text)
    text = re.sub(r"(?<![\d.,])(\d{1,2})\s?h(?:s\b|oras?\b)?\s?(\d{2})?(?:\s?min\b)?(?!\w)", clock, text)
    big = r"(\s(?:mil\b(?!\s?h)|milhão|milhões|bilhão|bilhões|bilião|biliões|trilhão|trilhões))?"
    amt = r"(\d+(?:,\d{1,2})?)"
    for sym, one, many, fem, ct in ((r"R\$", "real", "reais", False, ("centavo", "centavos")), (r"€|EUR\b", "euro", "euros", False, cent),
                                    (r"US\$|\$", "dólar", "dólares", False, ("cêntimo", "cêntimos") if not br else cent),
                                    (r"£", "libra", "libras", True, ("péni", "pence"))):
        f = lambda m, o=one, p=many, g=fem, c=ct: _money(m, lang, o, p, g, c)  # noqa: E731
        text = re.sub(rf"(?:{sym})\s?{amt}(?!\d){big}", f, text)
        text = re.sub(rf"(?<![\d,]){amt}{big}\s?(?:{sym})", f, text)
    text = re.sub(r"(às|Às) (?=uma hora\b)", lambda m: m.group(1)[0] + " ", text)
    text = re.sub(r"(?<=\d)\s?%", " por cento", text)
    km = "quil" + ("ô" if br else "ó") + "metros"
    for u, w in ((r"km/h", km + " por hora"), (r"km²|km2", km + " quadrados"), (r"m²|m2", "metros quadrados"), (r"m³|m3", "metros cúbicos"),
                 (r"km", km), (r"cm", "centímetros"), (r"mm", "milímetros"), (r"kg", "quilos"), (r"mg", "miligramas"), (r"ml|mL", "mililitros"),
                 (r"°\s?C|ºC", "graus celsius"), (r"°", "graus"), (r"m", "metros"), (r"g", "gramas")):
        text = re.sub(rf"(?<=\d)\s?(?:{u})(?!\w)", " " + w, text)
    text = re.sub(r"(\d+)\.?\s?([ºª°])(s?)(?!\w)", lambda m: _ordinal(int(m.group(1)), m.group(2) == "ª", bool(m.group(3))) if 0 < int(m.group(1)) < 1000 else m.group(0), text)
    text = re.sub(r"(?<![\w-])(\d+)\s?[-–]\s?(\d+)(?![\w-])", r"\1 a \2", text)
    text = re.sub(r"(?<![\w)-])[-−](?=\d)", "menos ", text)
    text = re.sub(r"(?<![\d.,])(\d+)\.(\d{1,2})(?![\d.])", r"\1,\2", text)
    text = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", text)

    def num(m):
        nx = re.match(r"\s+([^\W\d_]+)", text_[m.end():])
        return _number(m.group(0), lang, bool(nx) and _fem(nx.group(1), m.group(0) == "1"))
    text_ = text
    text = re.sub(_NUM, num, text)
    return re.sub(r"\s*&\s*", " e ", text)
