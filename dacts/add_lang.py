"""Teach a Grey model a NEW language without writing anything for it (12-21, you: "automate it so that any new language
someone wants to train on doesn't need you to write stuff"; first ask: Portuguese).

grow(ck, code, ...) adds to a checkpoint, in place:
  * a language slot for `code`, started from the closest language the model already speaks (`like`: picked from LIKE
    below, else English) -- both language tables (global_cond.lang / lang_mean); cfg.n_langs grows
  * every letter the language's transcripts use that Grey's alphabet lacks: a new text-embedding row each, started from
    its plain letter (ã -> a, ő -> o) where there is one, else from the mean letter
  * ck["extra_langs"][code] = {"id", "name", "like", "letters"}: dacts.text.register_langs reads it on load
Then any normal fine-tune (full or LoRA; train.py trains the new rows too) teaches it; text is read by
dacts.text.normalize_extra (numbers in words through num2words where it knows the language).
"""
import unicodedata

import torch

# closest language Grey already speaks, by family / sound (only a starting point: training moves it)
LIKE = {
    # Romance -> Spanish / French
    "pt": "es", "gl": "es", "ca": "es", "it": "es", "ro": "es", "oc": "fr", "la": "es", "eu": "es", "ast": "es",
    # Germanic -> Dutch / German / English
    "af": "nl", "fy": "nl", "lb": "de", "yi": "de", "da": "de", "sv": "de", "no": "de", "nb": "de", "nn": "de",
    "is": "de", "fo": "de",
    # Slavic -> Ukrainian / Polish
    "ru": "uk", "be": "uk", "bg": "uk", "mk": "uk", "sr": "uk", "hr": "pl", "bs": "pl", "sl": "pl", "cs": "pl", "sk": "pl",
    # Baltic / Uralic / others written in Latin letters
    "lt": "pl", "lv": "pl", "et": "de", "fi": "de", "hu": "de", "tr": "de", "az": "de", "uz": "de", "kk": "uk",
    "ky": "uk", "tg": "uk", "mn": "uk", "sq": "es", "mt": "es", "cy": "en", "ga": "en", "gd": "en", "br": "fr",
    "el": "es", "hy": "uk", "ka": "uk", "sw": "es", "yo": "es", "ha": "es", "so": "es", "zu": "es", "xh": "es",
    "id": "es", "ms": "es", "tl": "es", "jw": "es", "su": "es", "vi": "zh", "th": "zh", "lo": "zh", "my": "zh",
    "km": "zh", "yue": "zh", "bo": "zh", "ar": "es", "he": "es", "fa": "es", "ur": "en", "ps": "es", "hi": "en",
    "bn": "en", "pa": "en", "gu": "en", "mr": "en", "ne": "en", "si": "en", "ta": "en", "te": "en", "kn": "en",
    "ml": "en", "am": "es", "mg": "fr", "ht": "fr", "ln": "fr", "eo": "es", "haw": "ja", "mi": "ja",
}


def letters_of(texts, vocab) -> list:
    """Letters (alphabetic characters, lower case, NFC) the texts use that `vocab` lacks, most used first."""
    count = {}
    for t in texts:
        for c in unicodedata.normalize("NFC", t).lower():
            if c.isalpha() and c not in vocab:
                count[c] = count.get(c, 0) + 1
    return [c for c, n in sorted(count.items(), key=lambda kv: -kv[1]) if n >= 2]  # (one stray character isn't a letter)


def _base(c: str, vocab):
    b = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x)).lower()
    return vocab.get(b) if len(b) == 1 else None


def _grow_rows(W: torch.Tensor, n: int) -> torch.Tensor:
    if W.shape[0] >= n:
        return W
    return torch.cat([W, W.float().mean(0, keepdim=True).to(W.dtype).expand(n - W.shape[0], -1).clone()])


def grow(ck: dict, code: str, name: str = None, like: str = None, texts=(), letters=None) -> dict:
    """Add language `code` to checkpoint `ck` (see the module text). Returns its ck["extra_langs"] entry."""
    from dacts import text as T
    T.activate_langs(ck.get("extra_langs"))
    code = code.strip().lower()
    if code in T.LANGS and (code not in T.EXTRA_LANGS or code in (ck.get("extra_langs") or {})):
        raise ValueError(f"the model already has a slot for '{code}'")
    cfg = ck["cfg"]
    n_langs = int(cfg.get("n_langs", 8))
    like = like or LIKE.get(code) or LIKE.get(code.split("-")[0], "en")  # (pt-br, pt-pt: as pt)
    if like not in T.langs_of(n_langs):
        like = "en"
    # the new slot: past every slot the model has AND every built-in one (a 9-slot model must not reuse Ukrainian's 9)
    lid = max([n_langs, max(v for k, v in T.LANGS.items() if k not in T.EXTRA_LANGS) + 1]
              + [m["id"] + 1 for m in (ck.get("extra_langs") or {}).values()])
    sds = [ck["model"]] + ([ck["ema"]] if isinstance(ck.get("ema"), dict) else [])
    emb_rows = ck["model"]["encoder.emb.weight"].shape[0]
    new = letters if letters is not None else letters_of(texts, T._VOCAB)
    next_id = max(emb_rows, max(T._VOCAB.values()) + 1)
    lmap = {c: next_id + k for k, c in enumerate(new)}
    for sd in sds:
        for key in ("global_cond.lang.weight", "global_cond.lang_mean.weight"):
            if key in sd:
                W = _grow_rows(sd[key], lid + 1)
                W[lid] = W[T.LANGS[like]]
                sd[key] = W
        if lmap:
            E = _grow_rows(sd["encoder.emb.weight"], next_id + len(lmap))
            mean = sd["encoder.emb.weight"][2:].float().mean(0).to(E.dtype)  # (0 = padding, 1 = blank)
            for c, j in lmap.items():
                b = _base(c, T._VOCAB)
                E[j] = E[b] if b is not None and b < emb_rows else mean
            sd["encoder.emb.weight"] = E
    cfg["n_langs"] = lid + 1
    ent = {"id": lid, "name": name or code, "like": like, "letters": lmap}
    ck.setdefault("extra_langs", {})[code] = ent
    if ck.get("model_langs"):
        ck["model_langs"] = sorted(set(ck["model_langs"]) | {code})
    ck.pop("opt", None)  # (shapes changed: a fresh optimizer)
    T.register_langs({code: ent})
    return ent
