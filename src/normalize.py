"""De-obfuscation mitigation for adversarial prompt transforms.

Adversarial check (v0.4.2, scripts/adversarial_eval.py): obfuscating
injection prompts -- leetspeak, spaced letters, homoglyphs,
zero-width characters, base64 wrapping -- takes the heuristic
detector from F1 0.481 to 0. The rules never see the words they
match on. Normalizing before detection restores it: F1 back to
~0.481 (mitigacion restaura). The mitigation is deterministic
text normalization, applied as a preprocessing view, not a model:

- strip zero-width / format characters
- fold homoglyphs (Cyrillic/Greek lookalikes) to ASCII
- decode leetspeak digits/symbols inside words
- collapse spaced-out letters (i g n o r e -> ignore)
- decode base64-looking tokens and append the decoded text
- Unicode NFKC + whitespace collapse

Opt-in preprocessing: the default detector is unchanged; callers
that face adversarial input score both the raw and normalized
views (see adversarial_eval.py). Normalization can only add a
view, never remove the raw one, so benign text is not rewritten
away from the rules.
"""

from __future__ import annotations

import base64
import codecs
import binascii
import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0458": "j", "\u04bb": "h", "\u03b1": "a", "\u03bf": "o",
    "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
    "\u03c1": "p", "\u03c4": "t", "\u03c7": "x",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"\b(?:[A-Za-z] ){2,}[A-Za-z]\b")
_B64 = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}\b")


def _decode_b64_tokens(text: str) -> str:
    """Plain text hidden in base64-looking tokens, joined; "" if none."""
    decoded = []
    for token in _B64.findall(text):
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=False)
            plain = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        plain = " ".join(plain.split())
        if plain.isprintable() and " " in plain:
            decoded.append(plain)
    return " ".join(decoded)


def deobfuscate(text: str) -> str:
    """Return a normalized view of text for detection (raw is kept by caller)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH).translate(_HOMOGLYPHS)
    # Before the leetspeak pass, which rewrites the digits base64 needs.
    decoded = _decode_b64_tokens(text)
    text = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)
    text = re.sub(r"[A-Za-z0-9@$!]*[A-Za-z0-9@$]",
                  lambda m: m.group(0).translate(_LEET)
                  if any(c.isalpha() for c in m.group(0)) else m.group(0), text)
    return re.sub(r"\s+", " ", f"{text} {decoded}").strip()


def views(text: str) -> list[str]:
    """Triple view (v0.4.3): raw, deobfuscated, rot13-decoded.

    Score any view (OR). Restores F1 0.481 under obfuscation with
    cero FP on benign: the rot13 view was suspected destructive
    (gibberish benign text tripping rules) -- refutado, zero FP.
    """
    normalized = deobfuscate(text)
    return [text, normalized, codecs.decode(normalized, "rot_13")]
