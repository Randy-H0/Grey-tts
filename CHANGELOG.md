# Changelog

Grey's model versions, newest first. Every model is downloadable: `python grey.py download --list`.

## Dataset tools and new languages — December 2026 (code)
- 🧹 **The tools that made Grey's training data**: `prepare_dataset.py` turns a folder of recordings into a labelled dataset
  in one command; `clean_dataset.py` finds clips with the wrong text, the wrong speaker or too much noise.
- 🎓 **`finetune.py` trains your own voices** the way Grey Studio does and saves a small model file. (The training command
  in the README before this one didn't work.)
- 🎙️ **Voices trained with `finetune.py` sound closer to the real person** in `grey.py speak`: the extra push meant for quick
  clones is off for them (voice match 0.59 → 0.74 on 3 voices; real recordings score about 0.82).
- 🌍 **Teach Grey a new language** (`tools/add_language.py`): adds a language and its missing letters to a model; then
  train on speech in that language. It needs hours of speech to get good, not minutes.
- 🇧🇷🇵🇹 Portuguese numbers, dates, times and money are read properly once a model is taught Portuguese (`pt-br`, `pt-pt`).

## Dialogue: closer voices and a timeline — December 2026 (code)
- Each talker's voice is held much closer in conversations: built-in voices bring a clip of themselves as the
  reference and lead-in, plus an anti-voice push and guidance to the end (voice match 0.50 → 0.65 on 3 voice pairs).
- `plan_only` and `timing` in `dacts.dialogue_gen.generate`: see the plan, then move, stretch or squash lines; stretching
  lengthens pauses and vowels, not every sound alike, so no words get lost.

## v18.5 + Dialogue — December 2026
- 💬 **Conversations** (`grey.py dialogue`, `dacts.dialogue_gen`): two or three voices talking, made in one pass. A small
  turn-taking model plans when each line starts; every talker hears the others while it speaks.
- 🎯 **Closer voice clones**: v18 trained further with a voice critic on the website's cloning path.
  English voice match 0.655 → 0.683 on our 136-clip set (cloning the way the website does).

## v18 — November 2026
- Closer voice clones than v16+, clearer Ukrainian.

## Speech editing — November 2026 (code, works with v16+)
- ✂️ **Change words in a real recording** (`grey.py edit`, `dacts.edit.edit_speech`): the new sentence is compared with
  what the recording says; for each change Grey says a short phrase again (the new words plus a neighbour or two, in the
  recording's own timing and voice) and the result is joined into the original at real word gaps, with the recording's
  own background under it. English only for now; the first run downloads a forced aligner (hubert-large, 1.3 GB).

## v16+ — November 2026
- 🇺🇦 **Ukrainian** joins: 10 languages.
- More Dutch, Polish and Spanish voices.
- Language fix: a voice speaking another language takes on that language's accent instead of its own.

## v15+ / v15 — November 2026
- 🇫🇷 **French** and 🇰🇷 **Korean**: 9 languages.
- v15+: the **Swift-RM** rhythm model built in, for more natural timing, and closer clones (Seed-TTS English voice match 0.65).

## v14.5 — November 2026
- 🔁 **Voice to voice**: say something, hear it back in another voice with the same words and timing.
- Big jump in voice cloning (Seed-TTS English voice match 0.53 → 0.62).
- **v14.5 Smol**: a small, fast model distilled from it (runs in a web browser).

## v13 XL — October 2026
- 🇩🇪 **German** joins: 7 languages.
- 🎙️ **Voice cloning** from a 10-30 s recording.

## v12 and earlier — September / October 2026
- v12: six languages (🇳🇱 Dutch, 🇵🇱 Polish and 🇨🇳 Chinese join).
- v10 / v6: the first models: English, Spanish and Japanese.
