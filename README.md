<p align="center">
  <img src="assets/banner.svg" alt="Grey: a free AI voice model: text to speech, voice cloning and voice to voice in ten languages" width="100%">
</p>

<h1 align="center">Grey: a free, open AI voice model</h1>

<p align="center">
  <a href="https://thisvoiceisai.com/download/"><img src="https://img.shields.io/badge/⬇_download-Grey_Studio_for_Windows-d8322e?style=for-the-badge" alt="Download Grey Studio for Windows"></a>
  <a href="https://randy-h0.github.io/Grey-tts/"><img src="https://img.shields.io/badge/🎧_listen-samples-1f2a44?style=for-the-badge" alt="Listen to samples"></a>
  <a href="https://thisvoiceisai.com"><img src="https://img.shields.io/badge/🌐_try_it-in_your_browser-5b6478?style=for-the-badge" alt="Try it in your browser"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-v18.5-d8322e" alt="model v18.5">
  <img src="https://img.shields.io/badge/languages-10-2ea44f" alt="10 languages">
  <img src="https://img.shields.io/badge/audio-44.1_kHz-blue" alt="44.1 kHz">
  <img src="https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-non--commercial-lightgrey" alt="Non-commercial licence"></a>
  <img src="https://img.shields.io/badge/output-AI--marked-8a2be2" alt="Output marked as AI">
</p>

**Grey** is a free, open AI voice model: text to speech (TTS) in 10 languages, a clone of your voice from a short
recording, voice to voice, conversations between voices, and changing words in a real recording. Use it [free online at thisvoiceisai.com](https://thisvoiceisai.com), offline
with the [Grey Studio Windows app](https://thisvoiceisai.com/download/), or from this repository. It's named after the
African grey parrot 🦜: the bird that talks back in your own voice.
It speaks **ten languages**, **clones a voice** from a short recording, does **voice to voice**, and lets you steer
*how* it talks: whispering, acting, fast, slow, timing and emphasis. It makes speech as continuous latents with flow
matching, decoded at 44.1 kHz by the KVAE-Audio codec.

## 💻 Grey Studio: the app, no coding needed

<a href="https://thisvoiceisai.com/download/"><img src="assets/studio.png" alt="Grey Studio" width="100%"></a>

<p align="center">
  <a href="https://thisvoiceisai.com/download/"><img src="https://img.shields.io/badge/⬇_Download_Grey_Studio-free_for_Windows-d8322e?style=for-the-badge&logoColor=white" alt="Download Grey Studio" height="48"></a>
</p>

Everything Grey can do, in one offline Windows app:

- 🎙️ **Speak, clone and voice-to-voice** with every control: quality, delivery, randomness, guidance.
- 🧩 **Node editor** (tick *Use nodes*): wire text, voices, pitch, rhythm and emphasis together like building blocks.
- 🏋️ **Train your own voice** from a few minutes of audio, on graphics cards from 6 GB.
- 💬 **Dialogue**: write a conversation, give each talker a voice, and Grey says it as one recording.
- ⬇️ **Every Grey model** to download in the app, from v6 to v18.5.
- 🔒 **Runs on your PC**: your text, recordings and voices never leave it. It updates itself.

Windows 10/11, an NVIDIA graphics card recommended. [Download page](https://thisvoiceisai.com/download/) (licence and
checksum there).

This repository is the model, inference, training and a command line, for people who want to work on Grey itself.

## 🎧 Listen

All samples come from **Grey v16+** with its made-up voices Jonas, Lena and Daan (no real people), made on a CPU.
First takes, except Spanish and Chinese: those had a word slip, so they're the next take that read every word right.
▶️ **[Open the samples page](https://randy-h0.github.io/Grey-tts/)** to play them in your browser.

| | Language | Grey says… | |
|---|---|---|---|
| 🇬🇧 | English | *Hi, I'm Grey! I'm named after a parrot that never stops talking, so, fair warning.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#en) |
| 🇩🇪 | German | *Guten Morgen! Der Kaffee ist fertig, und ich habe heute erstaunlich gute Laune.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#de) |
| 🇳🇱 | Dutch | *Het regent alweer in Amsterdam, maar eerlijk gezegd vind ik dat best gezellig.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#nl) |
| 🇫🇷 | French | *Bonjour ! Je peux lire ce texte avec plaisir, même si la phrase est un peu longue.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#fr) |
| 🇪🇸 | Spanish | *¡Hola! Hoy hace un día precioso para salir a pasear por la playa.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#es) |
| 🇵🇱 | Polish | *Dzień dobry! Chciałbym zamówić dużą pizzę z podwójnym serem, poproszę.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#pl) |
| 🇺🇦 | Ukrainian | *Привіт! Сьогодні чудовий день, щоб вивчити щось нове.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#uk) |
| 🇯🇵 | Japanese | *こんにちは！今日はとてもいい天気ですね。散歩に行きませんか？* | [▶️ play](https://randy-h0.github.io/Grey-tts/#ja) |
| 🇨🇳 | Chinese | *你好！我是一个会说十种语言的语音模型，很高兴认识你。* | [▶️ play](https://randy-h0.github.io/Grey-tts/#zh) |
| 🇰🇷 | Korean | *안녕하세요! 오늘 저녁에 같이 맛있는 거 먹으러 갈래요?* | [▶️ play](https://randy-h0.github.io/Grey-tts/#ko) |
| 🤫 | Whisper | *Shh. Don't tell anyone, but I can whisper too.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#en_whisper) |
| ⚡ | Fast | *And when I'm in a hurry, I can talk really, really fast without tripping over my words.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#en_fast) |
| 🐢 | Slow | *Or I can take my time... and say every word... slowly.* | [▶️ play](https://randy-h0.github.io/Grey-tts/#en_slow) |
| 🎭 | Acting | *No way! You actually did it? That's the best news I've heard all week!* | [▶️ play](https://randy-h0.github.io/Grey-tts/#en_acting) |

## ✨ What it can do

- 🌍 **10 languages**: English, German, Dutch, French, Spanish, Polish, Ukrainian, Japanese, Chinese, Korean.
- 🎙️ **Voice cloning**: 10-30 seconds of someone (with their permission) is enough.
- 🔁 **Voice to voice**: record yourself, hear the same words and timing in another voice.
- ✂️ **Speech editing**: change words in a real recording; only a few words around the change are made again, in that voice, the rest stays the recording (English, new).
- 🎛️ **Delivery controls**: narration ↔ acting, mood, assertiveness, whisper ↔ shout, speed, timing, emphasis.
- 🗣️ **Accent fix**: a voice speaking another language takes on that language's accent.
- 🪶 **Small models too**: Smol runs on a laptop CPU (and in a web browser).
- 🏷️ **Honest output**: every file is labelled as AI-generated and watermarked (EU AI Act, art. 50).

## 📊 Benchmark

The standard voice-cloning test ([Seed-TTS eval](https://github.com/BytedanceSpeech/seed-tts-eval)): clone a voice the
model has never heard from a short clip, read new text, then count word errors and score how alike the voices are.

<p align="center"><img src="assets/benchmark.svg" alt="Seed-TTS English benchmark chart" width="100%"></p>

| Model | Size | EN word errors ↓ | EN voice match ↑ | ZH word errors ↓ | ZH voice match ↑ |
|---|---|---|---|---|---|
| **Grey v18.5** ⭐ | 527M | 2.39 % | 0.68 | 1.35 % | **0.78** |
| **Grey v16+** | 489M | 2.16 % | 0.65 | **0.76 %** | 0.73 |
| **Grey v16+ · Enhance voice** | 489M | 2.42 % | 0.68 | 1.22 % | 0.76 |
| **Grey v15+** | 489M | 2.44 % | 0.65 | 0.81 % | 0.74 |
| **Grey v15+ · Enhance voice** | 489M | 2.49 % | 0.67 | 1.47 % | 0.76 |
| F5-TTS | 336M | **1.83 %** | 0.65 | 1.56 % | 0.74 |
| E2 TTS | 333M | 2.19 % | **0.71** | 1.97 % | 0.73 |
| CosyVoice 2 | 500M | 2.57 % | 0.65 | 1.45 % | 0.75 |
| MaskGCT | 1.0B | 2.62 % | **0.71** | 2.27 % | 0.77 |
| Spark-TTS | 500M | 1.98 % | 0.58 | 1.20 % | 0.67 |
| Llasa-8B | 8B | 2.97 % | 0.57 | 1.59 % | 0.68 |
| FireRedTTS | 580M | 3.82 % | 0.46 | 1.51 % | 0.64 |
| CosyVoice | 300M | 4.29 % | 0.61 | 3.63 % | 0.72 |
| *Real recordings* | | *2.14 %* | *0.73* | *1.25 %* | *0.75* |

Grey is measured with the official scorers on 408 clips of test-en and 200 of test-zh (the same clips for every Grey
version). The other numbers come from each model's own paper on the full sets. "Enhance voice" is a second pass that
re-clones from the first take (in Grey Studio and on the website). v16+ was also checked on Ukrainian: voice match 0.59,
word errors 14.5 % (real recordings: 0.68 and 12.6 %). v18.5 is measured the way the website clones (prompt
guidance, the clip also as a reference segment, 16 steps). The older Grey rows use the plain way; on v18 the two ways
differ by +0.001 in English and +0.016 in Chinese voice match.

## 🚀 Quick start

Python 3.12 and an NVIDIA GPU are recommended (a CPU works too, just slower).

```bash
git clone https://github.com/Randy-H0/Grey-tts.git && cd Grey-tts
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e third_party/kvae-audio
python grey.py download v18-5
python grey.py speak "Hello! This is Grey." -o hello.wav
```

🎉 That's it: `hello.wav` is Grey talking. More things to try:

```bash
python grey.py download --list                                   # every model and what it can do
python grey.py voices                                            # the built-in voices of a model
python grey.py speak "Guten Tag!" --voice lib_lena -o hallo.wav  # a built-in voice
python grey.py speak "Hi, it's me." --ref me.wav -o me.wav       # your own voice from a 10-30 s recording
                                                                 # (Enhance voice + Experimental cloning on; --no-enhance /
                                                                 #  --no-experimental for speed)
python grey.py vtv input.wav --voice lib_daan -o out.wav         # voice to voice (v14.5 and newer)
python grey.py edit talk.wav "We meet at twelve, not seven." -o fixed.wav   # speech editing: type the new sentence
                                                                 # (English; the first run downloads a 1.3 GB aligner)
python grey.py speak "Shh..." --voice lib_lena --speed 0.2 -o s.wav --seed 7
python grey.py dialogue script.txt --voice-a expresso_ex01 --voice-b expresso_ex02 -o talk.wav  # a conversation
```

### 💬 Conversations (Grey v18.5)

Write the script as one line per turn, `A:` / `B:` (and `C:` for a third talker), in English:

```text
A: Did you hear they finally fixed the coffee machine?
B: No way. Who fixed it?
A: Nobody knows. It just started working this morning.
B: That's a little suspicious, honestly.
```

```bash
python grey.py dialogue script.txt --voice-a expresso_ex01 --voice-b expresso_ex02 -o talk.wav
python grey.py dialogue script.txt --ref-a me.wav --voice-b expresso_ex02 --pace natural --stems -o talk.wav
```

The whole conversation is made in one pass: a small turn-taking model plans when each line starts, and every
talker hears the others while it speaks. `--pace snappy` (default) keeps the
pauses short, `natural` leaves them as Grey learned them from real conversations. `--stems` also writes each talker
on their own. Built-in voices bring a short clip of themselves (`configs/dialogue_refs.pt`), as a recording does, so each
talker stays close to its own voice. In Python, `generate(..., plan_only=True)` returns just the timing, and
`generate(..., timing=[(start, end), ...])` moves, stretches or squashes each line before the audio is made. In Python: `dacts.dialogue_gen.generate(grey, [("A", "Hi."), ("B", "Hello.")], {"A": {"speaker":
grey.speakers["expresso_ex01"]}, "B": {"speaker": grey.speakers["expresso_ex02"]}})`.

### 🐍 In Python

```python
from dacts.infer import Synthesizer
from dacts.marking import write_ai_wav

grey = Synthesizer.from_checkpoint("models/v18.5.pt", device="cuda")
wav = grey("Hello there.", speaker="expresso_ex01", lang="en", steps=8, guidance=3.0)[0]   # 44.1 kHz float32
write_ai_wav("hello.wav", wav, 44100)

# whisper, acting, speed: volume 0 (whisper) .. 1 (shout), style 0 (narration) .. 1 (acting), speed 0 .. 1
wav = grey("Don't tell anyone.", speaker="expresso_ex01", lang="en", volume=0.05)[0]

# speech editing: the recording's words -> the new sentence (old_text=None: Whisper transcribes it)
from dacts.edit import edit_speech
fixed, info = edit_speech(grey, "talk.wav", "We meet at twelve, not seven.")
write_ai_wav("fixed.wav", fixed, 44100)   # info["edits"]: what changed
```

## 🧩 How it works

<p align="center"><img src="assets/how-it-works.svg" alt="How Grey makes speech" width="100%"></p>

## 🗂️ Models

| Model | Languages | Own voices | Voice to voice |
|---|---|---|---|
| **v18.5** ⭐ | 10 | ✅ | ✅ + 💬 conversations |
| v18 | 10 | ✅ | ✅ |
| v16+ | 10 (+ 🇺🇦 Ukrainian) | ✅ | ✅ |
| v15+ / v15 | 9 | ✅ | ✅ |
| v14.5 | 7 | ✅ | ✅ |
| v13 XL | 7 | ✅ | — |
| v14.5 Smol / v13 Smol | 7 | — | — |
| v12 | 6 | — | — |
| v10 / v6 | 3 | — | — |

`python grey.py download <id>` fetches a model (resumable, checked by SHA-256). What changed in each version:
[CHANGELOG.md](CHANGELOG.md).

## 🏋️ Training on your own data

**1. Recordings → a labelled dataset.** One folder per speaker, any length; these are the tools Grey's own data went through.

```bash
python prepare_dataset.py data/my_set --recordings my_recordings --lang en
#   my_recordings/anna/*.wav, my_recordings/tom/*.mp3 ...   (or --clips list.txt if you already have the text)
```

It cuts the recordings into sentences, writes them down (Whisper), and labels every clip: pitch, loudness, speed, emotion,
whispering, how clean it is, how high the sound really reaches, and a voice fingerprint. Stop it any time: the same command
continues where it was.

**2. Find the bad clips.**

```bash
python clean_dataset.py data/my_set            # a report, nothing changes
python clean_dataset.py data/my_set --apply    # drop them (undo: manifest.jsonl.bak_clean)
```

It finds clips whose text isn't what is said, clips under the wrong speaker, and noisy speakers.

**3. Train.**

```bash
python finetune.py my_voice --data data/my_set --base models/v18.6.pt
python finetune.py my_voice --list             # the snapshots, with sample recordings to listen to
python finetune.py my_voice --finish 2000      # the one you like -> models/my_voice.pt
python grey.py speak "Hello there." --model models/my_voice.pt --voice anna
```

This is what Grey Studio's Train tab does: settings picked by how much audio you have, and a LoRA by default, so the
result is a small file that needs the base model next to it (`--full` trains the whole model). `--resume` continues,
`--set key=value` changes any setting of `dacts/config.py`. For your own training runs, `train.py` takes the same
settings after `--set`.

<details>
<summary>📁 <b>What's where</b></summary>

```
dacts/            the model package
  infer.py          Synthesizer: text to speech, cloning (add_voice / make_prompt), voice to voice (convert)
  model.py          the model (text encoder, duration / rhythm model, flow-matching decoder, voice conditioning)
  text.py           text front-end for the ten languages (numbers, stress, scripts); numerals.py
  codec.py          KVAE-Audio latents <-> audio; fast_codec.py, fast_encoder.py (distilled students)
  data.py, fastdata.py   training data loading
  marking.py        AI label + watermark for every output
  ...               labels (style, emotion, delivery), voice embeddings, LoRA, voice to voice (vtv.py), ...
train.py          training;  finetune.py   trains new voices into a model, with the right settings for the amount of audio
prepare_dataset.py   recordings -> a labelled dataset; runs transcribe.py, preprocess.py, encode_kvae.py, add_labels.py,
                  label_clean_gpu.py, extract_spkemb.py, fix_whisper_labels.py, relabel_band.py, pack_shards.py
clean_dataset.py  finds and drops bad clips;  verify_band.py   double-checks the bandwidth labels
grow.py, grow_v13xl.py   growing a model's voice table / languages for new data
configs/          small data files the front-end and labels read
tools/            add_language.py (teach a model a new language), export_voicelang.py (the language-fix table)
third_party/      kvae-audio (MIT), rmvpe pitch tracker (MIT), DNSMOS quality model (CC BY 4.0)
docs/             the samples page (GitHub Pages)
grey.py           command line;  download_model.py   model downloads
```
</details>

## ❓ FAQ

<details><summary><b>Do I need a GPU?</b></summary>

No, but it helps a lot. An NVIDIA GPU with 6 GB or more is plenty; on a CPU, try the Smol models
(`python grey.py download smol`).
</details>

<details><summary><b>Can I use it commercially?</b></summary>

No. Grey is free for personal, non-commercial use. Part of its training data (Emilia, CC BY-NC 4.0) and some voices
only allow non-commercial use.
</details>

<details><summary><b>Why is my output watermarked?</b></summary>

Every file Grey makes says it's AI-generated: a label in the WAV file and an inaudible
[AudioSeal](https://github.com/facebookresearch/audioseal) watermark. The EU AI Act (art. 50) asks this of systems that
make synthetic audio, and it keeps cloned voices from passing as real recordings. Please keep the marks in.
</details>

<details><summary><b>Whose voice can I clone?</b></summary>

Your own, or someone who said yes. Never use Grey to impersonate, deceive or defraud anyone.
</details>

<details><summary><b>Can I add a language?</b></summary>

Yes: a front-end in `dacts/text.py`, some transcribed speech, and a fine-tune from v16+ (grow the language table with
`grow.py`). Open an issue first and we'll help.
</details>

## 🌐 Grey online

Everything here also runs on [thisvoiceisai.com](https://thisvoiceisai.com), free, in the browser:

- [AI voice generator](https://thisvoiceisai.com/ai-voice-generator/) and [free text to speech](https://thisvoiceisai.com/text-to-speech/)
- [Clone your voice](https://thisvoiceisai.com/clone-my-voice/) from a short recording · [voice changer](https://thisvoiceisai.com/voice-changer/) (voice to voice)
- Text to speech in [Dutch](https://thisvoiceisai.com/dutch-text-to-speech/), [German](https://thisvoiceisai.com/german-text-to-speech/),
  [French](https://thisvoiceisai.com/french-text-to-speech/), [Spanish](https://thisvoiceisai.com/spanish-text-to-speech/),
  [Polish](https://thisvoiceisai.com/polish-text-to-speech/), [Japanese](https://thisvoiceisai.com/japanese-text-to-speech/),
  [Chinese](https://thisvoiceisai.com/chinese-text-to-speech/) and [Korean](https://thisvoiceisai.com/korean-text-to-speech/)
- For [YouTube voice-overs](https://thisvoiceisai.com/youtube-voiceover/), [podcasts](https://thisvoiceisai.com/podcast-voice/),
  [game characters](https://thisvoiceisai.com/game-character-voices/) and [reading text aloud](https://thisvoiceisai.com/read-aloud/)
- [How Grey compares](https://thisvoiceisai.com/tts-comparison/) with F5-TTS, CosyVoice, MaskGCT and others ·
  [a free ElevenLabs alternative](https://thisvoiceisai.com/elevenlabs-alternative/) · [what's new](https://thisvoiceisai.com/whats-new/)

## 🤝 Contributing

Ideas, bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Security problems: [SECURITY.md](SECURITY.md).

## 📚 Citation

```bibtex
@software{grey_tts,
  title  = {Grey: a multilingual voice model for text to speech, voice cloning and voice to voice},
  author = {{Grey contributors}},
  year   = {2026},
  url    = {https://github.com/Randy-H0/Grey-tts}
}
```

## 🙏 Thanks

[KVAE-Audio](third_party/kvae-audio) (the codec), [RMVPE](third_party/rmvpe) (pitch),
[DNSMOS](third_party/dnsmos) (quality labels), [AudioSeal](https://github.com/facebookresearch/audioseal) (watermark),
[Seed-TTS eval](https://github.com/BytedanceSpeech/seed-tts-eval) (benchmark), and every open speech dataset and
voice Grey learned from: [credits](https://thisvoiceisai.com/terms.html#credits).

## 📄 Licence

Free for personal, non-commercial use: see [LICENSE](LICENSE). Third-party code keeps its own licence
(`third_party/*/LICENSE`). Only clone voices that are yours or that you have permission for.

<p align="center">Made in the Netherlands 🇳🇱 · <a href="mailto:support@thisvoiceisai.com">support@thisvoiceisai.com</a></p>
