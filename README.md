<p align="center">
  <img src="public/logo.png" alt="Raxen logo" width="180">
</p>

<h1 align="center">Raxen-v3 · Live demo</h1>

<p align="center">
  Type what you'd say to your home and see what Raxen-v3 understood.<br>
  <a href="https://huggingface.co/raxenlabs/Raxen-v3">Model card</a> ·
  <a href="https://github.com/raxenlabs/raxen">Raxen on GitHub</a>
</p>

---

This is the source of the Raxen-v3 live demo page. It runs the real released model,
[raxenlabs/Raxen-v3](https://huggingface.co/raxenlabs/Raxen-v3), with the same runtime
(`raxen.py`) that comes with the model card. Every result on the page is Raxen's own output.

For each sentence the demo shows:

- the **sentence type** (command, query, implicit, statement, followup, chitchat or out of scope)
- each **request** in the sentence, with its domain and action
- the **details** (room, device, level, time and so on), underlined in the sentence where they came from
- the **model time**, and the full round trip over the internet

## About speed

The page sends your sentence to a cloud server and back, so most of the wait you see is the
internet connection, not the model. Raxen itself takes only a few milliseconds. On your own
machine, with the files from the model card, it runs at that speed end to end.

## Privacy

Nothing you type is stored or logged.

## Files

| Path | What it is |
|---|---|
| `public/` | The demo page |
| `api/understand.py` | Runs Raxen on one sentence and returns the result |
| `model/` | The Raxen-v3 runtime, tokenizer and label list from the model card |

The model weights are fetched from the model repo when the server starts and are checked
against their SHA-256 fingerprint before use.

## Licence

Raxen-v3 is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use). Raxen™ and the Raxen logo are trademarks of Ravindu Senanayake.
This licence does not grant permission to use these trademarks.
