"""Raxen-v3: understand home-assistant requests on your own machine.

    from raxen import Raxen

    raxen = Raxen()                       # loads raxen-v3.onnx, tokenizer.json and labels.json from this folder
    raxen("dim the kitchen lights to 30 and lock the front door")
    # {'text': 'dim the kitchen lights to 30 and lock the front door',
    #  'type': 'command',
    #  'frames': [{'domain': 'lights', 'action': 'set',
    #              'slots': {'room': 'kitchen', 'device': 'lights', 'level': '30'}},
    #             {'domain': 'lock', 'action': 'lock', 'slots': {'device': 'front door'}}]}

Lines longer than 64 tokens (about 45 words) are cut to the first 64.

Requires: onnxruntime, tokenizers below 1.0, numpy.
    pip install onnxruntime "tokenizers<1" numpy
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

if int(tokenizers.__version__.split(".")[0]) >= 1:
    raise ImportError(
        f"Raxen-v3 needs tokenizers below 1.0 (found {tokenizers.__version__}). "
        'Install it with: pip install "tokenizers<1"'
    )

HERE = Path(__file__).resolve().parent
MAX_TOKENS = 64


def _is_word_char(c):
    return c.isalnum() or c == "_"


def _word_firsts(text, offsets):
    # True for the first token of each word; the rest of a word, and special tokens, are not firsts
    units, n = [], -1
    for i, c in enumerate(text):
        if c.isspace():
            units.append(None)
            continue
        if not (_is_word_char(c) and i > 0 and _is_word_char(text[i - 1])):
            n += 1
        units.append(n)
    firsts, last = [], None
    for a, b in offsets:
        unit = next((units[c] for c in range(a, min(b, len(text))) if units[c] is not None), None)
        firsts.append(unit is not None and unit != last)
        if unit is not None:
            last = unit
    return firsts


def _word_ends(offsets, firsts):
    ends, end = [b for _, b in offsets], 0
    for t in range(len(offsets) - 1, -1, -1):
        end = max(end, offsets[t][1])
        ends[t] = end
        if firsts[t]:
            end = 0
    return ends


def _slots(text, offsets, tags, tag_names):
    # Per-word B-/I- tags back into {slot: value}; a slot always covers whole words
    firsts = _word_firsts(text, offsets)
    ends = _word_ends(offsets, firsts)
    found, current = {}, None
    for t, ((a, _), tag) in enumerate(zip(offsets, tags)):
        if not firsts[t]:
            continue
        name = tag_names[tag]
        if name.startswith("I-") and current is not None and current[0] == name[2:]:
            current[2] = ends[t]
        elif name.startswith(("B-", "I-")):
            current = [name[2:], a, ends[t]]
            found.setdefault(current[0], []).append(None)
        else:
            current = None
        if current is not None:
            found[current[0]][-1] = text[current[1]:current[2]].strip()
    return {k: v[0] if len(v) == 1 else v for k, v in found.items()}


class Raxen:
    def __init__(self, folder=HERE, threads=None):
        folder = Path(folder)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / "raxen-v3.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        with open(folder / "labels.json", encoding="utf-8") as f:
            self.labels = json.load(f)
        self.tag_names = ["O"] + [p + s for s in self.labels["slots"] for p in ("B-", "I-")]

    def __call__(self, text):
        return self.batch([text])[0]

    def batch(self, texts):
        """Understand many lines at once (faster than one by one)."""
        texts = list(texts)
        results = [{"text": t, "type": "out_of_scope", "frames": []} for t in texts]
        todo = [i for i, t in enumerate(texts) if t and t.strip()]  # empty lines: nothing to understand
        if not todo:
            return results
        for i, result in zip(todo, self._run([texts[i] for i in todo])):
            results[i] = result
        return results

    def _run(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        longest = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(encodings), longest), dtype=np.int64)
        for i, e in enumerate(encodings):
            ids[i, :len(e.ids)] = e.ids
        type_out, count_out, domain_out, action_out, tag_out = self.session.run(None, {"input_ids": ids})
        results = []
        for i, (text, e) in enumerate(zip(texts, encodings)):
            kind = self.labels["types"][int(type_out[i].argmax())]
            count = int(count_out[i].argmax())
            n = len(e.ids)
            frames = []
            for f in range(count):
                frames.append({
                    "domain": self.labels["domains"][int(domain_out[i, f].argmax())],
                    "action": self.labels["actions"][int(action_out[i, f].argmax())],
                    "slots": _slots(text, e.offsets, tag_out[i, f, :n].argmax(-1).tolist(), self.tag_names),
                })
            results.append({"text": text, "type": kind, "frames": frames})
        return results
