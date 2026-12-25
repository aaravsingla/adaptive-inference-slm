"""Offline mock model for smoke tests (never used in the final experiment).

It mimics the small part of the Hugging Face interface that
`src.inference.generate` uses. Tokens are characters (id = code point + 10),
and two special ids play the role of Qwen's two EOS tokens. Outputs are
pseudo-random but controlled by the torch RNG, so seeding works the same way
as for the real model. The mock never sees reference answers: it derives a
"belief" from a hash of the question text.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import torch

MOCK_MODEL_NAME = "mock"
EOS_A, EOS_B, PAD = 1, 2, 3  # stand-ins for <|im_end|>, <|endoftext|>, padding
_OFFSET = 10


class MockTokenizer:
    eos_token_id = EOS_A
    pad_token_id = PAD

    def encode(self, text: str) -> list[int]:
        return [ord(c) + _OFFSET for c in text]

    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors="pt", return_dict=True):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i < _OFFSET:
                if not skip_special_tokens:
                    out.append(f"<special_{i}>")
                continue
            out.append(chr(i - _OFFSET))
        return "".join(out)


class MockModel:
    """Produces short 'working + Final answer' completions.

    Behaviour per call (drawn from the torch RNG when sampling):
      - ~10% of sampled outputs have no final-answer marker (invalid),
      - ~5% ramble until max_new_tokens (truncated),
      - otherwise the answer is the question's hash-belief, sometimes perturbed.
    Greedy calls always return the unperturbed belief.
    `force_long=True` makes every output exceed the token limit (for tests).
    """

    def __init__(self, force_long: bool = False):
        self.device = torch.device("cpu")
        self.generation_config = SimpleNamespace(eos_token_id=[EOS_A, EOS_B])
        self.force_long = force_long
        self._tok = MockTokenizer()
        self.calls = 0

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask=None, eos_token_id=None, pad_token_id=None,
                 do_sample=False, max_new_tokens=96, **kwargs):
        self.calls += 1
        prompt = self._tok.decode(input_ids[0].tolist())
        question = prompt.split("Problem:")[-1].split("\n")[0].strip()
        belief = int(hashlib.sha256(question.encode()).hexdigest(), 16) % 200
        if do_sample:
            u = torch.rand(3).tolist()
            if u[0] < 0.10:
                body = "I think the result is around " + str(belief) + "."
            elif u[0] < 0.15:
                body = "Let me think step by step. " * 20
            else:
                answer = belief if u[1] < 0.6 else belief + int(u[2] * 5) - 2
                body = f"Working: compute carefully.\nFinal answer: {answer}"
            eos = EOS_A if u[2] < 0.5 else EOS_B
        else:
            body = f"Working: compute carefully.\nFinal answer: {belief}"
            eos = EOS_A
        if self.force_long:
            body = "x " * (max_new_tokens + 10)
        gen = self._tok.encode(body) + [eos]
        gen = gen[:max_new_tokens]  # truncation drops the EOS, like a real length stop
        gen_t = torch.tensor([gen], dtype=torch.long)
        return torch.cat([input_ids, gen_t], dim=1)


def load_mock_model(force_long: bool = False):
    return MockModel(force_long=force_long), MockTokenizer()
