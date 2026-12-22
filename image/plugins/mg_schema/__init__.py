"""vLLM general plugin: structured outputs (response_format, structured_outputs) for Muse Glimmer.

vLLM starts a request's grammar when the reasoning parser says that reasoning has ended. The Muse parser says so only
when a tool channel opens, never at the answer channel, so a JSON schema was silently ignored
(github.com/vllm-project/vllm issues 52594 and 75779). This plugin gives the structured-output manager, and nothing
else, its own test: the grammar starts at the answer header `to=user<|message|>`. It is the rule of vLLM pull request
53404. The parser that splits reasoning, answer and tool calls for the client is unchanged, and a tool call is never
constrained by the answer's schema.

The test reads only the last few tokens, and only when the newest one is <|message|>: it runs for every drafted token
on the engine's one scheduling thread, so it must not decode a whole 512K conversation.
"""
import re

_done = False
_USER = re.compile(r"(?:^|[\s>])to=user$")
_TAIL = 8   # tokens before <|message|> that hold the header ("to", "=user")


class AnswerGate:
    """What the structured-output manager asks a reasoning parser, answered for Muse's channels."""

    implicit_reasoning_end_token_ids = frozenset()

    def __init__(self, tokenizer, message_id, bounds):
        self._tok, self._msg, self._bounds = tokenizer, message_id, bounds

    def _opens_answer(self, ids, i):
        """ids[i] is the <|message|> that ends an answer header."""
        return ids[i] == self._msg and bool(_USER.search(self._tok.decode(list(ids[max(0, i - _TAIL):i]))))

    def find_reasoning_end(self, token_ids):
        return None     # the header is several tokens: the manager then asks token by token, with context

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        return len(input_ids) > 0 and self._opens_answer(input_ids, len(input_ids) - 1)

    def is_reasoning_end(self, input_ids):
        """The prompt: true only if it ends inside an open answer (a continued message)."""
        for i in range(len(input_ids) - 1, -1, -1):
            t = input_ids[i]
            if t == self._msg:
                return self._opens_answer(input_ids, i)
            if t in self._bounds:
                return False
        return False


def register():
    global _done
    if _done:
        return
    _done = True
    from vllm.logger import init_logger
    from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser
    from vllm.v1.structured_output import StructuredOutputManager as Manager

    log = init_logger("vllm.mg_schema")
    stock = Manager._get_reasoner

    def _get_reasoner(self, request):
        r = stock(self, request)
        if not isinstance(r, MuseReasoningParser):
            return r
        gate = getattr(self, "_mg_gate", None)
        if gate is None:
            v = self.tokenizer.get_vocab()
            gate = self._mg_gate = AnswerGate(self.tokenizer, v["<|message|>"],
                                              frozenset(v[m] for m in ("<|start|>", "<|eom|>", "<|eot|>")))
            log.info("mg_schema: grammars start at the answer channel")
        return gate

    Manager._get_reasoner = _get_reasoner
