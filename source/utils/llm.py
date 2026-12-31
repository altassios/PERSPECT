import re
from typing import Optional

from perspect import config


def strip_thinking(text: Optional[str]) -> str:
    """Remove a Qwen3 reasoning block; an unfinished block leaves no answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    return re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()


def render_chat(tokenizer, user_prompt):
    messages = [{"role": "user", "content": user_prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


class ChatModel:

    def fits(self, user_prompt: str) -> bool:
        """True if the prompt and the longest allowed answer fit into the model's context."""
        raise NotImplementedError

    def chat(self, user_prompt: str) -> str:
        raise NotImplementedError


class HFChatModel(ChatModel):
    def __init__(self, model_name: str, temperature: float, top_p: float, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto"
        )
        self.model.eval()
        torch.manual_seed(config.SEED)
        self.torch = torch
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

    def fits(self, user_prompt):
        limit = getattr(self.model.config, "max_position_embeddings", None)
        text = render_chat(self.tokenizer, user_prompt)
        length = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return not limit or length + self.max_new_tokens <= limit

    def chat(self, user_prompt):
        text = render_chat(self.tokenizer, user_prompt)
        # The rendered template already includes the model's special tokens.
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        limit = getattr(self.model.config, "max_position_embeddings", None)
        length = inputs["input_ids"].shape[1]
        if limit and length + self.max_new_tokens > limit:
            raise ValueError(f"Input {length} + generation {self.max_new_tokens} exceeds context {limit}")
        inputs = inputs.to(self.model.device)

        gen_kwargs = {"max_new_tokens": self.max_new_tokens}
        if self.temperature and self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p,
                              top_k=config.BENCHMARK_LLM_TOP_K)
        else:
            gen_kwargs.update(do_sample=False)

        with self.torch.no_grad():
            output = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return strip_thinking(self.tokenizer.decode(new_tokens, skip_special_tokens=True))


class OpenAICompatibleChatModel(ChatModel):
    def __init__(self, model_name, base_url, temperature, top_p, max_new_tokens, api_key="EMPTY"):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None

    def fits(self, user_prompt):
        if self._tokenizer is None:
            from transformers import AutoConfig, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._limit = AutoConfig.from_pretrained(self.model_name).max_position_embeddings
        text = render_chat(self._tokenizer, user_prompt)
        length = len(self._tokenizer(text, add_special_tokens=False)["input_ids"])
        return length + self.max_new_tokens <= self._limit

    def chat(self, user_prompt):
        messages = [{"role": "user", "content": user_prompt}]
        # Same settings as the local backend. vLLM uses -1 for "no top-k".
        extra = {"extra_body": {"top_k": config.BENCHMARK_LLM_TOP_K or -1}}
        if "qwen3" in self.model_name.lower():
            extra["extra_body"]["chat_template_kwargs"] = {"enable_thinking": False}
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_new_tokens,
            seed=config.SEED,
            **extra,
        )
        return strip_thinking(response.choices[0].message.content)


def load_chat_model(model_name, backend="hf", base_url=None, temperature=0.0, top_p=1.0,
                    max_new_tokens=256) -> ChatModel:
    if backend == "hf":
        return HFChatModel(model_name, temperature, top_p, max_new_tokens)
    if backend == "openai":
        if not base_url:
            raise ValueError("--base_url is required for the openai backend.")
        return OpenAICompatibleChatModel(model_name, base_url, temperature, top_p, max_new_tokens)
    raise ValueError(f"Unknown backend: {backend}")


def add_backend_args(parser):
    parser.add_argument("--backend", choices=["hf", "openai"], default="hf")
    parser.add_argument("--base_url", default=None, help="Server URL for the openai backend.")
