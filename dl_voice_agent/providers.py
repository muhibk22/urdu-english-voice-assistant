import json
import os
import urllib.request


class TextProvider:
    """One text model behind Gemini, Groq or a local Ollama server.

    generate() returns the whole reply and is what the evaluations use. stream() sends the same
    request with streaming on, so live turns can start speaking before the reply is complete.
    """

    def __init__(self, provider, model):
        if provider not in {"gemini", "groq", "ollama"}:
            raise ValueError("Provider must be gemini, groq or ollama")
        if not model.strip():
            raise ValueError("Set DL_LLM_MODEL to an accessible model identifier")
        self.provider, self.model = provider, model

    def generate(self, messages):
        if self.provider == "gemini":
            client, contents, config = self._gemini(messages)
            with client:
                result = client.models.generate_content(model=self.model, contents=contents, config=config)
            if not result.text:
                raise ValueError("Text model returned no answer")
            return result.text
        with urllib.request.urlopen(self._http(messages, stream=False), timeout=_timeout()) as response:
            result = json.load(response)
        return result["message"]["content"] if self.provider == "ollama" else result["choices"][0]["message"]["content"]

    def stream(self, messages, cancelled=lambda: False):
        """Yield reply text as it is generated. Stops early, closing the request, once cancelled() is true."""
        if self.provider == "gemini":
            client, contents, config = self._gemini(messages)
            with client:
                for chunk in client.models.generate_content_stream(model=self.model, contents=contents, config=config):
                    if cancelled():
                        return
                    if chunk.text:
                        yield chunk.text
            return
        with urllib.request.urlopen(self._http(messages, stream=True), timeout=_timeout()) as response:
            for line in response:
                if cancelled():
                    return
                line = line.strip()
                if self.provider == "ollama":
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama: {data['error']}")
                    piece = data.get("message", {}).get("content", "")
                else:  # Groq: OpenAI-style server-sent events
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        return
                    piece = (json.loads(body)["choices"][0].get("delta") or {}).get("content") or ""
                if piece:
                    yield piece

    def load(self):
        """Ask Ollama to load the model now and keep it loaded, so a turn never waits for it. Other providers need nothing."""
        if self.provider != "ollama":
            return
        payload = dict(model=self.model, messages=[], keep_alive=_keep_alive())
        request = urllib.request.Request(_ollama_base()+"/api/chat", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=_timeout()) as response:
            response.read()

    def _gemini(self, messages):
        from google import genai
        from google.genai import types
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in this project's .env")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
                    for m in messages if m["role"] != "system"]
        config = types.GenerateContentConfig(system_instruction=system, temperature=0, max_output_tokens=512,
                                             thinking_config=_gemini_thinking(self.model, types))
        return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60000)), contents, config

    def _http(self, messages, stream):
        if self.provider == "groq":
            key = os.getenv("GROQ_API_KEY")
            if not key:
                raise ValueError("Set GROQ_API_KEY in this project's .env")
            url, headers = "https://api.groq.com/openai/v1/chat/completions", {"Authorization": "Bearer " + key}
            payload = dict(model=self.model, messages=messages, temperature=0, max_tokens=512)
            if stream:
                payload["stream"] = True
        else:
            url, headers = _ollama_base()+"/api/chat", {}
            payload = dict(model=self.model, messages=messages, stream=stream, options={"temperature": 0, "seed": 42, "num_predict": 512})
            if stream:
                payload["keep_alive"] = _keep_alive()
        return urllib.request.Request(url, data=json.dumps(payload).encode(), headers={**headers, "Content-Type": "application/json"})


def _gemini_thinking(model, types):
    """Newer Gemini models think before answering by default, which costs seconds on a live call.
    DL_GEMINI_THINKING (default minimal) keeps it short; set it to default to leave the model's own setting."""
    level = os.getenv("DL_GEMINI_THINKING", "minimal").strip().lower()
    if level == "default":
        return None
    if model.startswith("gemini-2.5"):
        return types.ThinkingConfig(thinking_budget=0 if level in {"minimal", "off", "none"} else -1)
    return types.ThinkingConfig(thinking_level=level)


def _timeout():
    return float(os.getenv("DL_LLM_TIMEOUT_S", "180"))


def _keep_alive():
    # Ollama unloads an idle model after 5 minutes by default; reloading it costs several seconds.
    return os.getenv("DL_OLLAMA_KEEP_ALIVE", "30m")


def _ollama_base():
    base = os.getenv("DL_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    if not base.startswith(("http://127.0.0.1", "http://localhost")):
        raise ValueError("Ollama must run locally on this machine")
    return base
