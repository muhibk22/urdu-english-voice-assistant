import json
import os
import urllib.request


class TextProvider:
    def __init__(self, provider, model):
        if provider not in {"gemini", "groq", "ollama"}:
            raise ValueError("Provider must be gemini, groq or ollama")
        if not model.strip():
            raise ValueError("Set DL_LLM_MODEL to an accessible model identifier")
        self.provider, self.model = provider, model

    def generate(self, messages):
        if self.provider == "gemini":
            from google import genai
            from google.genai import types
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("Set GEMINI_API_KEY in this project's .env")
            system = "\n".join(m["content"] for m in messages if m["role"] == "system")
            content = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])]) for m in messages if m["role"] != "system"]
            with genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60000)) as client:
                result = client.models.generate_content(model=self.model, contents=content,
                    config=types.GenerateContentConfig(system_instruction=system, temperature=0, max_output_tokens=512))
            if not result.text:
                raise ValueError("Text model returned no answer")
            return result.text
        if self.provider == "groq":
            key = os.getenv("GROQ_API_KEY")
            if not key:
                raise ValueError("Set GROQ_API_KEY in this project's .env")
            url, headers = "https://api.groq.com/openai/v1/chat/completions", {"Authorization": "Bearer " + key}
            payload = dict(model=self.model, messages=messages, temperature=0, max_tokens=512)
        else:
            base = os.getenv("DL_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
            if not base.startswith(("http://127.0.0.1", "http://localhost")):
                raise ValueError("Ollama must run locally on this machine")
            url, headers = base+"/api/chat", {}
            payload = dict(model=self.model, messages=messages, stream=False, options={"temperature": 0, "seed": 42, "num_predict": 512})
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={**headers, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=float(os.getenv("DL_LLM_TIMEOUT_S", "180"))) as response:
            result = json.load(response)
        return result["message"]["content"] if self.provider == "ollama" else result["choices"][0]["message"]["content"]
