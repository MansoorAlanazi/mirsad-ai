import os
import requests


class LocalLLM:
    def __init__(self, model_name: str = "llama3.1:8b", temperature: float = 0.1):
        self.temperature = temperature
        self.model_name = os.getenv("OLLAMA_MODEL", model_name)
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")

    def generate(self, user_prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        return self._generate_ollama(messages)

    def _generate_ollama(self, messages: list) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
            },
        }
        resp = requests.post(self.ollama_url, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()