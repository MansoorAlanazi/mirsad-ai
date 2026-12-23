import os
import requests


class LocalLLM:
    def __init__(self, model_name: str = "llama3.1:8b", temperature: float = 0.1):
        self.temperature = temperature
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

        if self.groq_api_key:
            self.provider = "groq"
            self.model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        else:
            self.provider = "ollama"
            self.model_name = model_name
            self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")

    def generate(self, user_prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        if self.provider == "groq":
            return self._generate_groq(messages)
        return self._generate_ollama(messages)

    def _generate_groq(self, messages: list) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"Groq API Error ({resp.status_code}): {resp.text}")
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _generate_ollama(self, messages: list) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        resp = requests.post(self.ollama_url, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()