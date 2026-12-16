"""Provedores de IA na nuvem: Anthropic e os compatíveis com a API da OpenAI.

A maioria das empresas aceita o mesmo formato (POST /chat/completions e GET /models com
"Authorization: Bearer"). Então um adaptador cobre OpenAI, Gemini, Groq, OpenRouter,
DeepSeek, Mistral e xAI; a Anthropic tem o seu, com cabeçalho e formato próprios.

O provedor pode ser escolhido na mão ou detectado pelo começo da chave:
    sk-ant-  Anthropic     sk-or-  OpenRouter     gsk_  Groq
    AIza     Gemini        xai-    xAI            sk-   OpenAI (a DeepSeek também usa sk-)
A Mistral não tem prefixo: escolha na lista.

Só biblioteca padrão (urllib), no mesmo estilo do resto do projeto.
"""

import json
import os
import urllib.error
import urllib.request

import jarvis_segredos as segredos

ANTHROPIC_VERSAO = "2023-06-01"

#  id: nome, tipo de API, URL base, variável do .env, prefixos da chave,
#      pedaços de nome para escolher o modelo padrão (o primeiro que existir na lista vence)
PROVEDORES: dict[str, dict] = {
    "anthropic": {"nome": "Anthropic (Claude)", "tipo": "anthropic", "base": "https://api.anthropic.com/v1",
                  "env": "ANTHROPIC_API_KEY", "prefixos": ("sk-ant-",),
                  "preferidos": ("claude-sonnet", "claude-opus", "claude")},
    "openai": {"nome": "OpenAI (ChatGPT)", "tipo": "openai", "base": "https://api.openai.com/v1",
               "env": "OPENAI_API_KEY", "prefixos": ("sk-proj-", "sk-svcacct-", "sk-"),
               # barato e sem tokens de raciocínio; nomes genéricos, para não envelhecer
               "preferidos": ("gpt-4o-mini", "-mini", "-nano", "gpt-")},
    "gemini": {"nome": "Google Gemini", "tipo": "openai",
               "base": "https://generativelanguage.googleapis.com/v1beta/openai",
               "env": "GEMINI_API_KEY", "prefixos": ("AIza",),
               "preferidos": ("gemini-2.5-flash", "flash", "gemini")},
    "groq": {"nome": "Groq", "tipo": "openai", "base": "https://api.groq.com/openai/v1",
             "env": "GROQ_API_KEY", "prefixos": ("gsk_",),
             "preferidos": ("llama-3.3-70b", "llama", "qwen")},
    "openrouter": {"nome": "OpenRouter", "tipo": "openai", "base": "https://openrouter.ai/api/v1",
                   "env": "OPENROUTER_API_KEY", "prefixos": ("sk-or-",),
                   "preferidos": ("openrouter/auto",)},
    "deepseek": {"nome": "DeepSeek", "tipo": "openai", "base": "https://api.deepseek.com",
                 "env": "DEEPSEEK_API_KEY", "prefixos": (),  # usa sk-, igual à OpenAI: escolha na lista
                 "preferidos": ("deepseek-chat",)},
    "mistral": {"nome": "Mistral", "tipo": "openai", "base": "https://api.mistral.ai/v1",
                "env": "MISTRAL_API_KEY", "prefixos": (),
                "preferidos": ("mistral-large-latest", "mistral-medium", "mistral-small", "mistral")},
    "xai": {"nome": "xAI (Grok)", "tipo": "openai", "base": "https://api.x.ai/v1",
            "env": "XAI_API_KEY", "prefixos": ("xai-",),
            "preferidos": ("grok",)},
}

# Modelos que não conversam (voz, imagem, embeddings...) ficam fora da lista
NAO_CHAT = ("embed", "tts", "whisper", "dall-e", "moderation", "transcribe", "audio", "realtime",
            "image", "rerank", "guard", "playai", "davinci", "babbage", "aqa", "imagen", "veo")


class ErroProvedor(Exception):
    """Falha ao falar com o provedor (sem chave, HTTP 4xx/5xx, sem internet...)."""


def detectar(chave: str | None) -> str | None:
    """Provedor pelo começo da chave; None se não der para saber (ex.: Mistral)."""
    if not chave:
        return None
    chave = chave.strip()
    candidatos = [(p, pid) for pid, info in PROVEDORES.items() for p in info["prefixos"]]
    for prefixo, pid in sorted(candidatos, key=lambda c: -len(c[0])):  # o prefixo mais longo vence
        if chave.startswith(prefixo):
            return pid
    return None


def resolver(escolha: str = "auto") -> tuple[str | None, str | None]:
    """Decide (provedor, chave) a usar agora.

    1. Chave digitada na sessão/terminal: o provedor é o escolhido ou, em "auto", o detectado.
    2. Senão, chave do .env: a do provedor escolhido ou, em "auto", a primeira que existir.
    """
    digitada = segredos.obter(segredos.IA_CHAVE)
    if digitada:
        return (escolha if escolha in PROVEDORES else detectar(digitada)), digitada
    if escolha in PROVEDORES:
        return escolha, os.getenv(PROVEDORES[escolha]["env"]) or None
    for pid, info in PROVEDORES.items():
        if os.getenv(info["env"]):
            return pid, os.getenv(info["env"])
    return None, None


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _cabecalhos(pid: str, chave: str) -> dict:
    if PROVEDORES[pid]["tipo"] == "anthropic":
        return {"x-api-key": chave, "anthropic-version": ANTHROPIC_VERSAO}
    return {"Authorization": f"Bearer {chave}"}


def _http(url: str, cabecalhos: dict, corpo: dict | None = None, timeout: float = 120) -> dict:
    requisicao = urllib.request.Request(
        url, data=json.dumps(corpo).encode("utf-8") if corpo is not None else None,
        headers={"Content-Type": "application/json", **cabecalhos},
        method="POST" if corpo is not None else "GET",
    )
    try:
        with urllib.request.urlopen(requisicao, timeout=timeout) as resposta:
            return json.loads(resposta.read().decode("utf-8"))
    except urllib.error.HTTPError as erro:
        detalhe = erro.read().decode("utf-8", errors="replace")[:200]
        raise ErroProvedor(f"HTTP {erro.code}: {detalhe}") from erro
    except (OSError, ValueError) as erro:
        raise ErroProvedor(str(erro)) from erro


# --------------------------------------------------------------------------
# Modelos e conversa
# --------------------------------------------------------------------------
def listar_modelos(pid: str | None, chave: str | None) -> list[tuple[str, str]]:
    """[(id, nome de exibição)] direto da API do provedor. Vazia sem chave ou sem internet."""
    if not pid or not chave:
        return []
    info = PROVEDORES[pid]
    try:
        dados = _http(f"{info['base']}/models" + ("?limit=100" if info["tipo"] == "anthropic" else ""),
                      _cabecalhos(pid, chave), timeout=10)
    except ErroProvedor:
        return []
    modelos = []
    for m in dados.get("data") or []:
        mid = str(m.get("id") or "").removeprefix("models/")  # o Gemini devolve "models/gemini-..."
        if mid and not any(p in mid.lower() for p in NAO_CHAT):
            modelos.append((mid, m.get("display_name") or m.get("name") or mid))
    if info["tipo"] != "anthropic":  # a Anthropic já devolve do mais novo para o mais antigo
        modelos.sort(key=lambda m: m[0])
    return modelos


def modelo_padrao(pid: str, modelos: list[tuple[str, str]]) -> str | None:
    """O primeiro modelo da lista que bate com os 'preferidos' do provedor; senão, o primeiro."""
    ids = [m for m, _ in modelos]
    for pedaco in PROVEDORES[pid]["preferidos"]:
        for mid in ids:
            if pedaco in mid:
                return mid
    return ids[0] if ids else None


def conversar(pid: str, chave: str, modelo: str, sistema: str, mensagens: list[dict]) -> str:
    """Manda a conversa e devolve o texto da resposta."""
    info = PROVEDORES[pid]
    if info["tipo"] == "anthropic":
        dados = _http(f"{info['base']}/messages", _cabecalhos(pid, chave),
                      {"model": modelo, "max_tokens": 1024, "system": sistema, "messages": mensagens})
        try:
            texto = "".join(b["text"] for b in dados["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as erro:
            raise ErroProvedor(f"resposta inesperada: {str(dados)[:100]}") from erro
    else:
        # Sem limite de tokens de propósito: modelos de raciocínio da OpenAI recusam "max_tokens"
        dados = _http(f"{info['base']}/chat/completions", _cabecalhos(pid, chave),
                      {"model": modelo, "messages": [{"role": "system", "content": sistema}] + mensagens})
        try:
            conteudo = dados["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as erro:
            raise ErroProvedor(f"resposta inesperada: {str(dados)[:100]}") from erro
        if isinstance(conteudo, list):  # alguns devolvem blocos [{type: text, text: ...}]
            conteudo = "".join(b.get("text", "") for b in conteudo if isinstance(b, dict))
        texto = conteudo or ""
    texto = texto.strip()
    if not texto:
        raise ErroProvedor("resposta vazia")
    return texto
