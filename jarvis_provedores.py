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
    """Falha ao falar com o provedor (sem chave, HTTP 4xx/5xx, sem internet...).

    `uso` vem preenchido quando o provedor cobrou tokens mesmo sem entregar resposta.
    """

    def __init__(self, mensagem: str, uso: dict | None = None) -> None:
        super().__init__(mensagem)
        self.uso = uso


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


# Parâmetros de economia que algum modelo recusou (HTTP 400): não mandar de novo para ele.
_RECUSADOS: dict[tuple[str, str], set[str]] = {}
# Como cada parâmetro aparece na mensagem de erro do provedor
_SINAIS_DE_ERRO = {"reasoning_effort": ("reasoning_effort", "reasoning"),
                   "output_config": ("output_config", "effort"),
                   "max_completion_tokens": ("max_completion_tokens",)}


def _postar(pid: str, modelo: str, url: str, cabecalhos: dict, corpo: dict, opcionais: tuple[str, ...]) -> dict:
    """POST que tira os parâmetros opcionais que o modelo não aceita e tenta de novo (uma vez).

    Uma recusa por parâmetro inválido (HTTP 400) não é cobrada: só custa uma ida e volta.
    """
    recusados = _RECUSADOS.setdefault((pid, modelo), set())
    corpo = {k: v for k, v in corpo.items() if k not in recusados}
    try:
        return _http(url, cabecalhos, corpo)
    except ErroProvedor as erro:
        texto = str(erro).lower()
        culpados = {k for k in opcionais if k in corpo and texto.startswith("http 400")
                    and any(sinal in texto for sinal in _SINAIS_DE_ERRO.get(k, (k,)))}
        if not culpados:
            raise
        recusados |= culpados
        return _http(url, cabecalhos, {k: v for k, v in corpo.items() if k not in culpados})


def conversar(pid: str, chave: str, modelo: str, sistema: str, mensagens: list[dict],
              max_saida: int = 700, esforco: str = "low") -> tuple[str, dict]:
    """Manda a conversa e devolve (texto, uso).

    uso = {"entrada": tokens enviados, "saida": tokens gerados (inclui o raciocínio),
           "raciocinio": parte da saída gasta pensando, quando o provedor informa}

    Economia:
      max_saida  teto de tokens da resposta (as respostas são faladas: curtas é melhor).
      esforco    "low" pede menos raciocínio aos modelos que pensam; "" não manda nada.
                 Se o modelo recusar o parâmetro, ele é tirado sozinho (ver _postar).
    """
    info = PROVEDORES[pid]
    if info["tipo"] == "anthropic":
        corpo = {"model": modelo, "max_tokens": max_saida, "system": sistema, "messages": mensagens}
        if esforco:
            corpo["output_config"] = {"effort": esforco}
        dados = _postar(pid, modelo, f"{info['base']}/messages", _cabecalhos(pid, chave), corpo, ("output_config",))
        try:
            texto = "".join(b.get("text", "") for b in dados["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as erro:
            raise ErroProvedor(f"resposta inesperada: {str(dados)[:100]}") from erro
        bruto = dados.get("usage") or {}
        uso = {"entrada": int(bruto.get("input_tokens", 0)) + int(bruto.get("cache_read_input_tokens") or 0)
                          + int(bruto.get("cache_creation_input_tokens") or 0),
               "saida": int(bruto.get("output_tokens", 0)), "raciocinio": 0}
        cortado = dados.get("stop_reason") == "max_tokens"
    else:
        corpo = {"model": modelo, "messages": [{"role": "system", "content": sistema}] + mensagens}
        opcionais: tuple[str, ...] = ()
        if pid == "openai":
            # A OpenAI usa max_completion_tokens (os modelos que pensam recusam max_tokens)
            corpo["max_completion_tokens"] = max_saida
            opcionais = ("max_completion_tokens",)
            if esforco:
                corpo["reasoning_effort"] = esforco  # modelos sem raciocínio recusam: sai sozinho
                opcionais += ("reasoning_effort",)
        else:
            corpo["max_tokens"] = max_saida
        dados = _postar(pid, modelo, f"{info['base']}/chat/completions", _cabecalhos(pid, chave), corpo, opcionais)
        try:
            escolha = dados["choices"][0]
            conteudo = escolha["message"]["content"]
        except (KeyError, IndexError, TypeError) as erro:
            raise ErroProvedor(f"resposta inesperada: {str(dados)[:100]}") from erro
        if isinstance(conteudo, list):  # alguns devolvem blocos [{type: text, text: ...}]
            conteudo = "".join(b.get("text", "") for b in conteudo if isinstance(b, dict))
        texto = conteudo or ""
        bruto = dados.get("usage") or {}
        detalhes = bruto.get("completion_tokens_details") or {}
        uso = {"entrada": int(bruto.get("prompt_tokens") or 0), "saida": int(bruto.get("completion_tokens") or 0),
               "raciocinio": int(detalhes.get("reasoning_tokens") or 0)}
        cortado = escolha.get("finish_reason") == "length"
    texto = texto.strip()
    if not texto:
        if cortado:  # gastou o teto inteiro pensando e não sobrou nada para a resposta
            raise ErroProvedor(f"o teto de {max_saida} tokens acabou antes da resposta (aumente JARVIS_MAX_SAIDA)", uso)
        raise ErroProvedor("resposta vazia", uso)
    return texto, uso
