"""Chaves de API que vivem só na memória, sem gravar nada em disco.

Ordem de busca de uma chave (a primeira que existir vence):
  1. SESSÃO    digitada na interface (Streamlit): vale só para aquela aba do navegador
               e some quando a aba fecha ou o servidor reinicia.
  2. PROCESSO  digitada no terminal com /chave: vale até fechar o programa.
  3. AMBIENTE  .env ou variável do sistema (o jeito antigo, continua funcionando).

Nada daqui é escrito em arquivo, log ou os.environ (que seria herdado por subprocessos).

Por que ContextVar na sessão: o Streamlit roda cada aba na sua própria thread. Cada rodada
do script chama usar_sessao() logo no início com o dicionário daquela aba, então uma aba
nunca enxerga a chave de outra.
"""

import os
from contextvars import ContextVar

IA_CHAVE = "JARVIS_IA_KEY"  # chave de IA de qualquer provedor (ver jarvis_provedores.py)
ELEVEN_CHAVE = "ELEVENLABS_API_KEY"
ELEVEN_VOZ = "ELEVENLABS_VOICE_ID"
NOMES = (IA_CHAVE, ELEVEN_CHAVE, ELEVEN_VOZ)

_sessao: ContextVar[dict | None] = ContextVar("jarvis_segredos_sessao", default=None)
_processo: dict[str, str] = {}


def usar_sessao(chaves: dict | None) -> None:
    """Liga as chaves da sessão atual (Streamlit). Chame no início de cada rodada do script."""
    _sessao.set(chaves)


def definir(nome: str, valor: str) -> None:
    """Guarda uma chave na memória do processo (terminal). Valor vazio apaga."""
    if valor.strip():
        _processo[nome] = valor.strip()
    else:
        _processo.pop(nome, None)


def esquecer() -> None:
    """Apaga as chaves guardadas no processo (as da sessão são apagadas pela interface)."""
    _processo.clear()


def obter(nome: str) -> str | None:
    sessao = _sessao.get()
    if sessao and sessao.get(nome):
        return sessao[nome]
    return _processo.get(nome) or os.getenv(nome) or None


def origem(nome: str) -> str:
    """De onde vem a chave em uso: 'sessão', 'memória', '.env' ou 'ausente' (para a interface)."""
    sessao = _sessao.get()
    if sessao and sessao.get(nome):
        return "sessão"
    if _processo.get(nome):
        return "memória"
    if os.getenv(nome):
        return ".env"
    return "ausente"


def mascarar(valor: str | None) -> str:
    """'sk-ant-api03-abc...xyz9' -> 'sk-a…xyz9', para mostrar sem expor."""
    if not valor:
        return "—"
    return f"{valor[:4]}…{valor[-4:]}" if len(valor) > 12 else "••••"
