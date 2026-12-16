"""Interface gráfica do Jarvis: chat + rede neural animada que reage à fala.

    pip install streamlit edge-tts python-dotenv
    streamlit run jarvis_app.py

Coloque na mesma pasta de jarvis_hibrido.py, jarvis_voz.py e jarvis_rede.html.
O cérebro é o mesmo do terminal (base -> docs -> Ollama -> API). Só a "casca" muda:
aqui o áudio é tocado no navegador, e a rede neural pulsa com o volume real da voz.
A voz vem da ElevenLabs se ELEVENLABS_API_KEY/ELEVENLABS_VOICE_ID estiverem no .env
ou tiverem sido digitadas na barra lateral; senão, da voz neural gratuita do Edge.

Chaves digitadas na barra lateral ficam só na memória daquela aba (st.session_state):
nada é gravado em disco, e elas somem quando a aba fecha ou o servidor reinicia.
"""

import base64
import json
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import jarvis_provedores as provedores
import jarvis_segredos as segredos
from jarvis_hibrido import Jarvis, modelos_api, modelos_ollama
from jarvis_voz import VozIndisponivel, gerar_mp3, remover_tags, status_elevenlabs

HTML_REDE = Path(__file__).with_name("jarvis_hud.html").read_text(encoding="utf-8")
ALTURA_REDE = 520
FONTES_GUARDAVEIS = ("llm-local", "llm-api", "docs")

st.set_page_config(page_title="J.A.R.V.I.S", page_icon="🔷", layout="wide")

# Casca de HUD: troca o visual padrão do Streamlit (balões, botões, sidebar) por painéis
# angulares em ciano. Os seletores usam data-testid, que é o que o Streamlit mantém estável.
CSS_HUD = """
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
:root { --c: 0, 216, 255; --ambar: 255, 170, 40; --titulo: "Orbitron", Consolas, monospace; --dados: "Share Tech Mono", Consolas, monospace; }
html, body, [data-testid="stApp"], .stMarkdown, p, li, input, textarea, button { font-family: var(--dados) !important; }
[data-testid="stApp"] {
  background:
    radial-gradient(ellipse at 50% 0%, rgba(var(--c), .10), transparent 60%),
    repeating-linear-gradient(0deg, rgba(var(--c), .03) 0 1px, transparent 1px 32px),
    repeating-linear-gradient(90deg, rgba(var(--c), .03) 0 1px, transparent 1px 32px),
    #02070a;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1180px; padding-top: 1.6rem; }
h1, h2, h3, [data-testid="stHeading"] * { font-family: var(--titulo) !important; letter-spacing: .25em; text-transform: uppercase;
  color: rgb(var(--c)) !important; text-shadow: 0 0 8px rgba(var(--c), .6); }

/* iframe do HUD com brilho */
[data-testid="stIFrame"], iframe { filter: drop-shadow(0 0 14px rgba(var(--c), .25)); }

/* sidebar = painel de controle */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #041219, #02070a) !important;
  border-right: 1px solid rgba(var(--c), .35); box-shadow: 4px 0 24px rgba(var(--c), .08); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: .85rem !important; }
[data-testid="stSidebar"] h2::before, [data-testid="stSidebar"] h3::before { content: "◢ "; }
[data-testid="stSidebar"] hr { border-color: rgba(var(--c), .25); }
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] { letter-spacing: .12em; text-transform: uppercase; font-size: .72rem !important; color: rgba(var(--c), .7) !important; }

/* botões angulares */
.stButton > button, [data-testid="stBaseButton-secondary"] {
  width: 100%; border-radius: 0 !important; border: 1px solid rgba(var(--c), .55) !important;
  background: rgba(var(--c), .06) !important; color: rgb(var(--c)) !important;
  font-family: var(--titulo) !important; font-size: .68rem !important; letter-spacing: .2em; text-transform: uppercase;
  clip-path: polygon(10px 0, 100% 0, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%, 0 10px);
  transition: background .15s, box-shadow .15s; }
.stButton > button:hover { background: rgba(var(--c), .22) !important; box-shadow: inset 0 0 14px rgba(var(--c), .5); }
.stButton > button p { font-family: var(--titulo) !important; }

/* mensagens do chat como painéis de dados */
[data-testid="stChatMessage"] { border-radius: 0; padding: .9rem 1.1rem; margin-bottom: .6rem;
  background: linear-gradient(90deg, rgba(var(--c), .09), rgba(var(--c), .02)) !important;
  border-left: 2px solid rgb(var(--c)); border-top: 1px solid rgba(var(--c), .2);
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  --c: var(--ambar); border-left: 0; border-right: 2px solid rgb(var(--ambar));
  background: linear-gradient(270deg, rgba(var(--ambar), .08), rgba(var(--ambar), .01)) !important; }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { border-radius: 0; background: transparent;
  border: 1px solid rgb(var(--c)); color: rgb(var(--c)); box-shadow: 0 0 8px rgba(var(--c), .5); }
[data-testid="stChatMessageContent"] { color: #d9f7ff; line-height: 1.55; }
[data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] { opacity: .8; }

/* status "pensando" */
[data-testid="stExpander"] details { border-radius: 0; border: 1px solid rgba(var(--ambar), .45); background: rgba(var(--ambar), .05); }
[data-testid="stExpander"] summary { font-family: var(--titulo) !important; font-size: .7rem; letter-spacing: .2em; text-transform: uppercase; color: rgb(var(--ambar)); }

/* entrada do chat = linha de comando */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent !important; }
[data-testid="stChatInput"] { border-radius: 0 !important; border: 1px solid rgba(var(--c), .6) !important;
  background: rgba(2, 12, 16, .92) !important; box-shadow: 0 0 18px rgba(var(--c), .18), inset 0 0 12px rgba(var(--c), .08);
  clip-path: polygon(14px 0, 100% 0, 100% calc(100% - 14px), calc(100% - 14px) 100%, 0 100%, 0 14px); }
[data-testid="stChatInput"] textarea { color: rgb(var(--c)) !important; caret-color: rgb(var(--c)); letter-spacing: .05em; }
[data-testid="stChatInput"] textarea::placeholder { color: rgba(var(--c), .45) !important; text-transform: uppercase; letter-spacing: .2em; }

/* alertas, barra de progresso, toggle, rádio */
[data-testid="stAlert"] > div { border-radius: 0 !important; }
[data-testid="stProgress"] div[role="progressbar"] > div > div { border-radius: 0 !important; }
[data-testid="stProgress"] div[role="progressbar"] > div > div > div { box-shadow: 0 0 8px rgb(var(--c)); }
code, pre { border-radius: 0 !important; }
::-webkit-scrollbar { width: 6px; } ::-webkit-scrollbar-thumb { background: rgba(var(--c), .4); }
</style>
"""
# Sem linhas em branco: o markdown encerra o bloco HTML na primeira linha vazia,
# e o resto do <style> apareceria como texto na página.
st.markdown("\n".join(linha for linha in CSS_HUD.splitlines() if linha.strip()), unsafe_allow_html=True)

# .env editado com o servidor rodando: relê, e refaz o status da voz e as listas de modelos.
# (Sem isso, o .env só seria lido quando o servidor sobe.)
ARQUIVO_ENV = Path(__file__).with_name(".env")
_data_env = ARQUIVO_ENV.stat().st_mtime if ARQUIVO_ENV.exists() else 0
if st.session_state.get("data_env") != _data_env:
    load_dotenv(ARQUIVO_ENV, override=True)
    if "data_env" in st.session_state:  # mudou desde a última rodada: descarta o que foi lido antes
        for item in ("eleven", "modelos_api"):
            st.session_state.pop(item, None)
    st.session_state.data_env = _data_env

# Chaves desta aba: liga antes de qualquer chamada ao cérebro ou à voz (ver jarvis_segredos.py)
st.session_state.setdefault("chaves", {})
segredos.usar_sessao(st.session_state.chaves)


# Arquivos que definem o Jarvis: se algum mudar, o objeto em cache é de uma versão velha.
MODULOS_DO_CEREBRO = ("jarvis_hibrido.py", "jarvis_provedores.py", "jarvis_segredos.py",
                      "jarvis_voz.py", "jarvis_web.py", "jarvis_classico.py", "jarvis_eliza.py")


def versao_do_cerebro() -> float:
    """A modificação mais recente entre os arquivos do cérebro."""
    pasta = Path(__file__).parent
    return max((pasta / nome).stat().st_mtime for nome in MODULOS_DO_CEREBRO if (pasta / nome).exists())


@st.cache_resource  # um único Jarvis vivo entre os reruns do Streamlit
def criar_jarvis(versao: float) -> Jarvis:
    """`versao` muda quando o código do cérebro muda: aí o cache cria um Jarvis novo,
    em vez de reaproveitar um objeto da versão antiga (que não teria os campos novos).
    Efeito colateral: o histórico da conversa recomeça depois de uma atualização."""
    return Jarvis()


def obter_jarvis() -> Jarvis:
    jarvis = criar_jarvis(versao_do_cerebro())
    if not all(hasattr(jarvis, campo) for campo in ("provedor", "modelo_local", "modelo_api", "nuvem")):
        criar_jarvis.clear()  # rede de segurança: sobrou um objeto antigo no cache
        jarvis = criar_jarvis(versao_do_cerebro())
    return jarvis


def motor_voz() -> str:
    """Qual voz vai falar, para o log de inicialização (sem chamada de rede)."""
    if not st.session_state.get("voz", True):
        return "desligada"
    if segredos.obter(segredos.ELEVEN_CHAVE) and segredos.obter(segredos.ELEVEN_VOZ):
        return "elevenlabs"
    return "edge neural"


def saudacao() -> bytes | None:
    """Áudio da saudação da inicialização. Só 3 frases possíveis: na ElevenLabs cada uma
    é cobrada uma única vez (fica em cache_voz/); no Edge é grátis."""
    if not st.session_state.get("voz", True):
        return None
    hora = datetime.now().hour
    periodo = "Bom dia, Senhor Pedro" if 5 <= hora < 12 else "Boa tarde, Senhor Pedro" if 12 <= hora < 18 else "Boa noite, Senhor Pedro"  # 0h-4h é noite
    try:
        return gerar_mp3(f"{periodo}. Todos os sistemas online. Em que posso ajudar?")
    except VozIndisponivel:
        return None  # sem voz: a inicialização acontece só com os sons


def nuvem_resumo() -> str:
    pid, chave = provedores.resolver(jarvis.provedor)
    if not chave:
        return "sem chave"
    if not pid:
        return "provedor ?"
    return f"{pid} · {jarvis.modelo_api or 'auto'}"


def telemetria(jarvis: Jarvis) -> dict:
    """Dados reais que os painéis laterais do HUD mostram."""
    eleven = st.session_state.get("eleven") or {}
    creditos = None
    if eleven.get("ok") and eleven.get("limite"):
        creditos = {"restantes": eleven["restantes"], "limite": eleven["limite"]}
    return {
        "modo": jarvis.modo,
        "modelo": jarvis.modelo_api if jarvis.modo == "api" else jarvis.modelo_local,
        "nuvem": nuvem_resumo(),
        "fonte": jarvis.ultima[2] if jarvis.ultima else "—",
        "docs": len(jarvis.docs.trechos),
        "mensagens": len(st.session_state.get("mensagens", [])),
        "voz": st.session_state.get("voz", True),
        "base": len(jarvis.base),
        "motorVoz": motor_voz(),
        "tokens": jarvis.tokens_usados(),
        "creditos": creditos,
    }


def desenhar_rede(area, estado: str, audio: bytes | None = None, boot: bool = False) -> None:
    """Redesenha o componente do HUD. estado: ocioso | pensando | falando.

    boot=True mostra a tela "Iniciar sistemas" (o clique libera o áudio no navegador).
    """
    voz_inicial = saudacao() if boot else None
    config = {
        "estado": estado,
        "audio": base64.b64encode(audio).decode("ascii") if audio else None,
        "boot": boot,
        "saudacao": base64.b64encode(voz_inicial).decode("ascii") if voz_inicial else None,
        "sons": st.session_state.get("sons", True),
        "painel": telemetria(jarvis),
        "id": uuid.uuid4().hex,  # garante que o navegador recrie o componente
    }
    with area:
        st.iframe(HTML_REDE.replace("__CONFIG__", json.dumps(config)), height=ALTURA_REDE)


def responder(jarvis: Jarvis, entrada: str) -> tuple[str, str]:
    """Roda a cadeia do Jarvis mostrando cada etapa num st.status."""
    with st.status("Processando…", expanded=False) as status:
        jarvis.ao_progresso = lambda mensagem: status.update(label=mensagem.capitalize())
        jarvis.ao_avisar = lambda mensagem: status.write(mensagem.strip())
        resultado = jarvis.responder(entrada)
        if resultado is None:  # no terminal ele pediria para ensinar; aqui usa a ELIZA
            resposta = jarvis.eliza.responder(entrada)
            jarvis.registrar(entrada, resposta, "eliza")
            resultado = (resposta, "eliza")
        status.update(label=f"Resposta via {resultado[1]}", state="complete")
    return resultado


# --------------------------------------------------------------------------
# Página
# --------------------------------------------------------------------------
jarvis = obter_jarvis()
st.session_state.setdefault("mensagens", [])
st.session_state.setdefault("modelo_local", jarvis.modelo_local)
st.session_state.setdefault("provedor", jarvis.provedor)

ROTULOS_CHAVES = {
    segredos.IA_CHAVE: "Chave da IA (qualquer provedor)",
    segredos.ELEVEN_CHAVE: "ElevenLabs API key",
    segredos.ELEVEN_VOZ: "ElevenLabs voice ID",
}


@st.cache_data(ttl=30, show_spinner=False)  # evita bater no Ollama a cada clique
def listar_ollama() -> list[str]:
    return modelos_ollama()


def listar_api(escolha: str) -> list[tuple[str, str]]:
    """Modelos do provedor em uso para a chave em uso. Guardado na sessão (não em cache
    global, que é compartilhado entre abas e ficaria indexado pela chave)."""
    cache = st.session_state.setdefault("modelos_api", {})
    if escolha not in cache:
        cache[escolha] = modelos_api(escolha)
    return cache[escolha]


def nome_provedor(pid: str) -> str:
    return "Automático (pela chave)" if pid == "auto" else provedores.PROVEDORES[pid]["nome"]


def esquecer_listas() -> None:
    for item in ("modelos_api", "eleven"):
        st.session_state.pop(item, None)
    listar_ollama.clear()


def carregar_chaves() -> None:
    """Callback do formulário: move o que foi digitado para st.session_state.chaves e
    esvazia os campos, para a chave não ficar guardada também no estado do widget."""
    novas = {}
    for nome in ROTULOS_CHAVES:
        valor = st.session_state.get(f"campo_{nome}", "").strip()
        st.session_state[f"campo_{nome}"] = ""
        if valor:
            novas[nome] = valor
    st.session_state.chaves.update(novas)
    esquecer_listas()
    st.session_state.aviso_chaves = (f"{len(novas)} credencial(is) carregada(s) só nesta sessão."
                                     if novas else "Nada digitado.")


def escolher_modelo(rotulo: str, chave: str, opcoes: list[tuple[str, str]], ajuda: str) -> str:
    """Selectbox com os modelos encontrados; sem lista (offline/sem chave), campo de texto livre."""
    atual = st.session_state[chave]
    if not opcoes:
        return st.text_input(rotulo, key=chave, help=ajuda + " Lista indisponível agora: digite o nome.")
    ids = [i for i, _ in opcoes]
    if atual not in ids and f"{atual}:latest" in ids:  # Ollama: "llama3.2" == "llama3.2:latest"
        atual = st.session_state[chave] = f"{atual}:latest"
    if atual not in ids:  # o modelo do .env pode não estar na lista: mantém como opção
        ids.insert(0, atual)
    nomes = dict(opcoes)
    return st.selectbox(rotulo, ids, key=chave, help=ajuda,
                        format_func=lambda i: f"{nomes[i]} · {i}" if nomes.get(i, i) != i else i)

with st.sidebar:
    st.header("Controle")
    jarvis.modo = st.radio(
        "Cérebro", ["auto", "local", "api"], index=["auto", "local", "api"].index(jarvis.modo),
        help="auto: tenta o Ollama e, se falhar, a API.",
    )

    with st.expander("Credenciais da sessão", icon=":material/key:"):
        st.caption("Ficam só na memória desta aba. Nada é gravado em disco; "
                   "somem ao fechar a aba ou reiniciar o servidor. Têm prioridade sobre o .env.")
        with st.form("form_chaves", border=False):
            for nome, rotulo in ROTULOS_CHAVES.items():
                st.text_input(rotulo, key=f"campo_{nome}", placeholder="deixe vazio para manter",
                              type="password" if nome != segredos.ELEVEN_VOZ else "default")
            st.form_submit_button("Carregar na sessão", on_click=carregar_chaves)
        if aviso := st.session_state.pop("aviso_chaves", None):
            st.toast(aviso)
        for nome, rotulo in ROTULOS_CHAVES.items():
            st.caption(f"{rotulo}: {segredos.origem(nome)} · {segredos.mascarar(segredos.obter(nome))}")
        if st.button("Esquecer chaves da sessão"):
            st.session_state.chaves.clear()
            esquecer_listas()
            st.rerun()

    st.subheader("Modelos")
    jarvis.modelo_local = escolher_modelo(
        "Ollama (local)", "modelo_local", [(m, m) for m in listar_ollama()],
        "Modelos já baixados. Para outros: ollama pull NOME.")

    jarvis.provedor = st.selectbox(
        "Provedor da IA na nuvem", ["auto", *provedores.PROVEDORES], key="provedor", format_func=nome_provedor,
        help="Automático reconhece pelo começo da chave (sk-ant-, gsk_, AIza, sk-or-...). "
             "DeepSeek e Mistral não dá para reconhecer: escolha aqui.")
    pid, chave_ia = provedores.resolver(jarvis.provedor)
    if not chave_ia:
        jarvis.modelo_api = ""
        st.caption("Sem chave de IA na nuvem: só o Ollama responde. Coloque uma em Credenciais da sessão.")
    elif not pid:
        jarvis.modelo_api = ""
        st.warning("Não reconheci o provedor pela chave. Escolha na lista acima.")
    else:
        lista = listar_api(jarvis.provedor)
        chave_modelo = f"modelo_api_{pid}"  # cada provedor lembra o seu modelo
        if chave_modelo not in st.session_state:
            st.session_state[chave_modelo] = jarvis.modelo_api if jarvis.modelo_api in dict(lista) \
                else provedores.modelo_padrao(pid, lista) or ""
        jarvis.modelo_api = escolher_modelo(
            f"Modelo · {provedores.PROVEDORES[pid]['nome']}", chave_modelo, lista,
            "Lista vem da própria API do provedor, conforme a sua chave.")
        origem = "sessão" if segredos.obter(segredos.IA_CHAVE) else ".env"
        st.caption(f"Chave {origem} · {segredos.mascarar(chave_ia)}")
    if st.button("Atualizar listas"):
        esquecer_listas()
        st.rerun()
    st.toggle("Falar as respostas", value=True, key="voz")
    st.toggle("Sons da interface", value=True, key="sons", help="Bipes de inicialização, processando e resposta.")
    if st.button("Reiniciar sistemas", help="Mostra de novo a sequência de inicialização."):
        st.session_state.iniciado = False

    st.subheader("Gasto na nuvem")
    area_gasto = st.container()  # preenchido no fim da página, depois da resposta (ver painel_gasto)
    if st.button("Zerar contador"):
        jarvis.zerar_gasto()
        st.rerun()

    st.subheader("Protocolos")
    if st.button("Guardar última resposta na base"):
        if jarvis.ultima and jarvis.ultima[2] in FONTES_GUARDAVEIS:
            jarvis.guardar()
            st.toast("Guardado. Da próxima vez respondo direto da base.")
        else:
            st.toast("Só dá para guardar respostas do modelo ou dos documentos.")
    if st.button("Reindexar anotações"):
        with st.spinner("Lendo a pasta docs/…"):
            jarvis.docs.carregar()
        st.toast(f"{len(jarvis.docs.trechos)} trechos indexados.")
    if st.button("Limpar conversa"):
        jarvis.historico.clear()
        st.session_state.mensagens = []
    if st.button("Verificar status"):  # sob demanda: checar o Ollama pode levar 2 s
        st.code(jarvis.status(), language=None)

    st.divider()
    st.subheader("ElevenLabs")
    if st.button("Atualizar créditos"):  # sob demanda: faz uma chamada HTTP
        st.session_state.eleven = status_elevenlabs()
    if "eleven" not in st.session_state:  # só na primeira vez: é uma chamada HTTP
        st.session_state.eleven = status_elevenlabs()
    eleven = st.session_state.eleven
    if not eleven["ok"]:
        st.error(eleven["mensagem"])
    elif "limite" not in eleven:
        st.warning(eleven["mensagem"])
    else:
        st.success(f"{eleven['mensagem']} · plano {eleven['plano']}")
        st.progress(min(eleven["usados"] / eleven["limite"], 1.0) if eleven["limite"] else 1.0)
        st.caption(f"{eleven['restantes']:,} de {eleven['limite']:,} créditos restantes".replace(",", "."))
        if eleven["renovacao"]:
            st.caption("Renova em " + datetime.fromtimestamp(eleven["renovacao"]).strftime("%d/%m/%Y"))

area_rede = st.empty()
# Inicialização: na primeira abertura da aba (ou depois de "Reiniciar sistemas").
primeira_vez = not st.session_state.get("iniciado")
st.session_state.iniciado = True
desenhar_rede(area_rede, "ocioso", boot=primeira_vez)

if not st.session_state.mensagens:
    st.caption("Às suas ordens. Busco na base, nas suas anotações, na web e no modelo, nessa ordem.")

def painel_gasto() -> None:
    """Contadores de tokens/custo. Desenhado por último para já incluir a resposta desta rodada."""
    g = jarvis.gasto
    col1, col2 = st.columns(2)
    col1.metric("Chamadas", g["chamadas"])
    col2.metric("Tokens", f"{jarvis.tokens_usados():,}".replace(",", "."))
    detalhe = f"{g['entrada']:,} de entrada · {g['saida']:,} de saída".replace(",", ".")
    if g["raciocinio"]:
        detalhe += f" ({g['raciocinio']:,} pensando)".replace(",", ".")
    st.caption(detalhe)
    if (custo := jarvis.custo(g)) is not None:
        st.caption(f"Custo estimado: ~US$ {custo:.4f}".replace(".", ","))
    else:
        st.caption("Custo: defina JARVIS_PRECO_ENTRADA e JARVIS_PRECO_SAIDA no .env para estimar.")
    if jarvis.limite_tokens:
        st.progress(min(jarvis.tokens_usados() / jarvis.limite_tokens, 1.0),
                    text=f"Limite da sessão: {jarvis.tokens_usados():,} de {jarvis.limite_tokens:,}".replace(",", "."))


def legenda(fonte: str, uso: dict | None) -> str:
    """'▸ fonte: llm-api · gpt-4o-mini · 812 → 95 tokens · ~US$ 0,00018'"""
    texto = f"▸ fonte: {fonte}"
    if uso:
        texto += f" · {uso['modelo']} · {uso['entrada']} → {uso['saida']} tokens"
        if uso.get("raciocinio"):
            texto += f" ({uso['raciocinio']} pensando)"
        if uso.get("custo") is not None:
            texto += f" · ~US$ {uso['custo']:.5f}".replace(".", ",")
    return texto


for mensagem in st.session_state.mensagens:
    with st.chat_message(mensagem["papel"]):
        st.markdown(remover_tags(mensagem["texto"]))  # tags de emoção só servem para a voz
        if mensagem.get("fonte"):
            st.caption(legenda(mensagem["fonte"], mensagem.get("uso")))

entrada = st.chat_input("Aguardando comando…")
if entrada:
    st.session_state.mensagens.append({"papel": "user", "texto": entrada})
    with st.chat_message("user"):
        st.markdown(entrada)

    desenhar_rede(area_rede, "pensando")
    with st.chat_message("assistant"):
        gastos: list[dict] = []
        jarvis.ao_gastar = gastos.append  # só o gasto DESTA resposta
        resposta, fonte = responder(jarvis, entrada)
        uso = gastos[-1] if gastos and fonte == "llm-api" else None
        st.markdown(remover_tags(resposta))
        st.caption(legenda(fonte, uso))
    st.session_state.mensagens.append({"papel": "assistant", "texto": resposta, "fonte": fonte, "uso": uso})

    audio = None
    if st.session_state.voz:
        try:
            audio = gerar_mp3(resposta)
        except VozIndisponivel as erro:
            st.toast(f"Sem voz agora: {erro}")
    desenhar_rede(area_rede, "falando" if audio else "ocioso", audio)

with area_gasto:
    painel_gasto()
