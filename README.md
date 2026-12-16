# Jarvis

Projeto de estudos: um assistente pessoal em Python que começou como um chatbot de regras e evoluiu, passo a passo, até uma assistente com **cérebro local (Ollama)**, **busca nas suas anotações (RAG)**, **web** (clima, notícias), **voz** (ElevenLabs, Edge, Windows) e uma **interface com HUD** no navegador.

Tudo funciona em cadeia com fallback: se uma fonte falha, tenta a próxima, e o Jarvis nunca fica mudo.

## Como a resposta é decidida

```
pergunta
  1. BASE      frases que você ensinou (conhecimento.json, busca TF-IDF)
  2. CLIMA     tempo/temperatura/chuva -> Open-Meteo (dado ao vivo)
  3. DOCS      trechos das suas anotações (pasta docs/, .txt e .md) viram contexto
  4. WEB       notícias, cotações, "pesquise..." -> DuckDuckGo, e o modelo resume
  5. LLM LOCAL Ollama na sua máquina (sem chave, sem internet)
  6. LLM API   IA na nuvem (Claude, GPT, Gemini, Groq...), só se o local falhar E houver chave
  7. WEB       plano B: sem modelo, lê o começo dos resultados da busca
  8. APRENDER  pede para você ensinar (só no terminal)
  9. ELIZA     último recurso, para nunca ficar mudo
```

A fala segue outra cadeia: **ElevenLabs → Edge (neural, grátis) → voz do Windows (offline)**.

## Estrutura

| Arquivo | O que é |
|---|---|
| `jarvis_classico.py` | Versão inicial: aprende frases com você (stdlib pura). |
| `jarvis_tfidf.py` | Mesma ideia, mas a busca compara palavras (TF-IDF). |
| `jarvis_eliza.py` | Estilo ELIZA (1966): regras e regex. |
| `jarvis_hibrido.py` | O Jarvis completo: a cadeia acima, no terminal. |
| `jarvis_web.py` | Clima (Open-Meteo) e busca (DuckDuckGo). |
| `jarvis_voz.py` | Texto para fala, com motores trocáveis e fallback. |
| `jarvis_provedores.py` | IA na nuvem: Anthropic, OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Mistral e xAI. |
| `jarvis_segredos.py` | Chaves de API só na memória (sessão, terminal ou `.env`, nessa ordem). |
| `jarvis_app.py` | Interface Streamlit (chat + HUD + status da ElevenLabs). |
| `jarvis_hud.html` | HUD animado, que reage ao volume real da voz. |
| `jarvis_rede.html` | HUD antigo (grafo de camadas), mantido de reserva. |
| `docs/` | Suas anotações (`.txt` e `.md`), base do RAG. |
| `conhecimento.json` | O que você ensinou ao Jarvis. |
| `cache_voz/` | MP3s já gerados pela ElevenLabs (não paga duas vezes pela mesma frase). |
| `.env` | Chaves e configurações (**não vá para o git**). Modelo em `.env.example`. |
| `.streamlit/config.toml` | Tema do HUD e servidor restrito a `localhost`. |

## 1. Instalação

Requer Python 3.10 ou superior (testado com 3.13). Funciona no **Linux** e no **Windows**.

### Linux (Ubuntu, Debian, Mint, Pop!_OS…)

```bash
# pacotes do sistema: venv do Python e o eSpeak NG (voz offline do pyttsx3)
sudo apt update
sudo apt install python3 python3-venv python3-pip espeak-ng

# ambiente virtual e dependências
cd ~/Documentos/Projeto/Bots/jarvis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Em outras distros, troque o `apt` pelo gerenciador delas (Fedora: `sudo dnf install python3 espeak-ng`; Arch: `sudo pacman -S python espeak-ng`). O `espeak-ng` é opcional: sem ele, só a voz offline fica fora, e o Jarvis fala pela ElevenLabs ou pelo Edge.

Toda vez que abrir um terminal novo, ative o ambiente antes de rodar: `source .venv/bin/activate`.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Depois, crie o seu `.env` a partir do modelo (no Linux, `cp .env.example .env`; no Windows, `copy .env.example .env`). Todas as chaves são opcionais, e você pode deixá-las vazias e digitá-las na interface (seção 4.1).

O `requirements.txt` lista só o que o Jarvis usa, com as versões testadas. O arquivo `requirements-ambiente-antigo.txt` é a lista completa do ambiente de antes (inclui PyTorch, Coqui TTS e outros pacotes de experimentos); pode apagá-lo quando quiser.

## 2. LLM local com Ollama

O Ollama roda o modelo no seu PC: sem chave, sem custo e sem enviar nada para fora.

1. Instale o Ollama:
   - **Linux:** `curl -fsSL https://ollama.com/install.sh | sh` (instala e cria o serviço `ollama` no systemd).
   - **Windows:** baixe em <https://ollama.com/download>.
2. Baixe um modelo (o padrão do projeto é o `llama3.2`, com cerca de 2 GB):

   ```bash
   ollama pull llama3.2
   ollama list          # confirma que o modelo apareceu
   ```

3. O Ollama sobe um servidor em `http://localhost:11434`. Se ele não estiver rodando:
   - **Linux:** `sudo systemctl start ollama` (ou `ollama serve` num terminal à parte). Para conferir: `systemctl status ollama`.
   - **Windows:** abra o app do Ollama ou use `ollama serve`.
4. Para usar outro modelo ou outro endereço, defina no `.env`:

   ```
   OLLAMA_MODEL=llama3.2
   OLLAMA_URL=http://localhost:11434
   ```

Teste rápido: `ollama run llama3.2 "Diga olá em português"`.

## 3. Suas anotações (RAG)

Coloque arquivos `.txt` ou `.md` na pasta `docs/`. O Jarvis os divide em trechos, indexa com TF-IDF e entrega os mais relevantes ao modelo como contexto.

- Para reindexar depois de mudar os arquivos: `/recarregar` no terminal, ou o botão **Reindexar anotações** no Streamlit.
- **Privacidade:** os trechos das suas anotações **não** são enviados à IA na nuvem. Para permitir, use `JARVIS_DOCS_NA_API=1`. Com o Ollama, eles ficam no seu PC.

## 4. IA na nuvem (opcional)

É o plano B quando o Ollama está fora do ar, ou o cérebro principal no modo `api`. Serve a chave de qualquer um destes provedores:

| Provedor | Começo da chave | Onde conseguir | Variável no `.env` |
|---|---|---|---|
| Anthropic (Claude) | `sk-ant-` | console.anthropic.com | `ANTHROPIC_API_KEY` |
| OpenAI (ChatGPT) | `sk-proj-` / `sk-` | platform.openai.com | `OPENAI_API_KEY` |
| Google Gemini | `AIza` | aistudio.google.com | `GEMINI_API_KEY` |
| Groq | `gsk_` | console.groq.com | `GROQ_API_KEY` |
| OpenRouter | `sk-or-` | openrouter.ai | `OPENROUTER_API_KEY` |
| DeepSeek | `sk-` (igual à OpenAI) | platform.deepseek.com | `DEEPSEEK_API_KEY` |
| Mistral | sem prefixo | console.mistral.ai | `MISTRAL_API_KEY` |
| xAI (Grok) | `xai-` | console.x.ai | `XAI_API_KEY` |

**Provedor automático ou escolhido.** Em **Provedor da IA na nuvem** (barra lateral), ou com `JARVIS_PROVEDOR` no `.env`, o padrão é **Automático**: o Jarvis reconhece o provedor pelo começo da chave. DeepSeek e Mistral não dá para reconhecer assim, então escolha na lista. Se a chave não for reconhecida, a interface avisa.

Sem nenhuma chave, essa etapa simplesmente fica desligada.

### 4.1 Chaves só durante a sessão (sem gravar nada)

Útil em um PC que não é o seu ou quando a chave está em outra máquina. Em vez de escrever no `.env`:

- **Interface:** barra lateral > **Credenciais da sessão**. Cole a chave da IA (de qualquer provedor) e/ou a da ElevenLabs e o ID da voz, e clique em **Carregar na sessão**.
- **Terminal:** `/chave ia` ou `/chave elevenlabs`. A digitação não aparece na tela e o provedor é detectado na hora.

Como funciona:
- A chave fica só na memória: na interface, dentro da sessão daquela aba (`st.session_state`); no terminal, dentro do processo. Nada vai para disco, log ou `os.environ`.
- Ela some ao fechar a aba (ou o terminal), ao reiniciar o servidor, ou na hora, com **Esquecer chaves da sessão** (`/esquecer` no terminal).
- Tem prioridade sobre o `.env`. A barra lateral mostra de onde vem cada chave em uso (`sessão`, `memória`, `.env` ou `ausente`), com o valor mascarado (`sk-a…1234`).
- O servidor só aceita conexões desta máquina (`address = "localhost"` em `.streamlit/config.toml`), para ninguém na rede usar a chave carregada. Para liberar o acesso pela rede, mude essa linha, mas lembre que, sem HTTPS, a chave trafega aberta.

### 4.2 Escolher o modelo

O modelo não fica fixo no código. O `.env` define só o inicial (`OLLAMA_MODEL`, `JARVIS_MODELO_API`); vazio, o Jarvis escolhe um modelo razoável da lista do provedor.

- **Interface:** barra lateral > **Modelos**. A lista do Ollama mostra os modelos já baixados (`ollama pull NOME` para baixar outros). A lista da nuvem vem da própria API do provedor (`GET /models`), conforme a sua chave, então modelos novos aparecem sem mudar o código. Modelos que não conversam (voz, imagem, embeddings) ficam fora. Cada provedor lembra o modelo escolhido. Sem Ollama ou sem chave, o campo vira texto livre. O botão **Atualizar listas** busca de novo.
- **Terminal:** `/modelos` lista os dois; `/modelo local qwen3:8b` ou `/modelo api NOME` troca na hora; `/provedor groq` (ou `auto`) escolhe o provedor.
- O HUD mostra o modelo em uso no painel **SISTEMA**.

### 4.3 Economia de tokens

O que mais pesa na conta é o histórico reenviado a cada pergunta, que cresce durante a conversa. O Jarvis economiza assim (só na nuvem; o Ollama não muda):

| Variável no `.env` | Padrão | O que faz |
|---|---|---|
| `JARVIS_HISTORICO_API` | `6` | Mensagens antigas enviadas à nuvem (o Ollama recebe 20) |
| `JARVIS_MAX_SAIDA` | `700` | Teto de tokens por resposta. Como as respostas são faladas, curto também economiza crédito da ElevenLabs |
| `JARVIS_ESFORCO` | `low` | Pede menos raciocínio aos modelos que "pensam" (cobrado como saída). Se o modelo não aceitar, o parâmetro sai sozinho e não é mandado de novo |
| `JARVIS_LIMITE_TOKENS` | `0` | Limite por sessão: ao passar, a nuvem desliga até zerar o contador. `0` = sem limite |
| `JARVIS_PRECO_ENTRADA` / `JARVIS_PRECO_SAIDA` | vazio | US$ por 1 milhão de tokens do seu modelo, só para estimar o custo |

Onde ver o gasto:
- **Em cada resposta da nuvem:** `▸ fonte: llm-api · gpt-4o-mini · 812 → 95 tokens · ~US$ 0,00018`.
- **Na barra lateral, em Gasto na nuvem:** chamadas, tokens, custo estimado, barra do limite e o botão **Zerar contador**.
- **No HUD:** o total aparece no painel SISTEMA (linha TOKENS).
- **No terminal:** depois de cada resposta, e com `/gasto` (`/gasto zerar` recomeça a conta).

Se aparecer "o teto de 700 tokens acabou antes da resposta", o modelo gastou tudo pensando: aumente `JARVIS_MAX_SAIDA` ou troque por um modelo que não pensa (como o `gpt-4o-mini`). Esses tokens são cobrados e entram na conta.

Dicas: no modo `auto`, o Ollama responde primeiro e a nuvem só entra se ele falhar. E `/guardar` (ou o botão **Guardar última resposta na base**) faz a mesma pergunta ser respondida de graça da próxima vez.

## 5. Web: clima e busca

Funciona sem chave nenhuma.

- **Clima:** perguntas como "qual a temperatura em Guarabira?" ou "vai chover amanhã em Curitiba?" vão direto à Open-Meteo, antes do modelo.
- **Busca:** perguntas com "notícias", "cotação", "dólar", "placar" ou "pesquise..." vão ao DuckDuckGo, e o modelo resume. Sem modelo, o Jarvis lê o começo dos resultados.

Configurações opcionais no `.env`:

```
JARVIS_CIDADE=Guarabira      # usada quando a pergunta de clima não cita cidade
JARVIS_PAIS=BR               # ajuda a achar a cidade certa
JARVIS_WEB=0                 # desliga toda a web
```

**Privacidade:** o nome da cidade vai para a Open-Meteo e a sua pergunta vai para o DuckDuckGo.

## 6. Voz

O Jarvis fala as respostas numa thread própria, com três motores em cadeia:

| Motor | Qualidade | Custo | Precisa de |
|---|---|---|---|
| **ElevenLabs** | a mais humana, entende tags como `[laughs]` | gasta créditos | chave e ID da voz |
| **Edge** (`pt-BR-AntonioNeural`) | boa, neural | grátis | internet |
| **Sistema** (pyttsx3) | robótica | grátis | nada (offline); no Linux, o pacote `espeak-ng` |

Por padrão a ordem é essa. Para forçar um motor: `JARVIS_MOTOR_VOZ=elevenlabs`, `edge` ou `sistema`.

### 6.1 ElevenLabs

1. Crie uma conta em <https://elevenlabs.io> e gere uma chave em **Developers > API Keys**.
2. Na chave, ative a permissão **Usuário > Acesso** (`user_read`). Sem ela a voz funciona, mas o painel não consegue mostrar os créditos.
3. Escolha uma voz e copie o ID.

   **Atenção ao plano gratuito:** ele **não** permite vozes da *Voice Library* pela API (erro `HTTP 402: Free users cannot use library voices via the API`). Use vozes **premade**, que aparecem em **Vozes > Minhas Vozes**. Em cada voz, o menu (⋮) tem *Copiar ID da voz*.

4. Coloque no `.env`:

   ```
   ELEVENLABS_API_KEY=sua-chave
   ELEVENLABS_VOICE_ID=id-da-voz
   ```

5. Teste (com o ambiente ativado):

   ```bash
   python jarvis_voz.py
   ```

   O status deve listar `elevenlabs` na cadeia e **não** mostrar a linha `falharam na última fala`. Se aparecer, a mensagem diz o motivo (créditos, voz bloqueada, chave sem permissão...).

**Sotaque.** As vozes premade são em inglês, e o modelo `eleven_v3` fala português com elas. Vozes britânicas (como a Alice) tendem a sair com português de Portugal. Vozes americanas (como a Jessica) soaram mais brasileiras nos testes do projeto. Vozes brasileiras de verdade só pela Voice Library, com plano pago.

**Créditos.** Cada caractere enviado gasta 1 crédito. O Jarvis guarda cada áudio em `cache_voz/`: a mesma frase com a mesma voz nunca é cobrada duas vezes. Trocar a voz, o modelo ou a estabilidade gera novas frases e novo gasto.

Variáveis opcionais:

```
ELEVENLABS_MODEL=eleven_v3        # o que entende as tags de emoção
ELEVENLABS_ESTABILIDADE=0.5       # 0.0 criativa | 0.5 natural | 1.0 estável
```

### 6.2 Edge e voz do sistema

Não precisam de chave. Ajustes opcionais:

```
JARVIS_VOZ_EDGE=pt-BR-AntonioNeural     # feminina: pt-BR-FranciscaNeural
JARVIS_RITMO_EDGE=-5%
JARVIS_TOM_EDGE=+0Hz
JARVIS_VOZ=maria                        # parte do nome da voz do sistema (Linux: pt-br, do eSpeak)
JARVIS_VELOCIDADE=185                   # palavras por minuto (voz do sistema)
```

Para listar as vozes do Edge: `edge-tts --list-voices`.

### 6.3 Pronúncia de siglas

O texto passa por uma limpeza antes de ser falado (markdown, listas, códigos como `A01:2021`, siglas). Para ensinar uma pronúncia, crie `pronuncia.json` ao lado do `jarvis_voz.py`:

```json
{"Kubernetes": "cubernétis", "SIGAWMS": "siga w m s"}
```

## 7. Como rodar

Antes de tudo, ative o ambiente virtual no terminal:

```bash
source .venv/bin/activate        # Linux
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
```

Os comandos abaixo são iguais nos dois sistemas.

### Terminal

```bash
python jarvis_hibrido.py
```

Comandos: `/ajuda`, `/status`, `/modo auto|local|api`, `/modelos`, `/modelo local|api NOME`, `/provedor X`, `/chave ia|elevenlabs`, `/esquecer`, `/voz on|off`, `/calar`, `/guardar`, `/recarregar`, `/limpar`, `/sair`.

`/guardar` salva a última resposta do modelo na base: da próxima vez o Jarvis responde direto, sem chamar o modelo.

### Interface gráfica (Streamlit)

```bash
python -m streamlit run jarvis_app.py
```

Abre em `http://localhost:8501`. Tem o chat, o HUD estilo J.A.R.V.I.S. (reator arc com anéis girando, radar, espectro e osciloscópio que seguem o volume real da voz, painéis com o cérebro, a fonte da resposta, os documentos e os créditos da voz), a escolha do cérebro e o painel da ElevenLabs. O tema escuro fica em `.streamlit/config.toml`.

**Inicialização:** na primeira abertura da aba aparece **▶ INICIAR SISTEMAS**. O clique é necessário porque o navegador bloqueia som até o usuário interagir com a página. Depois do clique, o reator acende, um log mostra a checagem com dados reais (base, docs, cérebro e modelo, voz), com um bipe por linha, os painéis aparecem e o Jarvis fala uma saudação conforme a hora. São só três frases possíveis, então na ElevenLabs cada uma é cobrada uma única vez (cache). Os sons são sintetizados no navegador, sem arquivos de áudio. Na barra lateral: **Sons da interface** liga e desliga os bipes, e **Reiniciar sistemas** repete a sequência.

O painel **ElevenLabs** na barra lateral mostra o status da API e quantos créditos restam. Para os créditos aparecerem, a chave precisa da permissão `user_read` (passo 2 da seção 6.1).

**Depois de mudar o código, reinicie o servidor** (`Ctrl+C` e rode de novo). O `F5` não basta: o Streamlit mantém o Jarvis antigo em memória.

## 8. Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| A voz sai do próprio PC (robótica) | A ElevenLabs falhou e caiu no fallback | Rode `python jarvis_voz.py` e leia `falharam na última fala` |
| `HTTP 402 ... library voices` | Voz da biblioteca no plano gratuito | Use uma voz premade (seção 6.1) |
| `HTTP 401 ... user_read` no painel | Chave sem permissão de leitura do usuário | Ative **Usuário > Acesso** na chave |
| Resposta "não sei" para clima ou notícias | Servidor Streamlit com código antigo | Reinicie o Streamlit |
| `ollama: inativo` no `/status` | Servidor do Ollama parado | Abra o app do Ollama ou rode `ollama serve` |
| "diga a cidade" no clima | Pergunta sem cidade e sem `JARVIS_CIDADE` | Cite a cidade ou defina a variável |
| `ConnectionResetError WinError 10054` no terminal do Streamlit | Ruído do asyncio no Windows ao fechar a aba | Pode ignorar |
| `streamlit: command not found` ou `No module named ...` (Linux) | Ambiente virtual não ativado | `source .venv/bin/activate` |
| `ensurepip is not available` ao criar o `.venv` (Linux) | Falta o pacote do venv | `sudo apt install python3-venv` |
| Voz do sistema falha com erro de `eSpeak` (Linux) | Falta o eSpeak NG | `sudo apt install espeak-ng` |
| Sem som nenhum (Linux) | Sem saída de áudio padrão para o pygame | Confira a saída no PipeWire/PulseAudio (`pactl info`) |
| `ollama: inativo` no Linux | Serviço parado | `sudo systemctl start ollama` |

## 9. Segurança

- O `.env` guarda chaves: **não o publique** nem o versione. Se uma chave vazar, revogue e gere outra.
- Dados que saem do seu PC: o texto falado vai à ElevenLabs e ao Edge; a cidade vai à Open-Meteo; buscas vão ao DuckDuckGo; perguntas vão ao provedor de IA na nuvem apenas se o Ollama falhar (ou no modo `api`) e houver chave.
- As suas anotações em `docs/` só vão à IA na nuvem se você definir `JARVIS_DOCS_NA_API=1`.

## 10. O que já foi feito

**Cérebro**
- [x] Chatbot que aprende frases e grava em `conhecimento.json` (`jarvis_classico.py`)
- [x] Busca por palavras com TF-IDF em vez de letras (`jarvis_tfidf.py`)
- [x] Versão por regras e regex, estilo ELIZA (`jarvis_eliza.py`)
- [x] Cadeia híbrida com fallback automático entre as fontes (`jarvis_hibrido.py`)
- [x] LLM local com Ollama (`llama3.2`)
- [x] Fallback para a IA na nuvem, só quando há chave
- [x] RAG sobre as anotações em `docs/`, sem enviar os trechos à API por padrão
- [x] Memória de conversa (últimas 20 mensagens) e `/guardar` para transformar respostas em conhecimento

**Web**
- [x] Clima ao vivo pela Open-Meteo, com cidade na pergunta ou padrão em `JARVIS_CIDADE`
- [x] Previsão de amanhã e cidades com mais de uma palavra ("Foz do Iguaçu", "Guarabira Paraíba")
- [x] Busca no DuckDuckGo para notícias, cotações e "pesquise...", com resumo pelo modelo
- [x] Plano B sem modelo: lê o começo dos resultados da busca

**Voz**
- [x] Cadeia ElevenLabs → Edge → voz do Windows, com fallback
- [x] Cache em disco dos áudios da ElevenLabs, para não pagar duas vezes pela mesma frase
- [x] Limpeza do texto para fala (markdown, listas, siglas, códigos como `A01:2021`) e `pronuncia.json`
- [x] Tags de emoção (`[laughs]`) só para a ElevenLabs; os outros motores recebem o texto sem elas
- [x] Diagnóstico do erro 402 (voz da biblioteca no plano gratuito) e troca para uma voz premade (Jessica)

**Interface**
- [x] Streamlit com chat, escolha do cérebro e botões de apoio
- [x] HUD animado (`jarvis_hud.html`): reator arc, anéis, radar, espectro e osciloscópio que reagem ao volume real da voz, com painéis de telemetria
- [x] Tema de HUD no Streamlit (CSS + `.streamlit/config.toml`): chat em painéis, botões angulares, fontes Orbitron e Share Tech Mono
- [x] Instruções para Linux
- [x] Economia na nuvem: histórico curto, teto de resposta, raciocínio baixo, contador de tokens e custo, limite por sessão
- [x] Sequência de inicialização com sons sintetizados (Web Audio) e saudação falada
- [x] IA na nuvem de 8 provedores (Anthropic e compatíveis com a API da OpenAI), com detecção pela chave (`jarvis_provedores.py`)
- [x] Chaves de API só na sessão, sem gravar em disco (`jarvis_segredos.py`)
- [x] Escolha do modelo (Ollama e API) pela interface e pelo terminal, com listas vindas do Ollama e da API
- [x] Painel da ElevenLabs na barra lateral, com status da API e créditos
- [x] Migração do `components.html` (descontinuado) para `st.iframe`
- [x] `requirements.txt` enxuto, só com o que o Jarvis usa e versões fixas
- [x] `.gitignore` protegendo `.env`, `.venv/`, `cache_voz/` e caches

**Ainda sem teste completo** (o código existe e compila, mas falta ver funcionando de ponta a ponta):
- [ ] O HUD nos estados "pensando" e "falando", com áudio de verdade no navegador
- [ ] O autoplay do áudio depois da migração para `st.iframe`
- [ ] O painel de créditos, depois de ativar a permissão `user_read` na chave
- [ ] A cadeia completa com o modo `api` (só foi testada com o Ollama)

## 11. O que pode ser melhorado

**Prioridade alta**
- [x] Iniciar o repositório git (`git init`) e conferir com `git status` que o `.env` não aparece
- [ ] Testes automáticos para as partes sem rede: `limpar_para_fala`, `_cidade_da_pergunta`, detecção de clima e de busca
- [ ] Ampliar os gatilhos da busca na web. Hoje "quem ganhou o jogo ontem?" ainda vai para o modelo, que não sabe
- [ ] Persistir o histórico da conversa entre sessões

**Voz e entrada**
- [ ] Entrada por voz (microfone) com transcrição, como o botão do HUD de referência
- [ ] Voz brasileira: uma voz da biblioteca (plano pago) ou voz clonada local com XTTS-v2 ou Chatterbox, que não gasta créditos. Só clone uma voz que seja sua ou autorizada
- [ ] Botão no Streamlit para calar a fala (`/calar` só existe no terminal)
- [ ] Alerta quando os créditos da ElevenLabs estiverem acabando e troca automática para o Edge

**Cérebro**
- [ ] Respostas em streaming, para o Jarvis começar a falar antes de terminar de pensar
- [ ] RAG com embeddings (por exemplo `nomic-embed-text` no Ollama) no lugar do TF-IDF, que só compara palavras iguais
- [ ] Ferramentas (hora, data, calculadora, arquivos locais) escolhidas pelo modelo
- [ ] Indicar a fonte e o link nas respostas vindas da web
- [ ] Trocar o `conhecimento.json` por um banco SQLite (ver "Banco de dados local" abaixo)

**Interface**
- [ ] Mostrar na tela o motor de voz em uso e o último erro da voz (hoje só aparece no terminal ou no `python jarvis_voz.py`)
- [ ] Tema claro e ajuste do HUD para telas pequenas
- [ ] Empacotar com um atalho que sobe o Ollama e o Streamlit juntos

### Banco de dados local

Hoje as frases que o Jarvis aprende ficam em `conhecimento.json`, que é regravado **inteiro** a cada `/guardar`. Para poucas frases, funciona, mas tem limites:

- Se o programa fechar no meio da gravação, o arquivo pode ficar corrompido, e a base inteira se perde.
- Com duas abas (ou o terminal e a interface) gravando ao mesmo tempo, uma sobrescreve a outra.
- Não guarda nada além da pergunta e das respostas: não dá para saber quando a frase foi aprendida, de onde veio a resposta nem quantas vezes foi usada.
- Fica mais lento conforme cresce, porque é lido e regravado por completo.

**Recomendação: SQLite.**

- **Já vem com o Python** (`import sqlite3`): nada para instalar, nenhuma dependência nova no `requirements.txt`.
- **Sem servidor:** o banco é um único arquivo (`conhecimento.db`). Para fazer backup, basta copiar o arquivo.
- **Gravação segura:** cada `/guardar` é uma transação. Se o programa cair no meio, o banco continua íntegro.
- **Aguenta acessos simultâneos** do terminal e da interface.
- **Cresce sem pesar:** só lê e grava o que precisa. Se um dia o TF-IDF ficar pequeno, tem busca de texto pronta (FTS5).
- **Fácil de olhar:** dá para abrir com o [DB Browser for SQLite](https://sqlitebrowser.org/) ou com `sqlite3 conhecimento.db` no terminal.

Esquema sugerido:

```sql
CREATE TABLE IF NOT EXISTS frases (
    id         INTEGER PRIMARY KEY,
    pergunta   TEXT NOT NULL,          -- já normalizada (sem acento, minúscula), como hoje
    resposta   TEXT NOT NULL,
    fonte      TEXT,                   -- semente, ensinada, llm-local, llm-api, docs...
    criada_em  TEXT DEFAULT (datetime('now', 'localtime')),
    usos       INTEGER DEFAULT 0,      -- quantas vezes foi respondida (ajuda a limpar o que nunca é usado)
    UNIQUE (pergunta, resposta)        -- a mesma resposta não entra duas vezes
);
CREATE INDEX IF NOT EXISTS idx_frases_pergunta ON frases (pergunta);
```

Como migrar sem perder nada:
1. Trocar só `carregar()` e `salvar()` no `jarvis_classico.py`. O resto do Jarvis continua recebendo o mesmo dicionário `{pergunta: [respostas]}`, então o TF-IDF não muda.
2. Na primeira execução, se o `conhecimento.db` não existir e o `conhecimento.json` existir, importar tudo do JSON (com `fonte = 'importada'`) e manter o JSON como backup.
3. Ao guardar, usar `INSERT OR IGNORE`, para não duplicar, e incrementar `usos` quando a resposta vier da base.
4. Decidir se o banco vai para o git. Para manter as frases versionadas como hoje, não coloque o `conhecimento.db` no `.gitignore`. Para ficar só na sua máquina, coloque.

Alternativas consideradas e por que não:

| Opção | Por que não |
|---|---|
| TinyDB | Pacote extra e, por baixo, continua sendo um JSON regravado inteiro |
| DuckDB | Feito para análise de grandes volumes; pesado para uma lista de frases |
| PostgreSQL, MySQL, MongoDB, Redis | Exigem um servidor rodando o tempo todo, o que é exagero para um assistente pessoal |
