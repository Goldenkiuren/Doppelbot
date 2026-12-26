# Doppelbot

*[Read in English](README.md)*

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)](#requisitos)
[![Llama 3 + QLoRA](https://img.shields.io/badge/model-Llama%203%208B%20%2B%20QLoRA-0467DF?logo=meta&logoColor=white)](#como-funciona)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue)](LICENSE)

**O Doppelbot faz o fine-tuning do Llama 3 8B Instruct nas suas conversas do WhatsApp para que
ele responda mensagens do jeito que você responde**: mesmo tamanho, mesmas gírias, mesmo senso
de humor. Ele treina numa única GPU doméstica de 16 GB com QLoRA, e você conversa com ele numa
janela de chat retrô em pixel art, no navegador. Ele também testa se o modelo pega a sua
personalidade: você, o seu Doppelbot e o Llama 3 puro fazem o mesmo teste Big Five, e as notas
são comparadas.

![A janela de chat do Doppelbot em uso: trocando o idioma, conversando como um amigo, uma resposta não lida em outra conversa, treinando um modelo novo com a curva de perda, trocando para ele e o modo conversa](assets/demo.gif)

<sub>Modo demo: respostas prontas, conversas inventadas e um treino simulado, acelerado 3×. Nenhum modelo ou GPU envolvidos.</sub>

Feito para a disciplina de Processamento de Linguagem Natural da UFRGS (2025). Código de Augusto
Mattei Grohmann. Relatório de Augusto Mattei Grohmann, Rodrigo Brock, Artur Miozzo e João Pedro
Alves Liz. Para os experimentos, Augusto, Artur e João treinaram Doppelbots com as próprias conversas.

## Como funciona

```mermaid
flowchart LR
    A["Exportações do WhatsApp<br/>uma pasta por relação"] --> B[Anonimizar]
    B --> C["Pares mensagem → resposta<br/>filtragem e limpeza"]
    C --> D["Formato de chat do Llama 3<br/>prompt de sistema da persona"]
    D --> E["Fine-tuning com QLoRA<br/>perda só nas respostas"]
    E --> F[Adaptadores LoRA]
    F --> G["Janela de chat em pixel art<br/>ou terminal"]
    F --> H["Avaliação<br/>estilo + Big Five"]
```

1. **Anonimizar.** Os nomes dos remetentes viram rótulos (`MeuNome`, `Amigo3`, ...). As
   conversas ficam em pastas por tipo de relação (amigo, interesse romântico, ...), e o nome da
   pasta vira a *categoria* do exemplo.
2. **Montar pares.** Mensagens seguidas de uma mesma pessoa são juntadas num turno. Todo turno
   do contato seguido de um seu vira um par de treino, a não ser que a resposta tenha demorado
   mais de 5 horas, a entrada passe de 2.000 caracteres, ou não sobre nada depois de tirar mídia,
   mensagens apagadas, chamadas perdidas, links e emojis. As trocas com a Meta AI são descartadas.
3. **Formato de chat.** Cada par vira uma conversa do Llama 3: um **prompt de sistema** da
   persona (quem você é, como você escreve e com quem está falando), a mensagem do contato como
   **user** e a sua resposta como **assistant**. Uma parte de 5%, sorteada com semente fixa, fica separada para a avaliação.
4. **Fine-tuning.** QLoRA em todas as projeções de atenção e de MLP (r = 64, α = 128), uma
   época. A perda cobre só a resposta e o token de fim de turno, cerca de 9% dos tokens. O prompt
   de sistema compartilhado, de ~250 tokens, fica mascarado.

Dados de referência: 103 conversas → 32.938 pares. Uma época leva cerca de 6 horas numa RTX 4080 Super.

### Dois modos

| | **Modo resposta** (padrão) | **Modo conversa** |
|---|---|---|
| Aprende | como *você* responde a uma mensagem | como um diálogo entre duas pessoas continua |
| Entrada | uma mensagem de um contato | os últimos 3 turnos, como `Nome: texto` |
| Saída | a sua resposta | o próximo turno, seja de quem for (uma ou mais mensagens) |
| Dados | muitas conversas, agrupadas por relação | uma ou mais conversas entre as mesmas duas pessoas |
| Memória | nenhuma, cada mensagem é respondida sozinha | os últimos 3 turnos, como no treino |

### Avaliação

- **Estilo.** Nos pares separados, a resposta do bot é comparada com a real: tamanho, linhas por
  resposta, riqueza lexical (type-token ratio) e similaridade semântica (embeddings MiniLM).
- **Personalidade.** O Doppelbot, o Llama 3 puro e o Llama 3 com o mesmo prompt de persona
  respondem em texto livre às 120 afirmações do teste Big Five IPIP-NEO-120. O terceiro separa
  o que o fine-tuning acrescenta do que o prompt sozinho faz.
- **Pontuação.** Um modelo juiz local (Qwen2.5-7B-Instruct) associa cada resposta em texto livre
  à mais próxima das cinco opções do teste, e a chave do IPIP-NEO-120 transforma as opções em
  notas por faceta (4–20). Cada modelo é então comparado com o resultado do teste da própria
  pessoa pela distância euclidiana nos cinco traços.

O juiz foi comparado com a pontuação manual de 240 respostas de um treino anterior:

| Respostas de | Diferença média da nota manual | Correlação | Distância até o humano (manual → juiz) |
|---|---|---|---|
| Doppelbot | 0,9 ponto | 0,93 | 7,00 → 6,87 |
| Llama 3 | 1,7 ponto | 0,90 | 10,55 → 8,72 |

A maioria dos erros do juiz vem de negações duplas nas respostas do tipo "como IA, nada me
incomoda" do Llama 3 puro. Elas fazem o Llama 3 parecer mais próximo do humano do que é, então
jogam contra o Doppelbot, não a favor.

## Resultados

> [!NOTE]
> Estes resultados vêm da **primeira versão** do projeto (2025, o relatório da disciplina).
> Essa versão tinha quatro problemas que o código atual corrige:
> - o treino usava um formato de chat diferente daquele com que o modelo era usado depois;
> - o modelo nunca aprendeu a terminar a resposta, o que explica as respostas longas abaixo;
> - a perda incluía o prompt de sistema;
> - o teste de estilo rodava sem o prompt de persona, em exemplos vistos no treino, sem semente fixa.
>
> O código atual ainda não foi treinado de novo com o conjunto completo, então os números
> descrevem a primeira versão, não o que o código atual produz.

**Estilo**, em 100 respostas: as respostas reais do autor contra as do Doppelbot.

| | Autor | Doppelbot |
|---|---|---|
| Palavras por resposta | 12,4 | 70,9 |
| Linhas por resposta | 1,95 | 4,29 |
| Palavras por linha | 6,4 | 21,0 |
| Riqueza lexical (type-token ratio) | 0,38 | 0,22 |
| Similaridade semântica com a resposta real | | 0,32 |

**Personalidade**, com respostas pontuadas manualmente: nota média das facetas por traço (4–20). A
distância é euclidiana nos cinco traços, e quanto menor, mais perto do autor.

| Traço | Autor | Doppelbot | Llama 3 |
|---|---|---|---|
| Neuroticismo | 14,7 | 15,2 | 6,3 |
| Abertura à experiência | 16,7 | 12,5 | 13,7 |
| Conscienciosidade | 14,0 | 11,8 | 16,0 |
| Amabilidade | 17,7 | 12,5 | 15,0 |
| Extroversão | 14,7 | 14,5 | 10,0 |
| **Distância até o autor** | | **7,01** | **10,56** |

O fine-tuning aproxima a personalidade do modelo da do autor, principalmente em neuroticismo e
extroversão, enquanto as respostas ficam cerca de seis vezes mais longas que as do autor. O Llama 3 base não tinha prompt de persona, então este teste não separa o que o fine-tuning acrescenta
do que o prompt sozinho faz. A avaliação atual inclui o Llama 3 com o prompt de persona para isso.

### Um exemplo

A mesma mensagem enviada a dois modelos no modo resposta. São saídas reais do código atual, de um
modelo treinado com a conversa de um amigo (cerca de 5.000 exemplos). As respostas são
amostradas, então variam de uma execução para outra.

**Mensagem:** "viu que o show foi cancelado?"

| Llama 3 com o prompt de persona | Doppelbot treinado com a conversa de um amigo |
|---|---|
| "Ahhh! Sim, eu vi! Eu estava esperando para ver a próxima temporada desse show, mas parece que foi cortado pela rede... É sempre triste quando isso acontece. Mas vamos falar sobre algo melhor - você tem alguma sugestão de novo show ou série que devemos assistir?!" | "Sim"<br><br>"Não sei pq mas parece ser verdade" |

O Doppelbot responde em duas mensagens curtas, enquanto o Llama 3 puro escreve um parágrafo e
muda de assunto.

## Como começar

### Requisitos

- **Python 3.10–3.12** e **[uv](https://docs.astral.sh/uv/)**.
- **GPU NVIDIA com 16 GB de VRAM** para treinar. Conversar precisa de cerca de 7 GB.
- **Acesso ao [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)**,
  um modelo restrito. Peça acesso no Hugging Face e depois rode `uv run huggingface-cli login`.
- **Conversas do WhatsApp exportadas do Android ou do iPhone, em português ou inglês.**

### Instalação

```bash
git clone https://github.com/Goldenkiuren/Doppelbot.git
cd Doppelbot
uv sync      # cria a .venv com as versões fixadas, incluindo o torch para CUDA 12.1
uv run python -m unittest discover tests    # opcional: testes do parser, sem GPU
```

### Uso

**1. Exporte as suas conversas.** No WhatsApp: *conversa → Mais → Exportar conversa → Sem mídia*.
Coloque os arquivos numa pasta por tipo de relação, do jeito que vêm: o Android gera um `.txt`,
o iPhone um `.zip`. A tela *Conversas de treino* do app web faz isso por você (veja o passo 4).

```
data/raw/
├── Amigo/
│   ├── Conversa do WhatsApp com Ana.txt
│   ├── WhatsApp Chat - Bruno.zip
│   └── ...
└── Interesse Romantico/
    └── ...
```

**2. Escreva a sua persona.** Copie `examples/persona.example.txt` (português) ou
`examples/persona.example.en.txt` (inglês) para `data/persona.txt` e preencha, no idioma das
suas conversas. `{category}` é substituído pelo nome da pasta de cada conversa.

**3. Prepare os dados e treine.**

```bash
./scripts/run_pipeline.sh "Seu Nome Como Nas Exportações"    # Windows: scripts\run_pipeline.bat
```

ou passo a passo:

```bash
uv run python -m doppelbot.data.anonymize "Seu Nome"
uv run python -m doppelbot.data.build_reply_pairs
uv run python -m doppelbot.data.build_instruct
uv run doppelbot-train                     # --resume continua do último checkpoint
```

**4. Converse com ele.**

```bash
uv run doppelbot-web --name "Seu Nome"      # janela de chat em pixel art no navegador
uv run doppelbot-web --demo                 # respostas prontas e um treino falso, sem modelo e sem GPU
uv run doppelbot-chat --category Amigo      # ou no terminal
```

O `doppelbot-web` abre `http://127.0.0.1:7860`, uma janela no estilo do WhatsApp, em português
ou inglês:

- **Personas.** Cada pasta de categoria é uma persona na barra lateral, e o Doppelbot responde do
  jeito que responde a esse tipo de contato. Um modelo só lista as personas com que foi
  treinado. Cada conversa guarda as mensagens até a página ser fechada.
- **Modelos.** Um menu lista todos os modelos treinados em `outputs/`, mais o Llama 3 puro para
  comparação. Nada é carregado na GPU até você apertar *Carregar* ou mandar uma mensagem. Depois disso,
  trocar de modelo só troca os adaptadores LoRA, então leva segundos, e o chat marca onde o novo
  modelo assume. *Liberar GPU* descarrega o modelo de novo.
- **Modos.** As abas alternam entre o modo resposta e o modo conversa. No modo conversa você faz
  um lado e o modelo faz o outro. *Continuar* deixa o modelo escrever os próximos 1, 3, 5 ou 10
  turnos pelos dois lados (*Parar* encerra antes), e os turnos que ele escreve por você ficam
  identificados. Enquanto nenhum modelo de conversa for treinado, o modo conversa usa um modelo
  demo com respostas prontas.
- **Treino.** *Treinar um modelo* roda o pipeline inteiro para qualquer um dos modos (escolha o
  seu nome, ou uma conversa e as duas pessoas dela), com o progresso ao vivo, o tempo restante e
  a curva de perda. O treino é um processo separado: fechar a janela não o interrompe, e
  *Parar* / *Retomar* continuam do último checkpoint. Cada treino guarda os próprios conjuntos de
  dados em `data/runs/<treino>/`, então um treino novo nunca muda os dados de um que está
  esperando para ser retomado.
- **Conversas de treino.** Lista as conversas em `data/raw/` por categoria, com o número de
  mensagens e as datas. Arraste uma exportação (`.txt` ou `.zip`) para ver quem está nela, quantas
  mensagens tem e em que idioma está, e depois guarde numa categoria existente ou nova. As
  conversas também podem ser movidas entre categorias ou removidas. Um arquivo removido vai para
  `data/removed/`, nada é apagado. As mudanças valem para o próximo treino, e uma categoria nova
  aparece como persona na hora.

O servidor só escuta na sua própria máquina.

**Modo conversa pelo terminal:**

```bash
./scripts/run_conversation_pipeline.sh data/raw/chat.txt "Nome A" "Nome B"
uv run doppelbot-converse    # as pessoas e o idioma vêm do modelo treinado
```

### Avaliação

```bash
uv run python -m doppelbot.eval.style_metrics
uv run python -m doppelbot.eval.personality_test                          # Doppelbot
uv run python -m doppelbot.eval.personality_test --model base             # Llama 3 puro
uv run python -m doppelbot.eval.personality_test --model base --with-persona
uv run python -m doppelbot.eval.score_answers \
    Doppelbot=outputs/eval/personality_doppelbot.txt \
    "Llama 3=outputs/eval/personality_base.txt" \
    "Llama 3 + persona=outputs/eval/personality_base_persona.txt" \
    --human-from my_scores/ --human "Seu Nome"
uv run python -m doppelbot.eval.big_five outputs/eval/big_five_scores --human "Seu Nome"
```

As suas próprias notas vêm de fazer o teste você mesmo, por exemplo em
[bigfive-test.com](https://bigfive-test.com/pt-br), que usa os mesmos itens e a mesma chave.
`my_scores/` guarda um CSV por traço (`Neuroticismo.csv`, `Extroversão.csv`,
`Abertura à Experiência.csv`, `Afabilidade.csv`, `Consciência.csv`) com uma coluna `category` com
os nomes das facetas e uma coluna com as suas notas.

## Estrutura do projeto

```
doppelbot/
  config.py              caminhos, ids dos modelos, hiperparâmetros
  whatsapp.py            leitura das exportações e limpeza do texto
  model.py, prompts.py   carregamento do modelo, geração, prompts
  data/                  anonymize → build_reply_pairs / build_conversation_windows → build_instruct
  train.py               fine-tuning com QLoRA
  web/                   app no navegador: chat, troca de modelo, treino, conversas de treino (servidor local + página em pixel art)
  jobs.py                roda um treino em segundo plano (usado pelo app web)
  chat.py, converse.py   chat no terminal
  eval/                  métricas de estilo, teste de personalidade, pontuação das respostas, relatório Big Five
assets/                  itens do IPIP-NEO-120 (em português) e chave de pontuação
examples/                modelos de persona (português, inglês)
tests/                   testes do parser e da biblioteca de conversas com exportações inventadas
scripts/                 pipelines de ponta a ponta
```

## Limitações

- **Sem memória no modo resposta.** O modelo foi treinado com pares de uma mensagem → uma
  resposta, então nunca vê as mensagens anteriores da conversa.
- **Memória curta no modo conversa.** O modelo vê o mesmo número de turnos dos exemplos de treino (3 por padrão, `--window` ao montar os dados) e se perde em conversas longas.
- **A anonimização só cobre os nomes dos remetentes.** Nomes e outros detalhes *dentro* das
  mensagens continuam nos dados de treino, então os adaptadores podem reproduzi-los. Mantenha
  os seus adaptadores privados.
- **Os dados privados ficam na sua máquina.** `data/` e `outputs/` estão no gitignore: as
  conversas, o arquivo de persona, os conjuntos de dados e os adaptadores nunca entram no
  repositório.
- **Só dois idiomas.** Exportações em outros idiomas são lidas, mas as linhas do sistema (mensagens
  apagadas, chamadas perdidas, marcadores de mídia) não são filtradas. As listas ficam em
  `doppelbot/whatsapp.py`. O teste de personalidade é só em português.
- **A ordem das datas pode ser ambígua.** Quando nenhum dia de uma conversa passa de 12, as
  datas são lidas com o dia primeiro, ou com o mês primeiro se os horários usam AM/PM (o formato
  dos EUA).
- **Consentimento.** Use só conversas que você tem o direito de usar. A outra pessoa de cada conversa não pediu para virar dado de treino.

## Licença

O código-fonte do Doppelbot é distribuído sob a [Licença MIT](LICENSE). Este repositório não tem
pesos de modelos, e os modelos que ele baixa têm licenças próprias:

| Modelo / dados | Licença |
|---|---|
| [Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | [Meta Llama 3 Community License](https://llama.meta.com/llama3/license/) |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (juiz da pontuação) | Apache 2.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (métricas de estilo) | Apache 2.0 |
| Itens do IPIP-NEO-120 | Domínio público, com a chave de pontuação de um pacote sob licença MIT creditado em `assets/` |
