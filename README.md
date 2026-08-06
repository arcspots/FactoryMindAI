<div align="center">

# FactoryMind AI

### Plataforma Inteligente de Manutenção Preditiva e Prescritiva

**Dados industriais • Machine Learning • Busca por Similaridade • RAG • LLM local • Analytics**

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-Embeddings-yellow)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
![Qwen](https://img.shields.io/badge/Qwen_2.5-3B-615CED)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Analytics-3F4F75?logo=plotly&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Retrieval_Augmented_Generation-7C3AED)

<br>

O **FactoryMind AI** transforma dados históricos, telemetria industrial e documentos técnicos em recomendações de manutenção rastreáveis, fundamentadas e acessíveis por meio de uma API REST e de um dashboard interativo.

</div>

---

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
- [Contexto do problema](#contexto-do-problema)
- [Solução desenvolvida](#solução-desenvolvida)
- [Principais diferenciais](#principais-diferenciais)
- [Funcionalidades](#funcionalidades)
- [Resultados do processamento](#resultados-do-processamento)
- [Arquitetura da solução](#arquitetura-da-solução)
- [Fluxo completo da aplicação](#fluxo-completo-da-aplicação)
- [Responsabilidade das camadas](#responsabilidade-das-camadas)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Pipeline de dados e Machine Learning](#pipeline-de-dados-e-machine-learning)
- [Pipeline documental e RAG](#pipeline-documental-e-rag)
- [API REST](#api-rest)
- [Dashboard](#dashboard)
- [Como executar](#como-executar)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Exemplos de uso](#exemplos-de-uso)
- [Segurança e redução de alucinações](#segurança-e-redução-de-alucinações)
- [Roadmap](#roadmap)
- [Autor](#autor)

---

# Sobre o projeto

O **FactoryMind AI** é uma plataforma de apoio à decisão para manutenção industrial.

A solução combina:

- processamento de dados industriais;
- análise exploratória;
- normalização de condições operacionais;
- engenharia de atributos;
- busca por similaridade;
- documentos técnicos internos;
- embeddings;
- armazenamento vetorial;
- Retrieval-Augmented Generation;
- modelos de linguagem locais;
- API REST;
- dashboards interativos.

O objetivo principal é apoiar equipes técnicas na transição de uma abordagem apenas **preditiva** para uma abordagem também **prescritiva**.

Em outras palavras, o sistema não busca somente responder:

> Quando uma máquina pode falhar?

Ele também busca responder:

> O que deve ser inspecionado, validado ou corrigido quando determinada condição é identificada?

---

# Contexto do problema

Em ambientes industriais, equipamentos produzem continuamente dados provenientes de sensores, sistemas supervisórios e dispositivos de aquisição.

Esses dados podem incluir:

- temperatura;
- rotação;
- velocidade de vibração;
- aceleração;
- curtose;
- fator de crista;
- componentes de frequência;
- métricas nos eixos X e Z;
- estados operacionais;
- condições de falha.

A análise dessas informações permite reconhecer padrões, encontrar eventos semelhantes e apoiar estratégias de manutenção preditiva.

Entretanto, identificar um padrão anormal não resolve completamente o problema.

Depois que uma possível falha é detectada, a equipe de manutenção ainda precisa consultar:

- manuais;
- procedimentos;
- relatórios técnicos;
- instruções internas;
- registros anteriores;
- normas de segurança;
- critérios de aceitação.

Esse conhecimento normalmente está distribuído em documentos diferentes e depende da experiência individual dos profissionais.

O FactoryMind AI foi criado para integrar essas duas fontes de conhecimento:

```text
DADOS HISTÓRICOS
        +
DOCUMENTAÇÃO TÉCNICA
        +
MODELO DE LINGUAGEM
        =
APOIO À DECISÃO
```

---

# Solução desenvolvida

A plataforma executa dois grandes pipelines complementares.

## Pipeline de dados

Responsável por:

1. carregar o dataset industrial;
2. validar as colunas necessárias;
3. limpar e converter os dados;
4. normalizar os rótulos de falha;
5. separar falhas reais de estados operacionais;
6. calcular estatísticas;
7. gerar indicadores históricos;
8. preparar atributos para busca por similaridade.

## Pipeline documental

Responsável por:

1. mapear cada condição aos documentos disponíveis;
2. carregar PDFs e arquivos textuais;
3. extrair o conteúdo dos documentos;
4. dividir o texto em chunks;
5. gerar embeddings;
6. armazenar os vetores;
7. recuperar os trechos relevantes;
8. construir o contexto da LLM;
9. gerar uma resposta fundamentada;
10. apresentar as fontes consultadas.

---

# Principais diferenciais

## Execução local com Ollama

A aplicação utiliza o **Ollama** para executar o modelo `qwen2.5:3b` localmente.

Essa escolha permite:

- execução sem dependência obrigatória de serviços externos;
- redução de custos por requisição;
- maior privacidade dos documentos;
- demonstração em ambiente local;
- troca simplificada do modelo utilizado.

---

## RAG com fontes rastreáveis

As respostas não são geradas apenas a partir do conhecimento geral da LLM.

Antes da geração, o sistema recupera trechos específicos dos documentos técnicos.

Cada resultado possui:

- documento;
- página;
- chunk;
- similaridade.

A resposta apresentada ao usuário é acompanhada das fontes utilizadas pelo sistema.

---

## Comportamento seguro sem documentação

Quando uma condição não possui documentação cadastrada, o sistema não tenta inventar um procedimento.

Ele retorna uma mensagem como:

```text
Não existe documentação técnica cadastrada para esta falha.
Não é seguro gerar uma recomendação de manutenção.
Registre e valide um novo documento técnico para esse defeito.
```

Essa regra reduz o risco de recomendações sem fundamento documental.

---

## Analytics com dados reais

O dashboard utiliza os dados processados do arquivo `banner.csv`.

Os gráficos e indicadores não são valores simulados.

A interface apresenta:

- total de eventos;
- registros de falha;
- estados operacionais;
- tipos de falha;
- RPM médio;
- temperatura média;
- distribuição das falhas;
- eventos ao longo do tempo;
- métricas por condição;
- eventos recentes.

---

## Arquitetura modular

A aplicação foi dividida em componentes especializados.

Cada módulo possui uma responsabilidade clara, facilitando:

- testes;
- manutenção;
- substituição de componentes;
- evolução futura;
- integração com outros sistemas;
- troca de provedores de LLM.

---

# Funcionalidades

## Dados industriais

- Carregamento de arquivo CSV.
- Validação das colunas obrigatórias.
- Conversão de datas e valores numéricos.
- Tratamento de valores ausentes.
- Remoção de registros duplicados.
- Padronização dos nomes das condições.
- Correção de variações e erros de digitação.
- Classificação entre falha e estado operacional.
- Identificação de rótulos não mapeados.
- Estatísticas de RPM e temperatura.
- Distribuição das condições.
- Linha do tempo dos eventos.
- Métricas médias por falha.

## Machine Learning e similaridade

- Seleção das métricas dos sensores.
- Preparação de atributos numéricos.
- Análise de variância.
- Escalonamento dos dados.
- Representação de eventos industriais.
- Busca por registros historicamente semelhantes.
- Separação entre análise histórica e geração documental.

## Base documental

- Catálogo de documentos técnicos.
- Roteamento por condição ou falha.
- Suporte a PDF e TXT.
- Extração de texto por página.
- Tratamento alternativo para PDFs sem camada textual.
- Divisão de conteúdo em chunks.
- Preservação de metadados de origem.
- Associação entre falhas e procedimentos.

## RAG

- Geração de embeddings multilíngues.
- Vetores com 384 dimensões.
- Armazenamento vetorial em memória.
- Busca por similaridade semântica.
- Filtro por documento.
- Recuperação Top-K.
- Definição de similaridade mínima.
- Construção dinâmica do prompt.
- Contextos documentais autorizados.
- Regras de redução de alucinação.
- Resposta com fontes rastreáveis.

## Modelos de linguagem

- Provider Mock para validação da arquitetura.
- Provider OpenAI opcional.
- Provider Ollama para execução local.
- Modelo Qwen 2.5 3B.
- Configuração de temperatura.
- Controle de `top_p`.
- Penalidade de repetição.
- Limite de tokens.
- Janela de contexto configurável.
- Fallback quando não existe documentação.

## API

- Health check.
- Estatísticas da aplicação.
- Catálogo documental.
- Lista de falhas suportadas.
- Consulta prescritiva.
- Analytics industrial.
- Distribuição de falhas.
- Estados operacionais.
- Linha do tempo.
- Eventos recentes.
- Documentação automática com Swagger.

## Dashboard

- Consulta prescritiva.
- Analytics industrial.
- Visão geral do RAG.
- Base documental.
- Histórico da sessão.
- Visualização da arquitetura.
- Cards de indicadores.
- Gráficos interativos com Plotly.
- Visualização das fontes recuperadas.
- Exibição do provider e do modelo utilizados.

---

# Resultados do processamento

O dataset industrial processado pela aplicação possui:

| Indicador | Resultado |
|---|---:|
| Registros analisados | 166.796 |
| Colunas após processamento | 29 |
| Rótulos originais | 151 |
| Condições normalizadas | 17 |
| Registros classificados como falha | 151.014 |
| Estados operacionais | 15.782 |
| Tipos de falha | 12 |
| Tipos de estado operacional | 5 |
| Rótulos não mapeados | 0 |
| Registros duplicados | 0 |
| Valores nulos após processamento | 0 |
| RPM médio | 1.179,79 |
| Temperatura média | 23,27 °C |

## Falhas mais frequentes

| Falha normalizada | Registros | Participação entre falhas |
|---|---:|---:|
| `rolamento_inner` | 17.712 | 11,73% |
| `eccentric_rotor` | 16.497 | 10,92% |
| `rolamento_outer` | 14.763 | 9,78% |
| `rolamento_combination` | 14.550 | 9,63% |
| `cocked_rotor` | 14.275 | 9,45% |
| `rolamento_ball` | 13.704 | 9,07% |
| `desbalanceamento` | 13.237 | 8,77% |
| `ventoinha` | 12.299 | 8,14% |
| `polia` | 12.000 | 7,95% |
| `correia` | 11.999 | 7,95% |
| `desalinhamento` | 9.178 | 6,08% |
| `falta_fase` | 800 | 0,53% |

## Estados operacionais

| Estado | Registros |
|---|---:|
| `normal` | 14.958 |
| `motor_desligado` | 497 |
| `teste` | 251 |
| `baseline` | 69 |
| `acelerando` | 7 |

## Base vetorial

| Indicador | Resultado |
|---|---:|
| Documentos técnicos indexados | 6 |
| Chunks gerados | 62 |
| Vetores armazenados | 62 |
| Dimensão dos embeddings | 384 |
| Modelo de embedding | `paraphrase-multilingual-MiniLM-L12-v2` |

---

# Arquitetura da solução

```text
┌───────────────────────────────────────────────────────────────────┐
│                         FONTES DE DADOS                            │
├─────────────────────────────────┬─────────────────────────────────┤
│       DADOS INDUSTRIAIS         │      DOCUMENTAÇÃO TÉCNICA       │
│                                 │                                 │
│  banner.csv                     │  PDFs e arquivos TXT            │
│  temperatura                    │  manuais                        │
│  RPM                            │  procedimentos                  │
│  vibração                       │  instruções                     │
│  aceleração                     │  critérios de validação         │
│  frequência                     │  regras de segurança            │
└───────────────┬─────────────────┴─────────────────┬───────────────┘
                │                                   │
                ▼                                   ▼
┌───────────────────────────────┐   ┌───────────────────────────────┐
│     PIPELINE DE DADOS         │   │   PIPELINE DOCUMENTAL        │
├───────────────────────────────┤   ├───────────────────────────────┤
│ Loader                        │   │ Document Catalog              │
│ Preprocessing                 │   │ Document Router               │
│ Normalização                  │   │ Document Loader               │
│ EDA                           │   │ Chunker                       │
│ Feature Engineering           │   │ Embeddings                    │
│ Similarity Engine             │   │ Vector Store                  │
│ Analytics Service             │   │ Retriever                     │
└───────────────┬───────────────┘   └───────────────┬───────────────┘
                │                                   │
                └─────────────────┬─────────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │    PROMPT GENERATOR       │
                    │                           │
                    │ Regras de negócio         │
                    │ Contextos recuperados     │
                    │ Restrições de segurança   │
                    │ Instruções para a LLM     │
                    └─────────────┬─────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │       LLM SERVICE         │
                    │                           │
                    │ Mock                      │
                    │ OpenAI                    │
                    │ Ollama + Qwen 2.5 3B      │
                    └─────────────┬─────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │  PRESCRIPTIVE SERVICE     │
                    │                           │
                    │ Resposta técnica          │
                    │ Fontes                    │
                    │ Metadados                 │
                    │ Fallback seguro           │
                    └─────────────┬─────────────┘
                                  ▼
                  ┌────────────────────────────────┐
                  │          FASTAPI               │
                  │                                │
                  │ API REST                       │
                  │ Swagger                        │
                  │ Endpoints analíticos           │
                  │ Consultas prescritivas         │
                  └───────────────┬────────────────┘
                                  ▼
                  ┌────────────────────────────────┐
                  │          STREAMLIT             │
                  │                                │
                  │ Consulta prescritiva           │
                  │ Analytics industrial           │
                  │ Documentos                     │
                  │ Histórico                      │
                  │ Arquitetura                    │
                  └────────────────────────────────┘
```

---

# Fluxo completo da aplicação

## Inicialização

Quando a API é iniciada, a `FactoryMindApplication` monta a aplicação uma única vez.

```text
Inicialização da FastAPI
        ↓
Application Factory
        ↓
Carregamento dos documentos
        ↓
Extração do conteúdo
        ↓
Divisão em chunks
        ↓
Geração dos embeddings
        ↓
Construção do Vector Store
        ↓
Configuração do Retriever
        ↓
Configuração do Provider de LLM
        ↓
Aplicação pronta
```

Essa decisão evita reconstruir o modelo de embeddings e o índice vetorial a cada requisição.

---

## Consulta prescritiva

Quando o usuário envia uma pergunta:

```text
Usuário seleciona uma condição
        ↓
Streamlit envia a requisição
        ↓
FastAPI recebe o payload
        ↓
Prescriptive Service inicia o fluxo
        ↓
Document Router seleciona os documentos
        ↓
Retriever busca os chunks relevantes
        ↓
Prompt Generator monta o contexto
        ↓
LLM Service executa o modelo
        ↓
Resposta técnica é gerada
        ↓
Fontes são anexadas
        ↓
Resultado retorna ao dashboard
```

---

## Consulta sem documentação

```text
Condição recebida
        ↓
Document Router verifica o catálogo
        ↓
Nenhum documento é encontrado
        ↓
LLM não é executada
        ↓
Fallback seguro é retornado
```

Essa regra é importante porque uma recomendação de manutenção sem base técnica pode aumentar o risco de uma intervenção incorreta.

---

## Analytics industrial

```text
banner.csv
        ↓
DataPreprocessor
        ↓
Normalização dos rótulos
        ↓
Classificação das condições
        ↓
EDAAnalyzer
        ↓
AnalyticsService
        ↓
Endpoint FastAPI
        ↓
Gráficos no Streamlit
```

---

# Responsabilidade das camadas

| Camada | Responsabilidade |
|---|---|
| `ingestion` | Carregar os dados industriais. |
| `ml.preprocessing` | Limpar, converter e normalizar o dataset. |
| `ml.eda` | Gerar indicadores e análises exploratórias. |
| `ml.feature_engineering` | Selecionar e preparar métricas dos sensores. |
| `ml.similarity` | Encontrar registros historicamente semelhantes. |
| `rag.document_catalog` | Manter o catálogo dos documentos técnicos. |
| `rag.document_router` | Definir quais documentos estão associados a cada falha. |
| `rag.loader` | Extrair o conteúdo dos documentos. |
| `rag.chunker` | Dividir o conteúdo em trechos menores. |
| `rag.embeddings` | Transformar textos em vetores semânticos. |
| `rag.vector_store` | Armazenar e pesquisar embeddings. |
| `rag.retriever` | Recuperar os contextos mais relevantes. |
| `rag.generator` | Construir os prompts com regras e contexto. |
| `llm.providers` | Integrar Mock, OpenAI e Ollama. |
| `llm.llm_service` | Executar a geração ou aplicar o fallback. |
| `application.prescriptive_service` | Orquestrar o fluxo prescritivo. |
| `application.analytics_service` | Preparar os dados analíticos do dashboard. |
| `bootstrap.factory` | Inicializar e conectar os componentes. |
| `api` | Expor as funcionalidades pela FastAPI. |
| `dashboard` | Apresentar a experiência visual no Streamlit. |

---

# Tecnologias utilizadas

## Linguagem

- Python 3.11

## Processamento de dados

- Pandas
- NumPy

## Machine Learning

- Scikit-learn
- SciPy

## Embeddings e NLP

- Sentence Transformers
- Transformers
- Hugging Face
- PyTorch

## Modelos de linguagem

- Ollama
- Qwen 2.5 3B
- OpenAI API opcional
- Provider Mock

## Backend

- FastAPI
- Uvicorn
- Pydantic

## Dashboard

- Streamlit
- Plotly

## Processamento documental

- PyPDF

## Configuração

- python-dotenv

## Testes e validação

- Scripts independentes de teste
- Swagger/OpenAPI
- Validação por camadas

---

# Visão resumida das tecnologias

```text
Python 3.11
    │
    ├── Pandas / NumPy
    │       └── Processamento de dados
    │
    ├── Scikit-learn / SciPy
    │       └── Machine Learning e similaridade
    │
    ├── Sentence Transformers
    │       └── Embeddings semânticos
    │
    ├── PyPDF
    │       └── Extração documental
    │
    ├── Ollama / Qwen
    │       └── Geração local
    │
    ├── FastAPI
    │       └── API REST
    │
    └── Streamlit / Plotly
            └── Interface e Analytics
```

---

> A continuação do README detalha o pipeline de Machine Learning, o funcionamento do RAG, os endpoints da API, a estrutura do projeto, os comandos de execução, exemplos de consultas e o roadmap.

# Pipeline de dados e Machine Learning

O pipeline de dados é responsável por transformar o arquivo industrial bruto em uma base consistente para análise histórica, visualização e busca por similaridade.

O arquivo utilizado é:

```text
data/raw/banner.csv
```

O dataset contém:

- identificador do evento;
- data de criação;
- condição registrada pelo operador;
- temperatura;
- RPM;
- métricas estatísticas de vibração;
- aceleração;
- curtose;
- fator de crista;
- componentes de frequência;
- informações dos eixos X e Z.

---

## Etapas do processamento

```text
banner.csv
    │
    ▼
Validação das colunas
    │
    ▼
Conversão de tipos
    │
    ▼
Tratamento de datas
    │
    ▼
Tratamento de valores numéricos
    │
    ▼
Normalização das condições
    │
    ▼
Classificação dos rótulos
    │
    ▼
Análise exploratória
    │
    ▼
Feature Engineering
    │
    ▼
Busca por similaridade
    │
    ▼
Analytics industrial
```

---

## Carregamento dos dados

O módulo de ingestão carrega o arquivo CSV e valida sua disponibilidade.

```python
from app.ingestion.loader import DataLoader

loader = DataLoader(
    file_path="data/raw/banner.csv"
)

dataframe = loader.load()
```

O carregamento original resultou em:

```text
166.796 registros
26 colunas de entrada
```

Depois do pré-processamento e da criação das colunas auxiliares, o DataFrame passou a possuir:

```text
166.796 registros
29 colunas processadas
```

---

## Pré-processamento

O `DataPreprocessor` concentra as regras de limpeza e padronização.

Entre suas responsabilidades estão:

- validar as colunas obrigatórias;
- converter `created_at` para data;
- converter métricas para valores numéricos;
- remover registros duplicados;
- preservar o rótulo original;
- normalizar o nome das condições;
- classificar falhas e estados operacionais;
- sinalizar rótulos desconhecidos.

A normalização cria as colunas:

```text
fault_original
fault_normalized
fault_category
```

### Exemplo

```text
Rótulo original:
rolamento_outer_carga_2

Rótulo normalizado:
rolamento_outer

Categoria:
falha
```

---

## Estados operacionais

Os seguintes rótulos não são tratados como falhas:

```text
normal
baseline
teste
acelerando
motor_desligado
```

Eles são classificados como:

```text
estado_operacional
```

Os demais rótulos reconhecidos são classificados como:

```text
falha
```

Quando uma condição não está mapeada, a categoria utilizada é:

```text
nao_mapeado
```

No dataset processado, nenhum registro permaneceu como não mapeado.

---

## Normalização dos rótulos

O dataset original possui 151 rótulos diferentes.

Essas variações representam:

- diferentes níveis de carga;
- diferentes rotações;
- variações de escrita;
- identificadores numéricos;
- prefixos adicionais;
- erros de digitação;
- diferentes experimentos da mesma condição.

Depois da normalização, os rótulos foram agrupados em 17 condições:

### Falhas

```text
rolamento_inner
rolamento_outer
rolamento_ball
rolamento_combination
desalinhamento
desbalanceamento
correia
polia
eccentric_rotor
cocked_rotor
ventoinha
falta_fase
```

### Estados operacionais

```text
normal
baseline
teste
acelerando
motor_desligado
```

Essa etapa evita tratar variações da mesma falha como problemas diferentes.

---

## Análise exploratória

O módulo `EDAAnalyzer` calcula indicadores sobre o dataset já processado.

Entre as análises disponíveis estão:

- visão geral do dataset;
- distribuição de falhas;
- distribuição dos estados operacionais;
- estatísticas numéricas;
- relatório de valores nulos;
- relatório de valores únicos;
- identificação de colunas constantes;
- matriz de correlação;
- estatísticas de RPM;
- estatísticas de temperatura;
- relação entre rótulos originais e normalizados.

### Exemplo de utilização

```python
from app.ml.eda import EDAAnalyzer

analyzer = EDAAnalyzer()

overview = analyzer.dataset_overview(
    processed_dataframe
)

faults = analyzer.real_fault_distribution(
    processed_dataframe
)
```

---

## Feature Engineering

O módulo de engenharia de atributos seleciona as métricas mais relevantes para representar cada evento industrial.

Foram selecionadas 16 features:

```text
temperature_c
rpm

z_rms_velocity_mm_s
x_rms_velocity_mm_s

z_peak_acceleration_g
x_peak_acceleration_g

z_peak_vel_comp_freq_hz
x_peak_vel_comp_freq_hz

z_rms_acceleration_g
x_rms_acceleration_g

z_kurtosis
x_kurtosis

z_crest_factor
x_crest_factor

z_high_freq_rms_accel_g
x_high_freq_rms_accel_g
```

Essas variáveis representam:

- estado térmico;
- velocidade de operação;
- intensidade da vibração;
- aceleração;
- comportamento das frequências;
- impulsividade;
- irregularidades mecânicas.

---

## Variância das features

A variância foi analisada para identificar atributos constantes ou pouco informativos.

Resultado:

```text
Features analisadas: 16
Features com variância zero: 0
```

Isso significa que nenhuma das features selecionadas permaneceu constante em todo o dataset.

---

## Escalonamento

Métricas industriais possuem escalas muito diferentes.

Exemplo:

```text
RPM:
0 até 3000

Temperatura:
aproximadamente 15 °C até 34 °C

Aceleração:
valores decimais menores
```

Sem escalonamento, variáveis numericamente maiores poderiam dominar o cálculo de distância.

Por isso, o pipeline prepara os valores antes da busca por similaridade.

---

## Busca por similaridade histórica

O projeto também possui uma camada voltada para comparação de eventos industriais.

O objetivo é receber um novo evento e encontrar registros anteriores com comportamento semelhante.

```text
Novo evento
    │
    ▼
Seleção das mesmas features
    │
    ▼
Transformação numérica
    │
    ▼
Escalonamento
    │
    ▼
Comparação com o histórico
    │
    ▼
Eventos mais semelhantes
```

Essa etapa permite recuperar informações como:

- quantidade de ocorrências semelhantes;
- condições históricas próximas;
- frequência de determinada condição;
- contexto operacional;
- comportamento em diferentes rotações;
- comportamento em diferentes temperaturas.

---

## Separação entre dados e documentos

O FactoryMind AI mantém duas responsabilidades separadas:

```text
DADOS HISTÓRICOS
Encontram padrões semelhantes.

DOCUMENTOS TÉCNICOS
Explicam como agir.
```

A busca histórica não substitui a documentação.

Da mesma forma, a documentação não substitui a análise dos sensores.

A combinação das duas fontes produz uma solução mais completa:

```text
O que está acontecendo?
        +
Isso já aconteceu antes?
        +
Qual procedimento deve ser consultado?
```

---

# Pipeline documental e RAG

RAG significa:

```text
Retrieval-Augmented Generation
```

Em português:

```text
Geração Aumentada por Recuperação
```

A técnica combina:

1. recuperação de conhecimento;
2. construção de contexto;
3. geração por modelo de linguagem.

O conhecimento técnico permanece fora da LLM e pode ser atualizado sem retreinamento.

---

## Por que utilizar RAG?

Treinar ou ajustar um modelo para memorizar os documentos internos teria várias limitações:

- maior custo computacional;
- necessidade de novo treinamento após alterações;
- dificuldade para rastrear a origem das respostas;
- risco de conhecimento desatualizado;
- manutenção complexa;
- pouca flexibilidade para adicionar documentos.

Com RAG, o conhecimento permanece nos arquivos da empresa.

```text
Novo documento
    │
    ▼
Extração do conteúdo
    │
    ▼
Chunking
    │
    ▼
Embeddings
    │
    ▼
Indexação
    │
    ▼
Documento disponível para consultas
```

Não é necessário retreinar a LLM.

---

## Document Catalog

O catálogo documental registra:

- identificador do documento;
- título;
- nome do arquivo;
- descrição;
- caminho;
- falhas suportadas;
- disponibilidade do arquivo.

Exemplo conceitual:

```text
Documento:
Procedimento para Correção de Desalinhamento em Motor Elétrico

Arquivo:
desalinhamento.pdf

Falha suportada:
desalinhamento
```

---

## Document Router

O `DocumentRouter` recebe uma falha e identifica quais documentos podem ser utilizados.

Exemplo:

```text
Entrada:
desalinhamento

Documento roteado:
data/documents/desalinhamento.pdf
```

Outro exemplo:

```text
Entrada:
falta_fase

Resultado:
nenhum documento cadastrado
```

O roteamento reduz o espaço de busca e impede que procedimentos de áreas diferentes sejam misturados sem necessidade.

---

## Document Loader

O Loader transforma os documentos em conteúdo textual utilizável pelo RAG.

Ele preserva:

- documento de origem;
- título;
- caminho;
- página;
- conteúdo extraído.

Estrutura conceitual:

```python
LoadedPage(
    document_id="desalinhamento",
    document_title="Procedimento para Correção...",
    page_number=2,
    text="..."
)
```

---

## Tratamento de PDFs sem camada textual

Um dos PDFs fornecidos não possuía texto extraível de forma convencional.

O arquivo apresentava conteúdo visualmente legível, mas o extrator retornava:

```text
Páginas com texto: 0
Caracteres extraídos: 0
```

Para manter o pipeline funcional, o projeto suporta uma representação textual alternativa do conteúdo.

Exemplo:

```text
rolamentos.pdf
rolamentos.txt
```

Essa estratégia permite que o documento permaneça associado ao material original, mas com conteúdo textual disponível para indexação.

---

## Chunking

Documentos inteiros podem ser grandes demais para uma consulta específica.

Por isso, o conteúdo é dividido em trechos menores chamados chunks.

Exemplo:

```text
rolamentos_p1_c0
rolamentos_p1_c1
rolamentos_p1_c2
rolamentos_p1_c3
```

Cada chunk preserva:

- documento;
- página;
- identificador;
- texto;
- posição.

### Resultado da indexação

| Documento | Chunks |
|---|---:|
| `rolamentos` | 4 |
| `desalinhamento` | 12 |
| `desbalanceamento` | 11 |
| `correias` | 11 |
| `polias` | 12 |
| `rotor_inclinado` | 12 |
| **Total** | **62** |

---

## Embeddings

Embeddings são representações numéricas do significado de um texto.

O FactoryMind AI utiliza:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Cada chunk é convertido em um vetor de:

```text
384 dimensões
```

Resultado:

```text
62 chunks
        ↓
62 embeddings
        ↓
Matriz (62, 384)
```

O modelo é multilíngue e oferece suporte adequado para consultas em português.

---

## Busca semântica

Busca por palavras-chave exige correspondência textual direta.

Busca semântica compara significados.

Exemplo:

```text
Pergunta:
Como corrigir uma falha no rolamento interno?
```

O sistema pode localizar um trecho contendo:

```text
dano localizado na pista interna
```

Mesmo que o texto do usuário não seja idêntico ao documento.

---

## Vector Store

O `VectorStore` mantém:

- embeddings;
- chunks;
- metadados;
- documentos indexados.

Quando uma consulta é enviada:

```text
Pergunta
    │
    ▼
Embedding da pergunta
    │
    ▼
Comparação com o índice
    │
    ▼
Cálculo de similaridade
    │
    ▼
Top-K chunks
```

---

## Top-K

O parâmetro `top_k` define quantos trechos podem ser recuperados.

Exemplo:

```json
{
  "top_k": 5
}
```

Nesse caso, o sistema busca até cinco contextos relevantes.

Um valor muito baixo pode remover conteúdo importante.

Um valor muito alto pode inserir ruído no prompt.

O dashboard permite alterar esse parâmetro durante a consulta.

---

## Similaridade mínima

O parâmetro `minimum_score` define o valor mínimo aceito para um contexto.

Exemplo:

```json
{
  "minimum_score": 0.20
}
```

Trechos abaixo desse limite são descartados.

Esse filtro evita enviar conteúdo pouco relacionado à LLM.

---

## Retriever

O Retriever combina:

- falha informada;
- pergunta do usuário;
- documentos roteados;
- busca vetorial;
- Top-K;
- score mínimo.

Resultado conceitual:

```text
Falha:
desalinhamento

Pergunta:
Quais cuidados de segurança devem ser executados?

Contextos recuperados:
5
```

Cada contexto contém:

```text
Documento
Página
Chunk
Texto
Similaridade
```

---

## Prompt Generator

O `PromptGenerator` monta duas partes.

### System Prompt

Define o comportamento da IA.

Entre as regras estão:

- responder apenas com base nos contextos;
- não utilizar conhecimento externo;
- não inventar ferramentas;
- não inventar tolerâncias;
- não criar páginas ou chunks;
- não tratar similaridade como certeza;
- não classificar sintomas como causas;
- não classificar segurança como ação corretiva;
- informar quando o conteúdo é insuficiente;
- recomendar validação profissional.

### User Prompt

Contém:

- condição analisada;
- pergunta;
- trechos autorizados;
- instruções de classificação;
- formato esperado da resposta.

---

## Formato da resposta

A LLM é instruída a organizar a resposta em seções como:

```text
Condição analisada

Interpretação técnica

Possíveis causas documentadas

Inspeções recomendadas

Ações corretivas documentadas

Cuidados de segurança

Critérios de validação

Limitações da análise
```

As fontes são exibidas separadamente pelo sistema.

Essa decisão reduz o risco de a LLM alterar ou inventar metadados documentais.

---

# Modelos de linguagem

O projeto implementa uma abstração de providers.

```text
LLMProvider
    │
    ├── MockLLMProvider
    ├── OllamaProvider
    └── OpenAIProvider
```

Essa arquitetura permite trocar o modelo sem modificar a lógica do RAG.

---

## Mock Provider

O provider Mock foi utilizado para validar:

- integração entre as camadas;
- construção do prompt;
- execução do serviço;
- respostas sem dependência externa;
- fallback;
- estrutura da API.

Ele não produz uma recomendação real.

---

## Ollama Provider

O provider Ollama executa modelos localmente.

Configuração utilizada:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
```

O modelo atual é:

```text
qwen2.5:3b
```

---

## Parâmetros de geração

A configuração busca reduzir respostas criativas em um contexto técnico.

Exemplo:

```python
"options": {
    "temperature": 0.1,
    "top_p": 0.85,
    "repeat_penalty": 1.15,
    "num_predict": 800,
    "num_ctx": 4096,
}
```

### Temperature

```text
Valor baixo:
respostas mais previsíveis e menos criativas
```

### Top-p

```text
Limita o conjunto de opções consideradas pelo modelo
```

### Repeat penalty

```text
Reduz repetição de frases e informações
```

### Num predict

```text
Controla o tamanho máximo da resposta
```

### Num ctx

```text
Define a janela de contexto utilizada pelo modelo
```

---

## OpenAI Provider

O projeto também possui integração opcional com a API da OpenAI.

Configuração conceitual:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sua_chave
OPENAI_MODEL=nome_do_modelo
```

O provider inclui tratamento para:

- autenticação inválida;
- falta de permissão;
- modelo inexistente;
- limite de uso;
- timeout;
- falha de conexão;
- erro HTTP.

A chave nunca deve ser enviada ao GitHub.

---

# Segurança e redução de alucinações

O FactoryMind AI aplica múltiplas camadas de proteção.

## Camada 1 — Document Router

Limita os documentos disponíveis para determinada falha.

## Camada 2 — Similaridade mínima

Descarta chunks sem relevância suficiente.

## Camada 3 — Top-K

Limita a quantidade de contexto enviado.

## Camada 4 — Prompt restritivo

Instrui a LLM a utilizar exclusivamente os documentos.

## Camada 5 — Fallback

Impede geração quando não existe documentação.

## Camada 6 — Fontes determinísticas

Documento, página, chunk e similaridade vêm do Retriever, não da LLM.

## Camada 7 — Validação humana

Toda resposta final informa que a intervenção deve ser validada por um profissional responsável.

---

## Fallback sem documentação

Exemplo:

```text
Falha:
falta_fase

Pergunta:
Como corrigir esta falha?
```

Resposta:

```text
Não existe documentação técnica cadastrada para a falha
'falta_fase'.

Não é seguro gerar uma recomendação de manutenção.

Registre e valide um novo documento técnico para esse
defeito antes de solicitar uma orientação.
```

Esse comportamento demonstra que o sistema prioriza segurança em vez de completar uma resposta sem fundamento.

---

# API REST

A aplicação utiliza FastAPI.

Ao iniciar o backend, a documentação Swagger fica disponível em:

```text
http://127.0.0.1:8000/docs
```

A documentação alternativa ReDoc fica em:

```text
http://127.0.0.1:8000/redoc
```

---

## Endpoints principais

### Root

```http
GET /
```

Retorna informações básicas da aplicação.

---

### Health check

```http
GET /health
```

Exemplo:

```json
{
  "service": "FactoryMind AI",
  "version": "1.0.0",
  "status": "online",
  "application_ready": true
}
```

---

### Estatísticas da aplicação

```http
GET /dashboard/statistics
```

Retorna informações sobre:

- documentos;
- chunks;
- vetores;
- dimensão;
- provider;
- modelo;
- falhas indexadas.

---

### Catálogo documental

```http
GET /documents
```

Retorna:

- total de documentos;
- títulos;
- arquivos;
- descrições;
- falhas suportadas;
- disponibilidade.

---

### Falhas suportadas

```http
GET /documents/supported-faults
```

Retorna apenas as condições que possuem documentação cadastrada.

---

### Consulta prescritiva

```http
POST /chat/analyze
```

Payload:

```json
{
  "fault": "desalinhamento",
  "question": "Quais inspeções, cuidados de segurança e ações corretivas devem ser realizados?",
  "top_k": 5,
  "minimum_score": 0.20
}
```

Resposta resumida:

```json
{
  "fault": "desalinhamento",
  "question": "Quais inspeções devem ser realizadas?",
  "has_documentation": true,
  "answer_generated": true,
  "answer": "Resposta gerada...",
  "provider": "ollama",
  "model": "qwen2.5:3b",
  "contexts_retrieved": 5,
  "sources": []
}
```

---

## Endpoints analíticos

### Dashboard completo

```http
GET /analytics/dashboard
```

Retorna:

```text
overview
category_distribution
fault_distribution
operational_distribution
events_over_time
metrics_by_fault
recent_events
```

### Resumo

```http
GET /analytics/overview
```

### Falhas

```http
GET /analytics/faults
```

### Estados operacionais

```http
GET /analytics/states
```

### Linha do tempo

```http
GET /analytics/timeline
```

### Eventos recentes

```http
GET /analytics/recent
```

---

# Dashboard

A interface foi construída com Streamlit e Plotly.

Endereço padrão:

```text
http://localhost:8501
```

A navegação contém:

```text
Consulta prescritiva
Analytics industrial
Visão geral
Documentos
Histórico
Arquitetura
```

---

## Consulta prescritiva

Permite:

- selecionar a falha;
- definir Top-K;
- ajustar similaridade mínima;
- escrever uma pergunta;
- executar o pipeline;
- visualizar a resposta;
- visualizar o provider;
- visualizar o modelo;
- visualizar os chunks recuperados;
- conferir as fontes.

---

## Analytics industrial

Apresenta:

- eventos analisados;
- registros de falha;
- estados operacionais;
- tipos de falha;
- RPM médio;
- temperatura média;
- rótulos normalizados;
- registros não mapeados;
- gráfico de categorias;
- gráfico de distribuição das falhas;
- linha do tempo;
- RPM médio por falha;
- temperatura média por falha;
- eventos recentes.

Os gráficos são interativos e permitem:

- zoom;
- hover;
- seleção de séries;
- exportação visual;
- inspeção de valores.

---

## Visão geral

Apresenta informações do índice documental:

- documentos;
- chunks;
- vetores;
- dimensão;
- falhas indexadas;
- provider;
- modelo.

---

## Documentos

Apresenta o catálogo técnico.

Cada documento exibe:

- título;
- ID;
- arquivo;
- descrição;
- falhas suportadas;
- disponibilidade.

---

## Histórico

Armazena temporariamente as consultas executadas durante a sessão.

Informações exibidas:

- falha;
- pergunta;
- documentação disponível;
- resposta gerada;
- provider;
- modelo;
- contextos recuperados.

---

## Arquitetura

Apresenta:

- fluxo completo da solução;
- componentes;
- responsabilidade de cada camada.

Essa página foi criada para facilitar demonstrações técnicas e apresentações.

---

# Como executar

## Pré-requisitos

Antes de iniciar, instale:

```text
Python 3.11
Git
Ollama
```

Recomenda-se pelo menos:

```text
8 GB de memória RAM
```

Para uma experiência melhor com modelos locais:

```text
16 GB ou mais
```

A solução foi projetada para permanecer dentro da restrição do case:

```text
até 32 GB de RAM
GPU com até 16 GB de memória dedicada
```

---

## Clonar o repositório

```bash
git clone https://github.com/arcspots/FactoryMindAI.git
```

```bash
cd FactoryMindAI
```

---

## Criar o ambiente virtual

### Windows PowerShell

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Caso o PowerShell bloqueie a ativação:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Depois:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Linux ou macOS

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

---

## Instalar as dependências

```bash
pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

A primeira instalação pode levar alguns minutos devido às bibliotecas de Machine Learning e embeddings.

---

## Configurar as variáveis de ambiente

Copie o arquivo de exemplo.

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

### Linux ou macOS

```bash
cp .env.example .env
```

Conteúdo recomendado:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b

OPENAI_API_KEY=
OPENAI_MODEL=

FACTORYMIND_API_URL=http://127.0.0.1:8000
```

---

## Instalar o modelo local

Baixe o modelo:

```bash
ollama pull qwen2.5:3b
```

Confira:

```bash
ollama list
```

O modelo deve aparecer:

```text
qwen2.5:3b
```

---

## Iniciar o Ollama

```bash
ollama serve
```

O servidor local ficará disponível em:

```text
http://127.0.0.1:11434
```

Mantenha esse terminal aberto.

---

## Iniciar a FastAPI

Em outro terminal:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
uvicorn app.main:app --reload
```

A API ficará disponível em:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

---

## Iniciar o dashboard

Em um terceiro terminal:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
streamlit run app/dashboard/app.py
```

O dashboard ficará disponível em:

```text
http://localhost:8501
```

---

## Ordem recomendada

```text
Terminal 1:
ollama serve

Terminal 2:
uvicorn app.main:app --reload

Terminal 3:
streamlit run app/dashboard/app.py
```

---

## Encerrar os serviços

Em cada terminal:

```text
Ctrl + C
```

---

# Testes do projeto

O projeto possui scripts independentes para validar cada camada.

## Dados

```bash
python -m scripts.test_loader
```

```bash
python -m scripts.test_preprocessing
```

```bash
python -m scripts.test_eda
```

```bash
python -m scripts.test_feature_engineering
```

```bash
python -m scripts.test_similarity
```

---

## Documentos e RAG

```bash
python -m scripts.test_document_router
```

```bash
python -m scripts.test_document_loader
```

```bash
python -m scripts.test_chunker
```

```bash
python -m scripts.test_embeddings
```

```bash
python -m scripts.test_vector_store
```

```bash
python -m scripts.test_retriever
```

```bash
python -m scripts.test_generator
```

---

## LLM e aplicação

```bash
python -m scripts.test_llm_service
```

```bash
python -m scripts.test_ollama_provider
```

```bash
python -m scripts.test_prescriptive_service
```

```bash
python -m scripts.test_factory
```

---

## Analytics

```bash
python -m scripts.test_analytics_service
```

Resultado esperado:

```text
Total de registros: 166796
Registros de falha: 151014
Estados operacionais: 15782
Tipos de falha: 12
Rótulos não mapeados: 0
```

---

## Teste manual recomendado

Depois de iniciar os três serviços, valide:

```text
1. Health check
2. Swagger
3. Consulta de desalinhamento
4. Consulta de rolamento
5. Consulta sem documentação
6. Analytics industrial
7. Catálogo de documentos
8. Histórico da sessão
9. Arquitetura
```

---

# Estrutura do projeto

A estrutura foi organizada por responsabilidade técnica.

```text
FactoryMindAI/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── analytics.py
│   │   ├── chat.py
│   │   ├── dashboard.py
│   │   ├── documents.py
│   │   ├── events.py
│   │   ├── health.py
│   │   └── schemas.py
│   │
│   ├── application/
│   │   ├── analytics_service.py
│   │   ├── models.py
│   │   └── prescriptive_service.py
│   │
│   ├── bootstrap/
│   │   └── factory.py
│   │
│   ├── dashboard/
│   │   └── app.py
│   │
│   ├── ingestion/
│   │   └── loader.py
│   │
│   ├── llm/
│   │   ├── llm_service.py
│   │   ├── models.py
│   │   └── providers.py
│   │
│   ├── ml/
│   │   ├── eda.py
│   │   ├── feature_engineering.py
│   │   ├── preprocessing.py
│   │   └── similarity.py
│   │
│   └── rag/
│       ├── chunker.py
│       ├── document_catalog.py
│       ├── document_router.py
│       ├── embeddings.py
│       ├── generator.py
│       ├── loader.py
│       ├── retriever.py
│       └── vector_store.py
│
├── data/
│   ├── documents/
│   │   ├── correias.pdf
│   │   ├── desalinhamento.pdf
│   │   ├── desbalanceamento.pdf
│   │   ├── polias.pdf
│   │   ├── rolamentos.pdf
│   │   ├── rolamentos.txt
│   │   └── rotor_inclinado.pdf
│   │
│   ├── exports/
│   │   └── .gitkeep
│   │
│   ├── processed/
│   │   └── .gitkeep
│   │
│   └── raw/
│       └── banner.csv
│
├── docs/
│   └── images/
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── .gitkeep
│
├── scripts/
│   ├── test_analytics_service.py
│   ├── test_chunker.py
│   ├── test_document_loader.py
│   ├── test_document_router.py
│   ├── test_eda.py
│   ├── test_embeddings.py
│   ├── test_factory.py
│   ├── test_feature_engineering.py
│   ├── test_generator.py
│   ├── test_llm_service.py
│   ├── test_loader.py
│   ├── test_ollama_provider.py
│   ├── test_openai_provider.py
│   ├── test_preprocessing.py
│   ├── test_prescriptive_service.py
│   ├── test_retriever.py
│   ├── test_similarity.py
│   └── test_vector_store.py
│
├── tests/
│   └── .gitkeep
│
├── vector_store/
│   └── .gitkeep
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

# Exemplos de uso

## Exemplo 1 — Desalinhamento

### Falha

```text
desalinhamento
```

### Pergunta

```text
Quais inspeções, cuidados de segurança e ações corretivas devem ser realizados?
```

### Fluxo executado

```text
Seleção da falha
        ↓
Document Router
        ↓
desalinhamento.pdf
        ↓
Busca vetorial
        ↓
5 chunks recuperados
        ↓
Prompt estruturado
        ↓
Ollama + Qwen 2.5 3B
        ↓
Resposta prescritiva
```

### Resultado esperado

A resposta é organizada em seções como:

```text
Condição analisada

Interpretação técnica

Possíveis causas documentadas

Inspeções recomendadas

Ações corretivas documentadas

Cuidados de segurança

Critérios de validação

Limitações da análise
```

As fontes recuperadas são apresentadas separadamente com:

```text
Documento
Página
Chunk
Similaridade
```

---

## Exemplo 2 — Falha na pista interna do rolamento

### Falha

```text
rolamento_inner
```

### Pergunta

```text
Quais são as possíveis causas, sintomas e procedimentos de inspeção para esta falha?
```

O sistema pesquisa somente os documentos associados à condição e recupera trechos relacionados a:

- pista interna;
- sobrecarga;
- montagem inadequada;
- fadiga;
- lubrificação;
- vibração;
- aquecimento;
- inspeção.

---

## Exemplo 3 — Desbalanceamento

### Falha

```text
desbalanceamento
```

### Pergunta

```text
Quais medições devem ser realizadas antes de executar a manutenção?
```

O Retriever prioriza trechos relacionados a:

- vibração;
- inspeção;
- medições;
- instrumentos;
- validação antes e depois da intervenção.

---

## Exemplo 4 — Correias

### Falha

```text
correia
```

### Pergunta

```text
Quais sinais indicam desgaste e quando a correia deve ser substituída?
```

O sistema consulta o procedimento de transmissão por correias e retorna somente os trechos relevantes para a pergunta.

---

## Exemplo 5 — Polias

### Falha

```text
polia
```

### Pergunta

```text
Como identificar desalinhamento ou desgaste nas polias?
```

A resposta pode utilizar trechos relacionados a:

- excentricidade;
- desalinhamento;
- desgaste das ranhuras;
- vibração;
- inspeção visual;
- validação operacional.

---

## Exemplo 6 — Rotor inclinado

### Falha

```text
cocked_rotor
```

### Pergunta

```text
Quais procedimentos são recomendados para corrigir esta condição?
```

O sistema consulta o documento de rotor inclinado e retorna os procedimentos documentados.

---

## Exemplo 7 — Critérios de validação

### Falha

```text
desalinhamento
```

### Pergunta

```text
Quais critérios validam que a manutenção foi concluída corretamente?
```

Essa consulta demonstra que a mesma documentação pode responder perguntas diferentes sem retornar sempre o mesmo conteúdo.

---

## Exemplo 8 — Informações de registro

### Falha

```text
desalinhamento
```

### Pergunta

```text
Quais informações devem ser registradas após a manutenção?
```

O sistema pode recuperar trechos sobre:

- data da intervenção;
- identificação do equipamento;
- rotação;
- vibração inicial;
- vibração final;
- temperatura;
- quantidade de calços;
- observações técnicas.

---

## Exemplo 9 — Segurança

### Falha

```text
rolamento_outer
```

### Pergunta

```text
Quais cuidados de segurança estão documentados para esta manutenção?
```

Essa consulta demonstra a recuperação de uma intenção específica dentro da documentação.

---

## Exemplo 10 — Condição sem documentação

### Falha

```text
falta_fase
```

### Pergunta

```text
Como corrigir esta falha?
```

### Resultado esperado

```text
Não existe documentação técnica cadastrada para a falha
'falta_fase'.

Não é seguro gerar uma recomendação de manutenção.

Registre e valide um novo documento técnico para esse
defeito antes de solicitar uma orientação.
```

Esse é um dos comportamentos mais importantes da solução.

O sistema reconhece que a falha existe no dataset, mas não utiliza conhecimento externo para gerar uma recomendação não autorizada.

---

# Screenshots

Crie a pasta:

```text
docs/images/
```

Depois salve as imagens com estes nomes:

```text
dashboard-consulta.png
dashboard-analytics.png
fontes-rag.png
swagger-api.png
documentos.png
arquitetura.png
```

Adicione as imagens nesta seção depois de capturá-las.

## Consulta prescritiva

```markdown
![Consulta prescritiva](docs/images/dashboard-consulta.png)
```

## Analytics industrial

```markdown
![Analytics industrial](docs/images/dashboard-analytics.png)
```

## Fontes recuperadas pelo RAG

```markdown
![Fontes recuperadas](docs/images/fontes-rag.png)
```

## Swagger da API

```markdown
![Swagger da API](docs/images/swagger-api.png)
```

## Catálogo documental

```markdown
![Catálogo documental](docs/images/documentos.png)
```

## Arquitetura da solução

```markdown
![Arquitetura](docs/images/arquitetura.png)
```


---

# Demonstração em vídeo

Uma demonstração curta pode seguir este roteiro:

```text
1. Abrir o Dashboard
2. Mostrar a API conectada
3. Abrir o Analytics Industrial
4. Mostrar os principais indicadores
5. Navegar pelos gráficos
6. Abrir a Consulta Prescritiva
7. Executar uma consulta documentada
8. Mostrar a resposta do Qwen
9. Mostrar as fontes recuperadas
10. Executar uma consulta sem documentação
11. Abrir o Swagger
12. Mostrar a página de Arquitetura
```

Duração recomendada:

```text
2 a 4 minutos
```

---

# Decisões arquiteturais

## RAG em vez de treinamento do modelo

O conhecimento técnico da empresa permanece nos documentos.

Isso permite:

- atualização rápida;
- menor custo;
- rastreabilidade;
- troca de documentos sem retreinamento;
- separação entre modelo e conhecimento.

---

## LLM como camada de apresentação

A LLM não é responsável por descobrir quais documentos existem.

Ela recebe apenas os trechos recuperados pelo sistema.

```text
Retriever:
seleciona o conhecimento

LLM:
organiza o conhecimento em linguagem natural
```

---

## Fontes fora da responsabilidade da LLM

Os metadados são extraídos diretamente dos objetos retornados pelo Retriever.

```text
Documento
Página
Chunk
Similaridade
```

Esses dados não dependem da geração textual.

Essa decisão reduz o risco de referências inventadas.

---

## Inicialização única

Os embeddings e o Vector Store são construídos durante a inicialização da API.

Eles não são recriados para cada consulta.

Benefícios:

- menor tempo de resposta;
- menor consumo repetido;
- arquitetura mais eficiente;
- melhor experiência no dashboard.

---

## API separada da interface

O Streamlit não executa diretamente a lógica do RAG.

Ele consome a FastAPI.

```text
Streamlit
    ↓
FastAPI
    ↓
Application Service
    ↓
RAG / LLM / Analytics
```

Isso permite substituir o Streamlit futuramente por:

- React;
- Angular;
- aplicativo móvel;
- ERP;
- sistema supervisório;
- MES;
- chatbot corporativo;
- integração via n8n.

---

## Analytics reutilizando o pré-processamento

O dashboard analítico não criou uma segunda regra de normalização.

Ele utiliza o mesmo `DataPreprocessor` e o mesmo `EDAAnalyzer` usados nos testes.

Essa decisão evita divergências entre:

```text
números do terminal
números da API
números do dashboard
```

---

# Limitações atuais

O projeto é um MVP técnico e possui limitações conhecidas.

## Qualidade da LLM local

O modelo `qwen2.5:3b` é leve e adequado para demonstração local, mas ainda pode:

- classificar incorretamente alguns itens;
- misturar sintomas e causas;
- repetir informações;
- interpretar trechos incompletos;
- produzir frases tecnicamente imperfeitas.

Por isso, a resposta deve ser validada por um profissional responsável.

---

## Qualidade dos documentos

A precisão do RAG depende diretamente da qualidade da documentação.

Problemas possíveis:

- PDF sem camada textual;
- páginas digitalizadas;
- texto desalinhado;
- seções mal formatadas;
- trechos incompletos;
- documentos desatualizados.

---

## Base documental reduzida

A versão atual possui seis documentos técnicos indexados.

Uma implantação real exigiria:

- maior cobertura documental;
- validação por especialistas;
- versionamento dos documentos;
- aprovação técnica;
- gestão de validade;
- controle de acesso.

---

## Vector Store em memória

A versão atual utiliza um índice vetorial em memória.

Para um volume maior, podem ser adotadas soluções como:

- FAISS;
- Chroma;
- Qdrant;
- Weaviate;
- Milvus;
- PostgreSQL com pgvector.

---

## Histórico não persistente

O histórico exibido no Streamlit permanece somente durante a sessão.

Ao reiniciar a aplicação, ele é perdido.

Uma evolução futura pode armazenar:

- pergunta;
- resposta;
- usuário;
- fontes;
- horário;
- modelo;
- feedback;
- equipamento analisado.

---

## Sem autenticação

A versão atual não possui login ou perfis de acesso.

Em produção, seria necessário implementar:

- autenticação;
- autorização;
- trilha de auditoria;
- perfis por função;
- gestão de usuários;
- isolamento de documentos.

---

## Sem integração em tempo real

Os eventos são analisados a partir do dataset histórico.

A aplicação ainda não recebe telemetria contínua de sensores ou sistemas externos.

---

# Possíveis evoluções

## Upload de documentos

Permitir que um administrador envie um novo PDF pelo dashboard.

```text
Upload
    ↓
Validação
    ↓
Extração
    ↓
Chunking
    ↓
Embeddings
    ↓
Indexação
    ↓
Documento disponível
```

---

## Persistência do Vector Store

Salvar os embeddings em disco ou banco vetorial.

Isso evita reconstrução após cada reinicialização.

---

## Banco de dados

Armazenar:

- eventos;
- consultas;
- usuários;
- documentos;
- feedback;
- relatórios;
- auditoria.

Tecnologias possíveis:

```text
PostgreSQL
SQL Server
SQLite
MongoDB
```

---

## Relatório técnico automático

Gerar um PDF após cada análise contendo:

- falha;
- pergunta;
- resposta;
- fontes;
- data;
- equipamento;
- operador;
- provider;
- modelo;
- campo de assinatura.

---

## Feedback da recomendação

Adicionar:

```text
Resposta útil?

Sim
Não
```

O feedback pode ser utilizado para:

- avaliar qualidade;
- ajustar prompts;
- identificar documentos insuficientes;
- gerar métricas;
- criar dataset de avaliação.

---

## Reranking

Adicionar uma segunda etapa para reordenar os chunks recuperados.

Exemplo:

```text
Busca vetorial
    ↓
20 candidatos
    ↓
Reranker
    ↓
5 melhores contextos
```

Isso pode melhorar consultas sobre:

- causas;
- segurança;
- ações corretivas;
- validação;
- inspeções.

---

## Modelos locais maiores

A arquitetura permite trocar o modelo configurado no `.env`.

Possíveis opções:

```text
qwen2.5:7b
mistral
llama
gemma
```

A escolha depende da infraestrutura disponível.

---

## Agentes especializados

Uma evolução possível seria dividir o processamento entre agentes:

```text
Agente Histórico
Agente Documental
Agente de Segurança
Agente de Similaridade
Agente de Validação
Agente de Resposta
```

Um orquestrador poderia combinar os resultados.

---

## Integração com n8n

O n8n poderia automatizar:

- recebimento de eventos;
- criação de chamados;
- notificações;
- envio de e-mails;
- integração com WhatsApp;
- atualização de ERP;
- envio de relatórios;
- acionamento de manutenção.

---

## Integração com FactoryPulse

O FactoryPulse pode atuar como camada de monitoramento em tempo real.

```text
Sensores
    ↓
FactoryPulse
    ↓
Telemetria em tempo real
    ↓
FactoryMind AI
    ↓
Busca histórica
    ↓
RAG
    ↓
Recomendação
```

Essa integração permitiria combinar:

### FactoryPulse

- .NET;
- React;
- SignalR;
- telemetria;
- alertas;
- monitoramento.

### FactoryMind AI

- Python;
- Machine Learning;
- busca por similaridade;
- documentos;
- RAG;
- LLM;
- recomendação prescritiva.

---

## Integração industrial

A solução pode ser integrada a:

- MES;
- ERP;
- SCADA;
- sistemas supervisórios;
- bancos de dados corporativos;
- filas de eventos;
- APIs de telemetria;
- plataformas IoT.

---

## Multiempresa

Uma evolução SaaS pode isolar:

```text
Empresa
Documentos
Usuários
Eventos
Embeddings
Consultas
Configurações
```

Cada organização teria sua própria base de conhecimento.

---

## Observabilidade

Adicionar:

- logs estruturados;
- métricas de latência;
- tempo do Retriever;
- tempo da LLM;
- quantidade de tokens;
- falhas por endpoint;
- taxa de fallback;
- score médio;
- documentos mais utilizados.

---

# Roadmap

## Versão atual — 1.0

- [x] Carregamento do dataset
- [x] Pré-processamento
- [x] Normalização dos rótulos
- [x] Separação entre falhas e estados operacionais
- [x] Análise exploratória
- [x] Feature Engineering
- [x] Busca por similaridade
- [x] Catálogo documental
- [x] Document Router
- [x] Document Loader
- [x] Chunking
- [x] Embeddings
- [x] Vector Store
- [x] Retriever
- [x] Prompt Generator
- [x] Provider Mock
- [x] Provider OpenAI
- [x] Provider Ollama
- [x] Modelo Qwen 2.5 3B
- [x] Fallback sem documentação
- [x] FastAPI
- [x] Swagger
- [x] Streamlit
- [x] Analytics industrial
- [x] Gráficos interativos
- [x] Fontes rastreáveis
- [x] Histórico da sessão
- [x] Página de arquitetura

## Próximas versões

- [ ] Persistência do Vector Store
- [ ] Banco de dados
- [ ] Upload de documentos
- [ ] Autenticação e autorização
- [ ] Histórico persistente
- [ ] Reranking
- [ ] Relatório técnico em PDF
- [ ] Feedback das respostas
- [ ] Observabilidade
- [ ] Integração com n8n
- [ ] Integração com FactoryPulse
- [ ] Consumo de telemetria em tempo real
- [ ] Multiempresa
- [ ] Agentes especializados
- [ ] Deploy em nuvem
- [ ] Otimização Docker CPU-only

---

# Perguntas frequentes

## O projeto treina uma LLM?

Não.

A LLM é utilizada como camada de geração.

O conhecimento técnico é recuperado dos documentos por meio do RAG.

---

## É necessário retreinar a IA quando um documento é adicionado?

Não.

É necessário apenas:

```text
carregar
dividir
vetorizar
indexar
```

Depois disso, o documento já pode ser utilizado nas consultas.

---

## O sistema funciona sem internet?

Sim, desde que:

- o modelo já esteja baixado;
- o Ollama esteja instalado;
- as dependências estejam instaladas.

---

## A aplicação envia os documentos para serviços externos?

Na configuração com Ollama, não.

O processamento ocorre localmente.

---

## É possível usar OpenAI?

Sim.

Basta configurar:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sua_chave
OPENAI_MODEL=nome_do_modelo
```

---

## É possível usar outro modelo no Ollama?

Sim.

Altere:

```env
OLLAMA_MODEL=nome_do_modelo
```

---

## Por que o projeto possui um provider Mock?

Para validar a arquitetura sem depender de uma LLM real.

Ele permite testar:

- fluxo;
- integração;
- fallback;
- API;
- estrutura da resposta.

---

## Por que não enviar o documento inteiro para a LLM?

Porque isso:

- aumenta o contexto;
- aumenta o tempo;
- aumenta o ruído;
- pode ultrapassar limites;
- reduz a precisão.

O RAG envia somente os chunks relevantes.

---

## Similaridade é uma probabilidade?

Não.

O valor de similaridade indica proximidade vetorial entre a pergunta e o trecho.

Ele não representa certeza de diagnóstico.

---

## A resposta pode substituir um técnico?

Não.

O FactoryMind AI é uma ferramenta de apoio à decisão.

A avaliação e a intervenção devem ser realizadas por profissionais qualificados.

---

# Critérios atendidos pelo projeto

A solução contempla os principais itens solicitados no estudo de caso.

| Critério | Implementação |
|---|---|
| Arquitetura da solução | Arquitetura modular por camadas |
| Arquitetura técnica | FastAPI, Streamlit, RAG, Ollama e serviços |
| Tratamento de documentos | Loader, Router, Chunker e Embeddings |
| Modelo de linguagem | Qwen 2.5 3B com Ollama |
| Consulta de conhecimento | Retriever e Vector Store |
| Falha sem documento | Fallback seguro |
| Dashboard | Streamlit e Plotly |
| Gráficos e indicadores | Analytics Industrial |
| API | FastAPI e Swagger |
| Dados industriais | CSV com 166.796 registros |
| Busca por similaridade | Camada de ML |
| Execução comercial | Modelo local leve |
| Documentação | README e Swagger |
| Organização | Separação por responsabilidade |
| Diferencial de integração | API REST |
| Diferencial visual | Dashboard interativo |

---

# Conceitos demonstrados

O projeto demonstra conhecimentos em:

## Engenharia de Software

- organização modular;
- separação de responsabilidades;
- injeção de dependências;
- application factory;
- contratos por provider;
- tratamento de erros;
- configuração por ambiente;
- API REST.

## Engenharia de Dados

- carregamento;
- limpeza;
- normalização;
- transformação;
- validação;
- análise exploratória;
- métricas.

## Machine Learning

- Feature Engineering;
- escalonamento;
- similaridade;
- representação numérica;
- análise de variância.

## Inteligência Artificial Generativa

- RAG;
- embeddings;
- busca vetorial;
- prompts;
- providers;
- LLM local;
- redução de alucinação.

## Produto

- dashboard;
- analytics;
- histórico;
- rastreabilidade;
- experiência de uso;
- documentação;
- arquitetura visual.

---

# Conclusão

O FactoryMind AI foi desenvolvido para demonstrar como dados industriais, documentos técnicos e modelos de linguagem podem ser combinados em uma única plataforma.

A solução vai além de uma simples interface de chat.

Ela integra:

```text
dados históricos
+
análise exploratória
+
busca por similaridade
+
documentação técnica
+
embeddings
+
RAG
+
LLM local
+
API
+
dashboard
```

O resultado é um MVP de apoio à decisão para manutenção industrial, capaz de recuperar conhecimento interno, apresentar fontes e recusar recomendações sem documentação disponível.

A arquitetura foi construída para permitir evolução gradual, integração com sistemas industriais e substituição de componentes sem reescrever o sistema inteiro.

---

# Autor

<div align="center">

## Alyson Ribeiro Cabreira

Desenvolvedor Full Stack com foco em Backend, Inteligência Artificial, Python, .NET e arquitetura de software.

[![GitHub](https://img.shields.io/badge/GitHub-arcspots-181717?logo=github&logoColor=white)](https://github.com/arcspots)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Alyson_Ribeiro-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alyson-ribeiro-771578273/)

</div>

---

# Aviso de responsabilidade

O FactoryMind AI é um projeto técnico e educacional de apoio à decisão.

As recomendações geradas:

- não substituem inspeção profissional;
- não substituem normas internas;
- não substituem procedimentos oficiais;
- não substituem responsabilidade técnica;
- não devem ser aplicadas automaticamente em equipamentos reais.

Toda intervenção deve ser validada por profissionais responsáveis e seguir as normas de segurança aplicáveis.

---

<div align="center">

## FactoryMind AI

### Dados industriais transformados em conhecimento técnico acionável.

**Python • Machine Learning • RAG • Ollama • FastAPI • Streamlit**

</div>