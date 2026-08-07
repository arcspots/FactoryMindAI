<div align="center">

# FactoryMind AI

### Plataforma de Manutenção Preditiva e Prescritiva com Machine Learning, RAG e LLM local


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


O **FactoryMind AI** combina dados industriais, busca por similaridade, documentos técnicos e modelos de linguagem para apoiar decisões de manutenção de forma rastreável e fundamentada.

</div>

---

## Sobre o projeto

O FactoryMind AI foi desenvolvido para atuar como um copiloto de manutenção industrial.

A solução analisa dados históricos de sensores, identifica condições operacionais, consulta documentos técnicos internos e gera recomendações prescritivas utilizando RAG — Retrieval-Augmented Generation.

O sistema busca responder não apenas:

> Quando um equipamento pode apresentar uma falha?

Mas também:

> Quais inspeções, cuidados de segurança e ações corretivas estão documentados para essa condição?

---

## Demonstração em vídeo

Uma demonstração completa do funcionamento do sistema está disponível no YouTube:

[Assista à demonstração do FactoryMind AI](https://youtu.be/GnlZ2OLLkWU)

O vídeo apresenta a inicialização da aplicação, o dashboard, o Swagger, consultas com RAG, respostas com fontes rastreáveis, analytics industriais, scripts de teste e o fallback seguro para falhas sem documentação cadastrada.

---

## Principais funcionalidades

- Processamento de dados industriais em CSV.
- Normalização de rótulos de falhas.
- Separação entre falhas e estados operacionais.
- Análise exploratória de dados.
- Feature Engineering com métricas de sensores.
- Busca por eventos historicamente semelhantes.
- Carregamento e tratamento de documentos técnicos.
- Divisão dos documentos em chunks.
- Geração de embeddings semânticos.
- Busca vetorial com filtro por similaridade.
- RAG com fontes rastreáveis.
- Execução local com Ollama e Qwen 2.5 3B.
- API REST com FastAPI.
- Documentação automática com Swagger.
- Dashboard interativo com Streamlit.
- Gráficos analíticos com Plotly.
- Fallback seguro para falhas sem documentação.

---

## Resultados do processamento

| Indicador | Resultado |
|---|---:|
| Registros analisados | 166.796 |
| Registros de falha | 151.014 |
| Estados operacionais | 15.782 |
| Rótulos originais | 151 |
| Condições normalizadas | 17 |
| Tipos de falha | 12 |
| Rótulos não mapeados | 0 |
| Documentos indexados | 6 |
| Chunks documentais | 62 |
| Dimensão dos embeddings | 384 |
| RPM médio | 1.179,79 |
| Temperatura média | 23,27 °C |

---

## Arquitetura

```text
                    FactoryMind AI

        ┌──────────────────────────────┐
        │        banner.csv            │
        │ Dados históricos e sensores  │
        └──────────────┬───────────────┘
                       │
                       ▼
              Pré-processamento
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
          Busca por similaridade histórica
                       │
                       ▼
                Analytics Service
                       │
                       ├─────────────────────┐
                       │                     │
                       ▼                     ▼
                  FastAPI              Dashboard
                                          
        ┌──────────────────────────────┐
        │      Documentos técnicos     │
        │        PDF e TXT             │
        └──────────────┬───────────────┘
                       │
                       ▼
                Document Router
                       │
                       ▼
                Document Loader
                       │
                       ▼
                    Chunker
                       │
                       ▼
                  Embeddings
                       │
                       ▼
                 Vector Store
                       │
                       ▼
                   Retriever
                       │
                       ▼
               Prompt Generator
                       │
                       ▼
              Ollama + Qwen 2.5
                       │
                       ▼
         Recomendação prescritiva + fontes
```

---

## Fluxo de uma consulta

```text
Usuário seleciona uma falha
        ↓
Digite uma pergunta técnica
        ↓
FastAPI recebe a solicitação
        ↓
Document Router seleciona os documentos
        ↓
Retriever busca os chunks mais relevantes
        ↓
Prompt Generator monta o contexto
        ↓
Qwen gera a resposta
        ↓
Dashboard apresenta a recomendação
        ↓
Documento, página, chunk e similaridade são exibidos
```

---

## Segurança contra alucinações

O sistema possui regras para impedir respostas sem base documental.

Quando uma falha não possui documento técnico cadastrado, a LLM não é executada.

Exemplo:

```text
Não existe documentação técnica cadastrada para a falha
'falta_fase'.

Não é seguro gerar uma recomendação de manutenção.

Registre e valide um novo documento técnico para esse
defeito antes de solicitar uma orientação.
```

Outras proteções utilizadas:

- filtro por documento;
- similaridade mínima;
- limite de contextos;
- prompt restritivo;
- fontes determinadas pelo Retriever;
- validação profissional recomendada.

---

## Analytics industrial

O dashboard utiliza os dados reais do arquivo `banner.csv`.

A página analítica apresenta:

- total de eventos;
- registros de falha;
- estados operacionais;
- tipos de falha;
- RPM médio;
- temperatura média;
- distribuição das falhas;
- falhas versus estados operacionais;
- eventos ao longo do tempo;
- RPM médio por condição;
- temperatura média por condição;
- eventos recentes.

---

## Tecnologias

### Backend

- Python 3.11
- FastAPI
- Uvicorn
- Pydantic

### Dados e Machine Learning

- Pandas
- NumPy
- Scikit-learn
- SciPy

### RAG e NLP

- Sentence Transformers
- Transformers
- PyTorch
- PyPDF
- Embeddings multilíngues

### Modelos de linguagem

- Ollama
- Qwen 2.5 3B
- OpenAI opcional
- Provider Mock

### Interface e visualização

- Streamlit
- Plotly

---

## Estrutura do projeto

```text
FactoryMindAI/
│
├── app/
│   ├── api/
│   ├── application/
│   ├── bootstrap/
│   ├── dashboard/
│   ├── ingestion/
│   ├── llm/
│   ├── ml/
│   ├── rag/
│   └── main.py
│
├── data/
│   ├── documents/
│   ├── exports/
│   ├── processed/
│   └── raw/
│       └── banner.csv
│
├── scripts/
├── tests/
├── models/
├── notebooks/
├── vector_store/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Como executar

### 1. Clone o repositório

```bash
git clone https://github.com/arcspots/FactoryMindAI.git
cd FactoryMindAI
```

### 2. Crie o ambiente virtual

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

### 3. Instale as dependências

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure o ambiente

```powershell
Copy-Item .env.example .env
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

### 5. Baixe o modelo local

```powershell
ollama pull qwen2.5:3b
```

### 6. Inicie o Ollama

```powershell
ollama serve
```

### 7. Inicie a API

Em outro terminal:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

### 8. Inicie o dashboard

Em outro terminal:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/dashboard/app.py
```

Dashboard:

```text
http://localhost:8501
```

---

## Endpoints principais

| Método | Endpoint | Descrição |
|---|---|---|
| GET | `/health` | Estado da aplicação |
| GET | `/dashboard/statistics` | Estatísticas do RAG |
| GET | `/documents` | Catálogo documental |
| GET | `/documents/supported-faults` | Falhas com documentação |
| POST | `/chat/analyze` | Consulta prescritiva |
| GET | `/analytics/dashboard` | Dashboard analítico completo |
| GET | `/analytics/overview` | Visão geral dos dados |
| GET | `/analytics/faults` | Distribuição das falhas |
| GET | `/analytics/states` | Estados operacionais |
| GET | `/analytics/timeline` | Eventos ao longo do tempo |
| GET | `/analytics/recent` | Eventos recentes |

---

## Exemplo de consulta

### Requisição

```json
{
  "fault": "desalinhamento",
  "question": "Quais inspeções, cuidados de segurança e ações corretivas devem ser realizados?",
  "top_k": 5,
  "minimum_score": 0.20
}
```

### Resposta

A resposta é organizada em seções:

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

Cada resposta também apresenta:

- documento consultado;
- página;
- chunk;
- similaridade;
- provider;
- modelo utilizado.

---

## Consultas sugeridas

```text
Falha: desalinhamento
Pergunta: Quais critérios validam que a manutenção foi concluída corretamente?
```

```text
Falha: rolamento_inner
Pergunta: Quais são as possíveis causas, sintomas e procedimentos de inspeção?
```

```text
Falha: desbalanceamento
Pergunta: Quais medições devem ser realizadas antes da manutenção?
```

```text
Falha: correia
Pergunta: Quais sinais indicam desgaste e quando a correia deve ser substituída?
```

```text
Falha: falta_fase
Pergunta: Como corrigir esta falha?
```

A última consulta demonstra o fallback quando não existe documentação disponível.

---

## Testes

Os principais módulos podem ser validados individualmente:

```powershell
python -m scripts.test_loader
python -m scripts.test_preprocessing
python -m scripts.test_eda
python -m scripts.test_feature_engineering
python -m scripts.test_similarity
python -m scripts.test_document_router
python -m scripts.test_document_loader
python -m scripts.test_chunker
python -m scripts.test_embeddings
python -m scripts.test_vector_store
python -m scripts.test_retriever
python -m scripts.test_generator
python -m scripts.test_prescriptive_service
python -m scripts.test_factory
python -m scripts.test_analytics_service
```

---

## Limitações atuais

- A qualidade da resposta depende da documentação disponível.
- O modelo local pode interpretar incorretamente trechos técnicos.
- O Vector Store ainda funciona em memória.
- O histórico do dashboard permanece apenas durante a sessão.
- A aplicação não possui autenticação.
- A telemetria ainda não é recebida em tempo real.
- Toda recomendação deve ser validada por um profissional.

---

## Roadmap

- [x] Processamento do dataset
- [x] Normalização das condições
- [x] Análise exploratória
- [x] Feature Engineering
- [x] Busca por similaridade
- [x] Pipeline RAG
- [x] Embeddings
- [x] Vector Store
- [x] Ollama e Qwen
- [x] FastAPI
- [x] Swagger
- [x] Streamlit
- [x] Analytics industrial
- [x] Fontes rastreáveis
- [ ] Persistência do Vector Store
- [ ] Upload de documentos
- [ ] Banco de dados
- [ ] Autenticação
- [ ] Relatórios em PDF
- [ ] Reranking
- [ ] Integração com n8n
- [ ] Integração com FactoryPulse
- [ ] Telemetria em tempo real
- [ ] Deploy

---

## Integração futura com FactoryPulse

O FactoryPulse pode funcionar como a camada de monitoramento em tempo real, enquanto o FactoryMind AI atua como a camada de inteligência prescritiva.

```text
Sensores
    ↓
FactoryPulse
    ↓
Telemetria e alertas
    ↓
FactoryMind AI
    ↓
Busca histórica
    ↓
Documentação técnica
    ↓
Recomendação prescritiva
```

---

## Autor

**Alyson Ribeiro Cabreira**

[![GitHub](https://img.shields.io/badge/GitHub-arcspots-181717?logo=github&logoColor=white)](https://github.com/arcspots)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Alyson_Ribeiro-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alyson-ribeiro-771578273/)

---

## Aviso

O FactoryMind AI é uma ferramenta de apoio à decisão.

As respostas geradas não substituem:

- inspeção profissional;
- procedimentos oficiais;
- normas internas;
- responsabilidade técnica;
- validação de segurança.

Toda intervenção em equipamentos reais deve ser executada e validada por profissionais qualificados.

---

<div align="center">

### FactoryMind AI

**Dados industriais transformados em conhecimento técnico acionável.**

</div>
