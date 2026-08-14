# Churn MLOps

Plataforma de MLOps end-to-end para predição de churn de clientes (dataset Telco Customer Churn), cobrindo o ciclo completo: **Dados → Treino → Avaliação → Quality Gate → Model Registry → API de Inferência → Observabilidade**.

## Arquitetura

```mermaid
flowchart TD
    A[data/raw/telco_churn.csv] --> B[preprocessing.py<br/>limpeza + split]
    B --> C[train.py<br/>RandomForestClassifier]
    C --> D[evaluate.py<br/>accuracy, F1, precision, recall]
    D --> E{Quality Gate<br/>accuracy >= threshold<br/>F1 >= threshold}
    D --> T[tracker.py<br/>experiments/experiments.json]
    E -- Reprovado --> T
    E -- Aprovado --> R[registry.py<br/>models/vN + models/latest]
    R --> T

    R --> P[predict.py<br/>modelo em memória]
    P --> API[FastAPI<br/>main.py]
    API --> EP1[/predict/]
    API --> EP2[/health/]
    API --> EP3[/model/]
    API --> EP4[/metrics/]
    API --> EP5[/train/]
    API --> DOC[Swagger / OpenAPI]

    EP5 -.dispara.-> B
    EP5 -.reload_model após aprovar.-> P

    EP4 --> PROM[Prometheus<br/>scrape /metrics]
    PROM --> GRAF[Grafana<br/>dashboard]

    subgraph Docker Compose
        API
        PROM
        GRAF
    end
```

**Fluxo de execução:**
1. O **pipeline de treinamento** (`pipelines/pipeline.py`) carrega o dataset, pré-processa, treina um `RandomForestClassifier` dentro de um `sklearn.Pipeline`, avalia no conjunto de teste, e aplica o **Quality Gate**. Pode ser executado de duas formas: localmente (`python3 -m pipelines.pipeline`) ou via `POST /train` na própria API (ver "Treinando um novo modelo").
2. Todo experimento é registrado em `experiments/experiments.json`, aprovado ou não.
3. Se aprovado, uma nova versão é salva em `models/vN/` (modelo + métricas + metadados) e promovida para `models/latest/`.
4. A **API FastAPI** carrega `models/latest/` em memória ao iniciar e serve `/predict`, `/health`, `/model`, `/metrics` e `/train`.
5. Quando `/train` gera uma versão aprovada, a API recarrega o modelo em memória automaticamente (`reload_model()`) — sem reiniciar o container.
6. O **Prometheus** faz scrape de `/metrics` a cada 5s; o **Grafana** consome o Prometheus como fonte de dados e exibe o dashboard operacional.
7. **API + Prometheus + Grafana** sobem juntos via `docker compose up --build`. `models/` e `experiments/` são montados como volumes, então qualquer treino (local ou via `/train`) persiste no host, independente do ciclo de vida dos containers.

## Requisitos

- Docker e Docker Compose (para rodar a API + monitoramento)
- Python 3.12 (para rodar o pipeline de treinamento localmente)

## Instalação e execução

```bash
git clone <url-do-repositorio>
cd churn-mlops
cp .env.example .env
docker compose up --build
```

Isso sobe 3 serviços:

| Serviço | URL | Descrição |
|---|---|---|
| API | http://localhost:8000/docs | Swagger/OpenAPI — teste `/predict` direto no navegador |
| Prometheus | http://localhost:9090 | Métricas cruas, targets, queries PromQL |
| Grafana | http://localhost:3000 | Dashboard operacional (login `admin`/`admin`) |

O modelo (`models/latest/`), gerado por um treino anterior, já está versionado no repositório — a API sobe pronta para inferência sem precisar treinar nada primeiro.

## Configuração (`.env`)

| Variável | Padrão | Descrição |
|---|---|---|
| `MODELS_DIR` | `models` | Diretório raiz do Model Registry |
| `ACCURACY_THRESHOLD` | `0.72` | Accuracy mínima para o Quality Gate aprovar um modelo |
| `F1_THRESHOLD` | `0.58` | F1-score mínimo para o Quality Gate aprovar um modelo |

Os thresholds foram calibrados comparando `RandomForestClassifier` e `LogisticRegression` no dataset real (accuracy ~0.75 / F1 ~0.62) — não são valores arbitrários. Ver `docs/relatorio_tecnico.md` para a análise completa.

## Treinando um novo modelo

Existem duas formas equivalentes de disparar o pipeline — ambas fazem exatamente o mesmo fluxo (carregar dados → pré-processar → treinar → avaliar → Quality Gate → registrar):

**Opção A — via API (recomendado com Docker Compose rodando):**

```bash
curl -X POST http://localhost:8000/train
```

Se aprovado, a API **recarrega o modelo em memória automaticamente** (`reload_model()`) — a nova versão já passa a ser servida por `/predict` na chamada seguinte, sem precisar reiniciar ou rebuildar nenhum container. `models/` e `experiments/` são volumes montados no `docker-compose.yml`, então a nova versão fica persistida no seu disco (`models/vN/`), não só dentro do container.

**Opção B — localmente, fora do Docker:**

```bash
python3 -m venv venv
source venv/bin/activate   # ou: venv\Scripts\activate no Windows
pip install -r requirements.txt

python3 -m pipelines.pipeline
```

Nesse caso, se a API já estiver rodando via Docker Compose, ela **não** percebe a nova versão sozinha (só o `/train` faz o hot-reload automático) — rebuilde/reinicie pra ela carregar:

```bash
docker compose up -d --build api
```

**O que acontece em ambos os casos:**
1. Carrega `data/raw/telco_churn.csv`, limpa e divide em treino/teste (80/20, estratificado).
2. Treina o `RandomForestClassifier`.
3. Avalia e aplica o Quality Gate (`ACCURACY_THRESHOLD`/`F1_THRESHOLD` do `.env`).
4. Registra o experimento em `experiments/experiments.json` — **sempre**, aprovado ou não, já com a versão do modelo vinculada quando aprovado.
5. Se aprovado: cria `models/vN/` (nova versão) e promove para `models/latest/`.

## Experiment Tracking

Cada execução do pipeline fica registrada em `experiments/experiments.json`:

```json
{
  "experiment_id": 3,
  "timestamp": "2026-08-12T16:25:08.819318",
  "algorithm": "random_forest",
  "hyperparameters": {"n_estimators": 200, "max_depth": 10},
  "metrics": {"accuracy": 0.7537, "f1_score": 0.6199, "...": "..."},
  "training_seconds": 1.1,
  "model_version": "v3",
  "status": "Aprovado"
}
```

`model_version` fica `null` quando o experimento é reprovado — ele nunca gera uma versão no Model Registry. Quando aprovado, `model_version` já reflete a versão real assim que o experimento é registrado (a rastreabilidade funciona nos dois sentidos: `experiments.json` → versão, e `models/vN/metadata.json` → `experiment_id` de origem).

## Model Registry e versionamento

```
models/
├── v1/
│   ├── model.pkl        # sklearn.Pipeline treinado (pré-processamento + modelo)
│   ├── metadata.json     # algoritmo, hiperparâmetros, experiment_id, timestamp
│   └── metrics.json       # accuracy, f1, precision, recall, confusion matrix
├── v2/
├── v3/
└── latest/                # cópia exata da versão aprovada mais recente
```

A versão é atribuída automaticamente (`v{N}`, incrementando a partir da última existente). `models/latest/` é sempre uma cópia física (não um symlink — mais portável entre SOs e containers) da versão aprovada mais recente, e é o que a API e o script de empacotamento de artifact usam.

## Uso da API

Documentação interativa completa em `http://localhost:8000/docs`.

| Endpoint | Método | Descrição |
|---|---|---|
| `/predict` | POST | Recebe os dados de um cliente, retorna predição de churn + probabilidade |
| `/health` | GET | Confirma que a API está no ar e o modelo carregado |
| `/model` | GET | Metadados do modelo em produção (versão, algoritmo, hiperparâmetros, experimento de origem) |
| `/metrics` | GET | Métricas no formato Prometheus (uso interno do Prometheus, não pensado para consumo humano) |
| `/train` | POST | Dispara o pipeline de treinamento; se aprovado, recarrega o modelo em memória automaticamente |

Exemplo de chamada:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

## Teste de carga

Com a API no ar (local ou via Docker Compose):

```bash
python3 scripts/load_test.py
```

Envia 200 requisições ao `/predict` e reporta tempo médio, P95, máximo e quantidade de erros.

## Artifact no padrão OCI Model Catalog

```bash
python3 -m src.models.package_artifact
```

Gera `model_artifact.zip` a partir de `models/latest/`, contendo `score.py`, `runtime.yaml`, `model.pkl` e `requirements.txt` — no formato que a OCI Model Catalog espera para deploy.

## Estrutura do projeto

```
churn-mlops/
├── data/raw/                    # dataset original (versionado)
├── src/
│   ├── data/preprocessing.py    # limpeza e split
│   ├── models/                  # model.py, train.py, evaluate.py, registry.py, package_artifact.py
│   ├── api/                     # schemas.py, predict.py, main.py (FastAPI)
│   ├── monitoring/metrics.py    # métricas Prometheus
│   └── experiments/tracker.py   # Experiment Tracking
├── models/                      # Model Registry versionado (v1, v2, ..., latest)
├── experiments/experiments.json # log de experimentos
├── pipelines/pipeline.py        # orquestrador: dados → treino → avaliação → registro
├── scripts/load_test.py         # teste de carga
├── monitoring/                  # prometheus.yml, provisioning e dashboard do Grafana
├── docker/Dockerfile
├── docker-compose.yml
├── docs/relatorio_tecnico.md
├── .env.example
└── requirements.txt
```
