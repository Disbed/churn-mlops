import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.monitoring.metrics import REQUEST_COUNT, REQUEST_LATENCY
from src.api.predict import predict_churn, reload_model, get_model_metadata, get_model_version
from src.api.schemas import CustomerFeatures, PredictionResponse
from pipelines.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Churn Prediction API",
    description="API de Inferência para predição de churn de clientes",
    version="1.0.0",
)

@app.post("/predict", 
          response_model=PredictionResponse,
          description="Recebe um corpo e faz a predição"
          )
def predict(features: CustomerFeatures):
    logger.info("Requisição de predição recebida")
    try:
        result = predict_churn(features)
    except Exception:
        logger.exception("Erro ao gerar Predição")
        raise HTTPException(status_code=500, detail="Erro interno ao processar a predição")
    logger.info(f"Predição: {result['churn_prediction']} (probabilidade={result['churn_probability']})")
    return result

@app.get("/health",
         description="Retorna o Status da Aplicação, Algoritmo que foi treinado e Versão do Modelo")
def health():
    return{
        "status": "ok",
        "model_loaded": get_model_version() is not None,
        "model_version": get_model_version(),
    }


@app.post("/train",
          description="Executa o pipeline de Treino do modelo")
def train():
    logger.info("Treinamento solicitado via API")
    try:
        result = run_pipeline()
    except Exception:
        logger.exception("Erro ao treinar o modelo")
        raise HTTPException(status_code=500, detail="Erro interno ao treinar o modelo")

    if result["status"] == "Aprovado":
        reload_model()
        logger.info(f"Modelo recarregado em memória: {result['model_version']}")

    return result

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time

    endpoint = request.url.path
    REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=response.status_code).inc()
    REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(duration)

    return response

@app.get("/metrics",
         description="Retorna as métricas do modelo que o Prometheus trás")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/model",
         description="Retorna os dados do modelo")
def model_info():
    return get_model_metadata()