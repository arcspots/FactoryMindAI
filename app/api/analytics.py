from __future__ import annotations

from fastapi import APIRouter
from fastapi import Request

from app.application.analytics_service import (
    AnalyticsService,
)

router = APIRouter(
    prefix="/analytics",
    tags=["Industrial Analytics"],
)


analytics = AnalyticsService()


@router.get(
    "/dashboard",
    summary="Dashboard Analítico",
)
def dashboard():

    """
    Retorna todas as métricas
    utilizadas pelo Dashboard.
    """

    return analytics.complete_dashboard()


@router.get(
    "/overview",
    summary="Resumo Geral",
)
def overview():

    return analytics.overview()


@router.get(
    "/faults",
    summary="Distribuição das Falhas",
)
def faults():

    return analytics.fault_distribution()


@router.get(
    "/states",
    summary="Estados Operacionais",
)
def states():

    return analytics.operational_distribution()


@router.get(
    "/timeline",
    summary="Linha do Tempo",
)
def timeline():

    return analytics.events_over_time()


@router.get(
    "/recent",
    summary="Últimos Eventos",
)
def recent():

    return analytics.recent_events()