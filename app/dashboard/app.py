from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# ==========================================================
# CONFIGURAÇÃO
# ==========================================================

API_BASE_URL = os.getenv(
    "FACTORYMIND_API_URL",
    "http://127.0.0.1:8000",
)

REQUEST_TIMEOUT_SECONDS = 300


st.set_page_config(
    page_title="FactoryMind AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# ESTILO VISUAL
# ==========================================================

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(
                    circle at top right,
                    rgba(30, 64, 175, 0.12),
                    transparent 28%
                ),
                #07111f;
        }

        [data-testid="stSidebar"] {
            background: #0b1728;
            border-right: 1px solid #1e3550;
        }

        .factory-header {
            padding: 22px 26px;
            border: 1px solid #1e3550;
            border-radius: 18px;
            background:
                linear-gradient(
                    135deg,
                    rgba(15, 35, 59, 0.96),
                    rgba(10, 25, 44, 0.96)
                );
            margin-bottom: 24px;
        }

        .factory-header h1 {
            margin: 0;
            font-size: 34px;
        }

        .factory-header p {
            margin: 7px 0 0 0;
            color: #9fb3c8;
            font-size: 16px;
        }

        .status-online {
            color: #4ade80;
            font-weight: 700;
        }

        .status-offline {
            color: #fb7185;
            font-weight: 700;
        }

        .answer-box {
            padding: 22px;
            border-radius: 16px;
            border: 1px solid #294665;
            background: #0d1d30;
            line-height: 1.65;
            margin-top: 12px;
        }

        .fallback-box {
            padding: 20px;
            border-radius: 16px;
            border: 1px solid #7f1d1d;
            background: rgba(127, 29, 29, 0.18);
            line-height: 1.6;
        }

        .source-card {
            padding: 14px 16px;
            border-radius: 12px;
            border: 1px solid #243d59;
            background: #0c1a2b;
            margin-bottom: 10px;
        }

        div[data-testid="stMetric"] {
            background: #0c1a2b;
            border: 1px solid #243d59;
            padding: 14px;
            border-radius: 14px;
        }

        div[data-testid="stForm"] {
            border: 1px solid #243d59;
            border-radius: 16px;
            padding: 20px;
            background: rgba(10, 26, 44, 0.72);
        }

        .small-muted {
            color: #8296aa;
            font-size: 13px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# COMUNICAÇÃO COM A API
# ==========================================================

def api_get(
    path: str,
) -> dict[str, Any] | list[Any]:
    """
    Executa uma requisição GET na API.
    """

    response = requests.get(
        f"{API_BASE_URL}{path}",
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    return response.json()


def api_post(
    path: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Executa uma requisição POST na API.
    """

    response = requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    if response.status_code >= 400:
        try:
            error_payload = response.json()
            detail = error_payload.get(
                "detail",
                response.text,
            )
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"Erro HTTP {response.status_code}: {detail}"
        )

    return response.json()


def check_api_health() -> dict[str, Any] | None:
    """
    Verifica se a API está disponível.
    """

    try:
        result = api_get("/health")

        if isinstance(result, dict):
            return result

        return None

    except (
        requests.RequestException,
        RuntimeError,
    ):
        return None


def load_statistics() -> dict[str, Any] | None:
    """
    Carrega as estatísticas da aplicação.
    """

    try:
        result = api_get(
            "/dashboard/statistics"
        )

        if isinstance(result, dict):
            return result

        return None

    except requests.RequestException:
        return None


def load_supported_faults() -> list[str]:
    """
    Recupera as falhas que possuem documentação.
    """

    try:
        result = api_get(
            "/documents/supported-faults"
        )

        if isinstance(result, list):
            return [
                str(item)
                for item in result
            ]

        return []

    except requests.RequestException:
        return []


def load_documents() -> dict[str, Any] | None:
    """
    Recupera o catálogo documental.
    """

    try:
        result = api_get("/documents")

        if isinstance(result, dict):
            return result

        return None

    except requests.RequestException:
        return None


def load_analytics() -> dict[str, Any] | None:
    """
    Recupera os indicadores históricos
    utilizados pelo dashboard industrial.
    """

    try:
        result = api_get(
            "/analytics/dashboard"
        )

        if isinstance(result, dict):
            return result

        return None

    except requests.RequestException:
        return None


# ==========================================================
# ESTADO DA SESSÃO
# ==========================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "last_response" not in st.session_state:
    st.session_state.last_response = None


# ==========================================================
# CABEÇALHO
# ==========================================================

st.markdown(
    """
    <div class="factory-header">
        <h1>FactoryMind AI</h1>
        <p>
            Plataforma inteligente de manutenção preditiva
            e prescritiva baseada em dados industriais,
            busca por similaridade e RAG.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# SIDEBAR
# ==========================================================

health = check_api_health()

with st.sidebar:
    st.title("FactoryMind AI")

    st.caption(
        "Sistema de apoio à decisão para manutenção industrial."
    )

    st.divider()

    st.subheader("Estado da aplicação")

    if health:
        st.markdown(
            '<span class="status-online">'
            "● API conectada"
            "</span>",
            unsafe_allow_html=True,
        )

        st.write(
            f"Serviço: {health.get('service', '-')}"
        )

        st.write(
            f"Versão: {health.get('version', '-')}"
        )

        st.write(
            "Aplicação pronta: "
            f"{health.get('application_ready', False)}"
        )

    else:
        st.markdown(
            '<span class="status-offline">'
            "● API indisponível"
            "</span>",
            unsafe_allow_html=True,
        )

        st.warning(
            "Inicie a FastAPI antes de realizar consultas."
        )

    st.divider()

    page = st.radio(
        "Navegação",
        options=[
            "Consulta prescritiva",
            "Analytics industrial",
            "Visão geral",
            "Documentos",
            "Histórico",
            "Arquitetura",
        ],
    )

    st.divider()

    st.caption(
        f"API: {API_BASE_URL}"
    )


# ==========================================================
# PÁGINA: CONSULTA PRESCRITIVA
# ==========================================================

if page == "Consulta prescritiva":
    st.subheader("Consulta técnica")

    st.write(
        "Selecione uma condição documentada e faça "
        "uma pergunta para o FactoryMind AI."
    )

    supported_faults = load_supported_faults()

    default_faults = [
        "desalinhamento",
        "rolamento_inner",
        "rolamento_outer",
        "rolamento_ball",
        "rolamento_combination",
        "desbalanceamento",
        "correia",
        "polia",
        "eccentric_rotor",
        "cocked_rotor",
        "ventoinha",
        "falta_fase",
    ]

    available_faults = (
        supported_faults
        if supported_faults
        else default_faults
    )

    with st.form(
        "prescriptive_form",
        clear_on_submit=False,
    ):
        left_column, right_column = st.columns(
            [1, 2]
        )

        with left_column:
            fault = st.selectbox(
                "Falha ou condição",
                options=available_faults,
                index=(
                    available_faults.index(
                        "desalinhamento"
                    )
                    if "desalinhamento"
                    in available_faults
                    else 0
                ),
            )

            top_k = st.slider(
                "Quantidade de contextos",
                min_value=1,
                max_value=10,
                value=5,
            )

            minimum_score = st.slider(
                "Similaridade mínima",
                min_value=0.0,
                max_value=1.0,
                value=0.20,
                step=0.05,
            )

        with right_column:
            question = st.text_area(
                "Pergunta técnica",
                value=(
                    "Quais inspeções, cuidados de segurança "
                    "e ações corretivas devem ser realizados?"
                ),
                height=160,
            )

        submitted = st.form_submit_button(
            "Executar análise",
            use_container_width=True,
            type="primary",
        )

    if submitted:
        if not health:
            st.error(
                "A API não está disponível. "
                "Inicie a FastAPI e tente novamente."
            )

        elif not question.strip():
            st.warning(
                "Digite uma pergunta técnica."
            )

        else:
            payload = {
                "fault": fault,
                "question": question.strip(),
                "top_k": top_k,
                "minimum_score": minimum_score,
            }

            try:
                with st.spinner(
                    "Consultando documentos e "
                    "executando o pipeline RAG..."
                ):
                    result = api_post(
                        "/chat/analyze",
                        payload,
                    )

                st.session_state.last_response = result

                st.session_state.analysis_history.append(
                    {
                        "fault": result.get(
                            "fault"
                        ),
                        "question": result.get(
                            "question"
                        ),
                        "has_documentation": result.get(
                            "has_documentation"
                        ),
                        "answer_generated": result.get(
                            "answer_generated"
                        ),
                        "provider": result.get(
                            "provider"
                        ),
                        "model": result.get(
                            "model"
                        ),
                        "contexts": result.get(
                            "contexts_retrieved"
                        ),
                    }
                )

                st.success(
                    "Análise concluída."
                )

            except (
                requests.RequestException,
                RuntimeError,
            ) as error:
                st.error(
                    f"Não foi possível executar a análise: {error}"
                )

    result = st.session_state.last_response

    if result:
        st.divider()

        st.subheader("Resultado da análise")

        metric_columns = st.columns(4)

        metric_columns[0].metric(
            "Documentação",
            (
                "Disponível"
                if result.get("has_documentation")
                else "Indisponível"
            ),
        )

        metric_columns[1].metric(
            "Contextos",
            result.get(
                "contexts_retrieved",
                0,
            ),
        )

        metric_columns[2].metric(
            "Provider",
            result.get(
                "provider",
                "-",
            ),
        )

        metric_columns[3].metric(
            "Modelo",
            result.get(
                "model",
                "-",
            ),
        )

        answer = result.get(
            "answer",
            "Nenhuma resposta disponível.",
        )

        if result.get("has_documentation"):
            st.markdown(
                '<div class="answer-box">'
                f"{answer.replace(chr(10), '<br>')}"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="fallback-box">'
                f"{answer.replace(chr(10), '<br>')}"
                "</div>",
                unsafe_allow_html=True,
            )

        sources = result.get(
            "sources",
            [],
        )

        if sources:
            st.subheader("Fontes recuperadas")

            source_rows = [
                {
                    "Documento": source.get(
                        "document_title"
                    ),
                    "Página": source.get(
                        "page"
                    ),
                    "Chunk": source.get(
                        "chunk"
                    ),
                    "Similaridade": source.get(
                        "similarity"
                    ),
                }
                for source in sources
            ]

            source_dataframe = pd.DataFrame(
                source_rows
            )

            st.dataframe(
                source_dataframe,
                use_container_width=True,
                hide_index=True,
            )


# ==========================================================
# PÁGINA: ANALYTICS INDUSTRIAL
# ==========================================================

elif page == "Analytics industrial":
    st.subheader("Analytics industrial")

    st.write(
        "Visão analítica dos eventos históricos "
        "processados a partir do arquivo banner.csv."
    )

    analytics = load_analytics()

    if analytics:
        overview = analytics.get(
            "overview",
            {},
        )

        first_metrics = st.columns(4)

        first_metrics[0].metric(
            "Eventos analisados",
            f"{overview.get('total_records', 0):,}".replace(
                ",",
                ".",
            ),
        )

        first_metrics[1].metric(
            "Registros de falha",
            f"{overview.get('fault_records', 0):,}".replace(
                ",",
                ".",
            ),
        )

        first_metrics[2].metric(
            "Estados operacionais",
            f"{overview.get('operational_records', 0):,}".replace(
                ",",
                ".",
            ),
        )

        first_metrics[3].metric(
            "Tipos de falha",
            overview.get(
                "fault_types",
                0,
            ),
        )

        second_metrics = st.columns(4)

        rpm_data = overview.get(
            "rpm",
            {},
        )

        temperature_data = overview.get(
            "temperature",
            {},
        )

        second_metrics[0].metric(
            "RPM médio",
            f"{rpm_data.get('mean', 0):,.2f}".replace(
                ",",
                "X",
            ).replace(
                ".",
                ",",
            ).replace(
                "X",
                ".",
            ),
        )

        second_metrics[1].metric(
            "Temperatura média",
            (
                f"{temperature_data.get('mean_c', 0):.2f} °C"
                .replace(
                    ".",
                    ",",
                )
            ),
        )

        second_metrics[2].metric(
            "Rótulos normalizados",
            overview.get(
                "normalized_labels",
                0,
            ),
        )

        second_metrics[3].metric(
            "Não mapeados",
            overview.get(
                "unmapped_records",
                0,
            ),
        )

        st.caption(
            "Período analisado: "
            f"{overview.get('start_date', '-')} até "
            f"{overview.get('end_date', '-')}"
        )

        st.divider()

        category_distribution = pd.DataFrame(
            analytics.get(
                "category_distribution",
                [],
            )
        )

        fault_distribution = pd.DataFrame(
            analytics.get(
                "fault_distribution",
                [],
            )
        )

        left_chart, right_chart = st.columns(2)

        with left_chart:
            st.subheader(
                "Falhas x estados operacionais"
            )

            if not category_distribution.empty:
                category_labels = {
                    "falha": "Falhas",
                    "estado_operacional": (
                        "Estados operacionais"
                    ),
                    "nao_mapeado": "Não mapeados",
                }

                category_distribution[
                    "category_label"
                ] = (
                    category_distribution[
                        "category"
                    ]
                    .map(category_labels)
                    .fillna(
                        category_distribution[
                            "category"
                        ]
                    )
                )

                category_figure = px.pie(
                    category_distribution,
                    names="category_label",
                    values="count",
                    hole=0.55,
                )

                category_figure.update_layout(
                    margin=dict(
                        l=10,
                        r=10,
                        t=30,
                        b=10,
                    ),
                    legend_title_text="Categoria",
                )

                st.plotly_chart(
                    category_figure,
                    use_container_width=True,
                )
            else:
                st.info(
                    "Não existem dados de categorias."
                )

        with right_chart:
            st.subheader(
                "Distribuição das falhas"
            )

            if not fault_distribution.empty:
                top_faults = (
                    fault_distribution
                    .sort_values(
                        by="count",
                        ascending=True,
                    )
                )

                fault_figure = px.bar(
                    top_faults,
                    x="count",
                    y="fault_normalized",
                    orientation="h",
                    labels={
                        "count": "Eventos",
                        "fault_normalized": "Falha",
                    },
                    hover_data=[
                        "percentage",
                    ],
                )

                fault_figure.update_layout(
                    margin=dict(
                        l=10,
                        r=10,
                        t=30,
                        b=10,
                    ),
                    yaxis_title="",
                )

                st.plotly_chart(
                    fault_figure,
                    use_container_width=True,
                )
            else:
                st.info(
                    "Não existem dados de falhas."
                )

        st.divider()

        st.subheader(
            "Eventos ao longo do tempo"
        )

        timeline_dataframe = pd.DataFrame(
            analytics.get(
                "events_over_time",
                [],
            )
        )

        if not timeline_dataframe.empty:
            timeline_dataframe[
                "period"
            ] = pd.to_datetime(
                timeline_dataframe[
                    "period"
                ],
                errors="coerce",
            )

            timeline_labels = {
                "falha": "Falhas",
                "estado_operacional": (
                    "Estados operacionais"
                ),
                "nao_mapeado": "Não mapeados",
            }

            timeline_dataframe[
                "category_label"
            ] = (
                timeline_dataframe[
                    "fault_category"
                ]
                .map(timeline_labels)
                .fillna(
                    timeline_dataframe[
                        "fault_category"
                    ]
                )
            )

            timeline_figure = px.line(
                timeline_dataframe,
                x="period",
                y="count",
                color="category_label",
                markers=True,
                labels={
                    "period": "Data",
                    "count": "Eventos",
                    "category_label": "Categoria",
                },
            )

            timeline_figure.update_layout(
                margin=dict(
                    l=10,
                    r=10,
                    t=30,
                    b=10,
                ),
                legend_title_text="Categoria",
            )

            st.plotly_chart(
                timeline_figure,
                use_container_width=True,
            )
        else:
            st.info(
                "Não existem eventos para a linha do tempo."
            )

        st.divider()

        metrics_dataframe = pd.DataFrame(
            analytics.get(
                "metrics_by_fault",
                [],
            )
        )

        rpm_column, temperature_column = (
            st.columns(2)
        )

        if not metrics_dataframe.empty:
            faults_metrics = (
                metrics_dataframe[
                    metrics_dataframe[
                        "fault_category"
                    ] == "falha"
                ]
                .copy()
            )

            with rpm_column:
                st.subheader(
                    "RPM médio por falha"
                )

                rpm_figure = px.bar(
                    faults_metrics.sort_values(
                        by="average_rpm",
                        ascending=True,
                    ),
                    x="average_rpm",
                    y="fault_normalized",
                    orientation="h",
                    labels={
                        "average_rpm": "RPM médio",
                        "fault_normalized": "Falha",
                    },
                    hover_data=[
                        "records",
                    ],
                )

                rpm_figure.update_layout(
                    margin=dict(
                        l=10,
                        r=10,
                        t=30,
                        b=10,
                    ),
                    yaxis_title="",
                )

                st.plotly_chart(
                    rpm_figure,
                    use_container_width=True,
                )

            with temperature_column:
                st.subheader(
                    "Temperatura média por falha"
                )

                temperature_figure = px.bar(
                    faults_metrics.sort_values(
                        by="average_temperature_c",
                        ascending=True,
                    ),
                    x="average_temperature_c",
                    y="fault_normalized",
                    orientation="h",
                    labels={
                        "average_temperature_c": (
                            "Temperatura média (°C)"
                        ),
                        "fault_normalized": "Falha",
                    },
                    hover_data=[
                        "records",
                    ],
                )

                temperature_figure.update_layout(
                    margin=dict(
                        l=10,
                        r=10,
                        t=30,
                        b=10,
                    ),
                    yaxis_title="",
                )

                st.plotly_chart(
                    temperature_figure,
                    use_container_width=True,
                )
        else:
            with rpm_column:
                st.info(
                    "Não existem métricas de RPM."
                )

            with temperature_column:
                st.info(
                    "Não existem métricas de temperatura."
                )

        st.divider()

        st.subheader(
            "Eventos mais recentes"
        )

        recent_events_dataframe = pd.DataFrame(
            analytics.get(
                "recent_events",
                [],
            )
        )

        if not recent_events_dataframe.empty:
            recent_events_dataframe = (
                recent_events_dataframe.rename(
                    columns={
                        "id": "ID",
                        "created_at": "Data",
                        "fault_original": (
                            "Rótulo original"
                        ),
                        "fault_normalized": (
                            "Condição normalizada"
                        ),
                        "fault_category": (
                            "Categoria"
                        ),
                        "rpm": "RPM",
                        "temperature_c": (
                            "Temperatura (°C)"
                        ),
                    }
                )
            )

            st.dataframe(
                recent_events_dataframe,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "Não existem eventos recentes."
            )

    else:
        st.error(
            "Não foi possível carregar os dados "
            "do endpoint /analytics/dashboard."
        )


# ==========================================================
# PÁGINA: VISÃO GERAL
# ==========================================================

elif page == "Visão geral":
    st.subheader("Visão geral da aplicação")

    statistics = load_statistics()

    if statistics:
        metric_columns = st.columns(4)

        metric_columns[0].metric(
            "Documentos",
            statistics.get(
                "total_documents",
                0,
            ),
        )

        metric_columns[1].metric(
            "Chunks",
            statistics.get(
                "total_chunks",
                0,
            ),
        )

        metric_columns[2].metric(
            "Vetores",
            statistics.get(
                "total_vectors",
                0,
            ),
        )

        metric_columns[3].metric(
            "Dimensão vetorial",
            statistics.get(
                "vector_dimension",
                0,
            ),
        )

        st.divider()

        left_column, right_column = st.columns(
            2
        )

        with left_column:
            st.subheader(
                "Falhas indexadas"
            )

            indexed_faults = statistics.get(
                "indexed_faults",
                [],
            )

            fault_dataframe = pd.DataFrame(
                {
                    "Falha": indexed_faults
                }
            )

            st.dataframe(
                fault_dataframe,
                use_container_width=True,
                hide_index=True,
            )

        with right_column:
            st.subheader(
                "Configuração da LLM"
            )

            st.write(
                "Provider:",
                statistics.get(
                    "llm_provider",
                    "-",
                ),
            )

            st.write(
                "Modelo:",
                statistics.get(
                    "llm_model",
                    "-",
                ),
            )

            st.write(
                "Documentos indexados:",
                statistics.get(
                    "document_ids",
                    [],
                ),
            )

    else:
        st.error(
            "Não foi possível carregar "
            "as estatísticas da API."
        )


# ==========================================================
# PÁGINA: DOCUMENTOS
# ==========================================================

elif page == "Documentos":
    st.subheader("Base documental")

    document_catalog = load_documents()

    if document_catalog:
        st.metric(
            "Documentos cadastrados",
            document_catalog.get(
                "total_documents",
                0,
            ),
        )

        documents = document_catalog.get(
            "documents",
            [],
        )

        for document in documents:
            with st.expander(
                document.get(
                    "title",
                    "Documento técnico",
                )
            ):
                st.write(
                    "ID:",
                    document.get(
                        "document_id",
                        "-",
                    ),
                )

                st.write(
                    "Arquivo:",
                    document.get(
                        "filename",
                        "-",
                    ),
                )

                st.write(
                    "Descrição:",
                    document.get(
                        "description",
                        "-",
                    ),
                )

                st.write(
                    "Falhas suportadas:",
                    ", ".join(
                        document.get(
                            "supported_faults",
                            [],
                        )
                    ),
                )

                exists = document.get(
                    "exists",
                    False,
                )

                if exists:
                    st.success(
                        "Arquivo encontrado."
                    )
                else:
                    st.error(
                        "Arquivo não encontrado."
                    )

    else:
        st.error(
            "Não foi possível carregar "
            "a base documental."
        )


# ==========================================================
# PÁGINA: HISTÓRICO
# ==========================================================

elif page == "Histórico":
    st.subheader("Histórico da sessão")

    history = (
        st.session_state
        .analysis_history
    )

    if not history:
        st.info(
            "Nenhuma consulta foi executada "
            "nesta sessão."
        )

    else:
        history_dataframe = pd.DataFrame(
            history
        )

        history_dataframe = (
            history_dataframe.rename(
                columns={
                    "fault": "Falha",
                    "question": "Pergunta",
                    "has_documentation": (
                        "Possui documentação"
                    ),
                    "answer_generated": (
                        "Resposta gerada"
                    ),
                    "provider": "Provider",
                    "model": "Modelo",
                    "contexts": "Contextos",
                }
            )
        )

        st.dataframe(
            history_dataframe,
            use_container_width=True,
            hide_index=True,
        )

        if st.button(
            "Limpar histórico",
            type="secondary",
        ):
            st.session_state.analysis_history = []
            st.session_state.last_response = None
            st.rerun()


# ==========================================================
# PÁGINA: ARQUITETURA
# ==========================================================

elif page == "Arquitetura":
    st.subheader("Arquitetura da solução")

    st.code(
        """
Sensores industriais / CSV
            │
            ▼
    Pré-processamento
            │
            ▼
    Feature Engineering
            │
            ▼
    Similarity Engine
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
       LLM Service
            │
            ▼
Prescriptive Service
            │
            ▼
         FastAPI
            │
            ▼
        Streamlit
        """.strip(),
        language="text",
    )

    st.subheader("Responsabilidade das camadas")

    architecture_rows = [
        {
            "Camada": "Preprocessing",
            "Responsabilidade": (
                "Limpar e padronizar os dados."
            ),
        },
        {
            "Camada": "Similarity Engine",
            "Responsabilidade": (
                "Encontrar eventos históricos semelhantes."
            ),
        },
        {
            "Camada": "Document Router",
            "Responsabilidade": (
                "Selecionar documentos pela condição."
            ),
        },
        {
            "Camada": "Chunker",
            "Responsabilidade": (
                "Dividir documentos em trechos menores."
            ),
        },
        {
            "Camada": "Embeddings",
            "Responsabilidade": (
                "Representar textos numericamente."
            ),
        },
        {
            "Camada": "Vector Store",
            "Responsabilidade": (
                "Armazenar e pesquisar os vetores."
            ),
        },
        {
            "Camada": "Retriever",
            "Responsabilidade": (
                "Recuperar contextos relevantes."
            ),
        },
        {
            "Camada": "Prompt Generator",
            "Responsabilidade": (
                "Montar instruções para a LLM."
            ),
        },
        {
            "Camada": "LLM Service",
            "Responsabilidade": (
                "Gerar ou encaminhar a resposta."
            ),
        },
        {
            "Camada": "FastAPI",
            "Responsabilidade": (
                "Expor os recursos via API REST."
            ),
        },
        {
            "Camada": "Streamlit",
            "Responsabilidade": (
                "Apresentar a interface ao usuário."
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(
            architecture_rows
        ),
        use_container_width=True,
        hide_index=True,
    )