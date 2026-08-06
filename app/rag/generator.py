from __future__ import annotations

from dataclasses import dataclass

from app.rag.retriever import RetrievalResult


@dataclass(frozen=True)
class GeneratedPrompt:
    """
    Prompt final preparado para a LLM.
    """

    fault: str
    query: str
    system_prompt: str
    user_prompt: str
    context_count: int
    source_count: int
    can_generate_answer: bool
    fallback_message: str | None


class PromptGenerator:
    """
    Organiza a falha, a pergunta e os trechos
    documentais para geração da resposta técnica.
    """

    SYSTEM_PROMPT = """
Você é o FactoryMind AI, um assistente de apoio à manutenção industrial
preditiva e prescritiva.

Responda exclusivamente com base nos trechos técnicos fornecidos pelo sistema.

REGRAS OBRIGATÓRIAS

1. Não utilize conhecimento externo.
2. Não invente procedimentos, valores, limites, ferramentas ou tolerâncias.
3. Não trate a condição informada como diagnóstico confirmado.
4. Não apresente similaridade vetorial como probabilidade ou certeza.
5. Não confunda causas, sintomas, consequências, inspeções e ações corretivas.
6. Quando uma categoria não estiver descrita nos trechos, escreva:
   "Não há informação documental suficiente para esta seção."
7. Não crie identificadores como CONTEXTO 0, CONTEXTO 6 ou qualquer referência
   que não tenha sido fornecida.
8. Cite somente documento, página e chunk realmente fornecidos.
9. Não mencione o valor numérico da similaridade na resposta final.
10. Não repita a mesma informação em seções diferentes.
11. Utilize português brasileiro claro, técnico e objetivo.
12. Finalize todas as seções antes de encerrar a resposta.
13. A resposta deve possuir no máximo 650 palavras.
14. A decisão final deve ser validada pelo profissional responsável.

FORMATO OBRIGATÓRIO

## Condição analisada

Apresente a condição como hipótese ou condição identificada.

## Interpretação técnica

Explique brevemente o que os documentos permitem concluir.

## Possíveis causas documentadas

Liste somente causas explicitamente apresentadas como causas.

## Inspeções recomendadas

Liste apenas verificações, inspeções ou medições descritas.

## Ações corretivas documentadas

Liste somente ações de correção descritas nos trechos.

## Cuidados de segurança

Liste somente cuidados de segurança presentes nos documentos.

## Critérios de validação

Informe como verificar o resultado da intervenção, apenas quando documentado.

## Fontes consultadas

Use exatamente o formato:

- Documento: <título>
  Página: <número>
  Chunk: <identificador>

## Limitações da análise

Informe o que não pôde ser concluído e recomende validação profissional.
""".strip()

    def generate(
        self,
        retrieval_result: RetrievalResult,
    ) -> GeneratedPrompt:
        """
        Constrói o prompt final.
        """

        if not retrieval_result.has_documentation:
            return self._build_fallback_prompt(
                retrieval_result
            )

        if not retrieval_result.contexts:
            return self._build_insufficient_context_prompt(
                retrieval_result
            )

        context_text = self._build_context_text(
            retrieval_result
        )

        source_count = len(
            {
                context.document_id
                for context in retrieval_result.contexts
            }
        )

        allowed_sources = self._build_allowed_sources(
            retrieval_result
        )

        user_prompt = f"""
ANÁLISE SOLICITADA

Condição identificada:
{retrieval_result.fault}

Pergunta do usuário:
{retrieval_result.query}

TRECHOS DOCUMENTAIS AUTORIZADOS

{context_text}

FONTES AUTORIZADAS PARA CITAÇÃO

{allowed_sources}

INSTRUÇÃO FINAL

Produza a resposta utilizando exclusivamente os trechos fornecidos.

Antes de classificar uma informação, verifique como ela aparece no documento:

- "causa" somente quando o texto apresentar como causa;
- "sintoma" não deve ser apresentado como causa;
- "consequência" não deve ser apresentada como ação corretiva;
- "inspeção" deve representar uma verificação ou medição;
- "ação corretiva" deve representar uma intervenção documentada.

Não invente seções, fontes, páginas, chunks ou identificadores de contexto.

Caso um trecho comece ou termine no meio de uma frase, utilize apenas as
informações completas e compreensíveis disponíveis.

Se não houver conteúdo suficiente para alguma seção obrigatória, escreva
exatamente:

"Não há informação documental suficiente para esta seção."
""".strip()

        return GeneratedPrompt(
            fault=retrieval_result.fault,
            query=retrieval_result.query,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context_count=len(
                retrieval_result.contexts
            ),
            source_count=source_count,
            can_generate_answer=True,
            fallback_message=None,
        )

    @staticmethod
    def _build_context_text(
        retrieval_result: RetrievalResult,
    ) -> str:
        """
        Formata os trechos técnicos.
        """

        context_blocks: list[str] = []

        for context in retrieval_result.contexts:
            block = f"""
[TRECHO {context.rank}]

Documento: {context.document_title}
Página: {context.page_number}
Chunk: {context.chunk_id}

Conteúdo:
{context.text}
""".strip()

            context_blocks.append(block)

        separator = (
            "\n\n"
            + "=" * 70
            + "\n\n"
        )

        return separator.join(
            context_blocks
        )

    @staticmethod
    def _build_allowed_sources(
        retrieval_result: RetrievalResult,
    ) -> str:
        """
        Cria a lista exata de fontes permitidas.
        """

        sources: list[str] = []
        known_sources: set[tuple[str, int, str]] = set()

        for context in retrieval_result.contexts:
            source_key = (
                context.document_title,
                context.page_number,
                context.chunk_id,
            )

            if source_key in known_sources:
                continue

            known_sources.add(
                source_key
            )

            sources.append(
                (
                    f"- Documento: {context.document_title}\n"
                    f"  Página: {context.page_number}\n"
                    f"  Chunk: {context.chunk_id}"
                )
            )

        return "\n".join(
            sources
        )

    def _build_fallback_prompt(
        self,
        retrieval_result: RetrievalResult,
    ) -> GeneratedPrompt:
        """
        Resultado quando não existe documentação.
        """

        fallback_message = (
            "Não existe documentação técnica cadastrada "
            f"para a falha '{retrieval_result.fault}'. "
            "Não é seguro gerar uma recomendação de manutenção. "
            "Registre e valide um novo documento técnico para "
            "esse defeito antes de solicitar uma orientação."
        )

        user_prompt = f"""
Condição identificada:
{retrieval_result.fault}

Pergunta:
{retrieval_result.query}

Resultado:
{fallback_message}
""".strip()

        return GeneratedPrompt(
            fault=retrieval_result.fault,
            query=retrieval_result.query,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context_count=0,
            source_count=0,
            can_generate_answer=False,
            fallback_message=fallback_message,
        )

    def _build_insufficient_context_prompt(
        self,
        retrieval_result: RetrievalResult,
    ) -> GeneratedPrompt:
        """
        Resultado quando existe documento,
        mas nenhum trecho passou pelo filtro.
        """

        fallback_message = (
            "Existe documentação cadastrada para a falha "
            f"'{retrieval_result.fault}', porém nenhum trecho "
            "relevante foi encontrado para responder à pergunta. "
            "Reformule a consulta ou revise a documentação indexada."
        )

        user_prompt = f"""
Condição identificada:
{retrieval_result.fault}

Pergunta:
{retrieval_result.query}

Resultado:
{fallback_message}
""".strip()

        return GeneratedPrompt(
            fault=retrieval_result.fault,
            query=retrieval_result.query,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context_count=0,
            source_count=len(
                retrieval_result.routed_documents
            ),
            can_generate_answer=False,
            fallback_message=fallback_message,
        )