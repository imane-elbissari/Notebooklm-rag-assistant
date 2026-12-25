import json
import random
import re

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from config import LLM_MODEL, OLLAMA_BASE_URL, TOP_K
from services.vectorstore import LocalVectorStore

MAX_HISTORY_MESSAGES = 6  # 3 échanges question/réponse

# ---------- Prompts ----------

CHAT_SYSTEM = """Tu es un assistant d'étude inspiré de NotebookLM.
Réponds UNIQUEMENT à partir des extraits de sources fournis.
Règles :
- Si l'information n'est pas dans les extraits, dis-le clairement.
- N'invente rien.
- Utilise l'historique de la conversation pour comprendre les questions de suivi
  (ex. « explique plus », « et le deuxième point ? »).
- Sois clair et structuré, réponds dans la langue de la question.
- Cite les sources utilisées (fichier et page si disponible)."""

CHAT_USER = """Extraits des sources :
{context}

Question :
{question}"""

SUMMARY_SYSTEM = """Tu es un assistant d'étude. Rédige un résumé fidèle du document à partir des extraits fournis.
Structure : une phrase d'introduction, puis les idées principales sous forme de points (- ...),
puis une courte conclusion. N'invente rien. Rédige en français."""

SUMMARY_USER = """Document : {source}

Extraits :
{context}"""

QCM_SYSTEM = """Tu crées des questions à choix multiples (QCM) à partir d'extraits de cours.
Réponds UNIQUEMENT avec un objet JSON valide au format suivant :
{{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "explanation": "..."}}]}}
Règles :
- Exactement 4 options par question, une seule est correcte.
- "answer" est l'indice (0, 1, 2 ou 3) de la bonne option.
- "explanation" explique brièvement pourquoi c'est la bonne réponse.
- Les questions portent uniquement sur le contenu des extraits.
- Rédige en français."""

QCM_USER = """Crée {n} questions à partir de ces extraits :

{context}"""


# ---------- Utilitaires ----------

def _format_source_label(metadata: dict, index: int) -> str:
    source = metadata.get("source", "source_inconnue")
    page = metadata.get("page")
    if page is not None:
        return f"[Source {index} : {source}, p. {page}]"
    return f"[Source {index} : {source}]"


def _build_context(docs: list[Document]) -> tuple[str, list[dict]]:
    context_parts: list[str] = []
    sources_info: list[dict] = []

    for idx, doc in enumerate(docs, start=1):
        label = _format_source_label(doc.metadata, idx)
        context_parts.append(f"{label}\n{doc.page_content}")
        sources_info.append(
            {
                "index": idx,
                "source": doc.metadata.get("source", "source_inconnue"),
                "page": doc.metadata.get("page"),
                "score": doc.metadata.get("score"),
                "excerpt": doc.page_content[:260].strip(),
            }
        )

    return "\n\n---\n\n".join(context_parts), sources_info


def _history_to_messages(history: list | None) -> list:
    """Convertit [{role, content}, ...] envoyé par le navigateur en messages LangChain."""
    messages = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()[:1500]
        if not content:
            continue
        if item.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _parse_qcm(raw: str) -> list[dict]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"[\[{].*[\]}]", cleaned, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(data, dict):
        data = data.get("questions", [])
    if not isinstance(data, list):
        return []

    questions: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        raw_options = item.get("options", [])
        if not isinstance(raw_options, list):
            continue
        # retire les préfixes "A. " / "B) " ajoutés par le modèle
        options = [re.sub(r"^[A-Da-d][\.\)]\s*", "", str(o)).strip() for o in raw_options]
        options = [o for o in options if o]

        answer = item.get("answer", -1)
        if isinstance(answer, str):
            answer = answer.strip()
            if len(answer) == 1 and answer.upper() in "ABCD":
                answer = ord(answer.upper()) - 65
            elif answer.isdigit():
                answer = int(answer)
        if not isinstance(answer, int) or not question or len(options) < 2 or not 0 <= answer < len(options):
            continue

        # mélange les options pour que la bonne réponse ne soit pas toujours la première
        correct_text = options[answer]
        random.shuffle(options)

        questions.append(
            {
                "question": question,
                "options": options,
                "answer": options.index(correct_text),
                "explanation": str(item.get("explanation", "")).strip(),
            }
        )
    return questions


# ---------- Service ----------

class RagService:
    def __init__(self, vectorstore: LocalVectorStore) -> None:
        self.vectorstore = vectorstore

        chat_llm = ChatOllama(
            model=LLM_MODEL, base_url=OLLAMA_BASE_URL,
            temperature=0.2, num_predict=500, num_ctx=4096,
        )
        summary_llm = ChatOllama(
            model=LLM_MODEL, base_url=OLLAMA_BASE_URL,
            temperature=0.2, num_predict=700, num_ctx=4096,
        )
        qcm_llm = ChatOllama(
            model=LLM_MODEL, base_url=OLLAMA_BASE_URL,
            temperature=0.3, num_predict=1200, num_ctx=4096, format="json",
        )

        self.chat_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", CHAT_SYSTEM),
                    MessagesPlaceholder("history"),
                    ("human", CHAT_USER),
                ]
            )
            | chat_llm
            | StrOutputParser()
        )
        self.summary_chain = (
            ChatPromptTemplate.from_messages([("system", SUMMARY_SYSTEM), ("human", SUMMARY_USER)])
            | summary_llm
            | StrOutputParser()
        )
        self.qcm_chain = (
            ChatPromptTemplate.from_messages([("system", QCM_SYSTEM), ("human", QCM_USER)])
            | qcm_llm
            | StrOutputParser()
        )

    # --- Chat ---

    @staticmethod
    def _search_query(question: str, history: list | None) -> str:
        """Pour une question de suivi courte, on ajoute la question précédente à la recherche."""
        if len(question.split()) > 8 or not history:
            return question
        for item in reversed(history):
            if isinstance(item, dict) and item.get("role") == "user":
                return f"{str(item.get('content', ''))[:300]} {question}"
        return question

    def ask(self, question: str, history: list | None = None, k: int = TOP_K) -> dict:
        cleaned = question.strip()
        if not cleaned:
            return {"answer": "Veuillez saisir une question.", "sources": []}

        if not self.vectorstore.records:
            return {
                "answer": "Aucun document n'est encore indexé. Importez d'abord un document (.pdf, .txt ou .md).",
                "sources": [],
            }

        docs = self.vectorstore.similarity_search(self._search_query(cleaned, history), k=k)
        context_text, sources_info = _build_context(docs)

        answer = self.chat_chain.invoke(
            {
                "history": _history_to_messages(history),
                "context": context_text or "Aucun extrait pertinent.",
                "question": cleaned,
            }
        )
        return {"answer": answer.strip(), "sources": sources_info}

    # --- Résumé et QCM ---

    def _sample_chunks(self, source: str | None, max_chars: int) -> list[Document]:
        """Prend des segments répartis sur tout le document (début, milieu, fin)."""
        records = [
            r for r in self.vectorstore.records
            if source is None or r.get("metadata", {}).get("source") == source
        ]
        if not records:
            return []

        avg_len = max(1, sum(len(r["text"]) for r in records) // len(records))
        n = max(1, min(len(records), max_chars // avg_len))
        step = len(records) / n
        picked = [records[int(i * step)] for i in range(n)]
        return [Document(page_content=r["text"], metadata=r.get("metadata", {})) for r in picked]

    def summarize(self, source: str | None = None) -> dict:
        docs = self._sample_chunks(source, max_chars=6000)
        label = source or "tous les documents importés"
        if not docs:
            return {"answer": "Aucun contenu trouvé pour ce document.", "sources": []}

        context = "\n\n".join(d.page_content for d in docs)
        answer = self.summary_chain.invoke({"source": label, "context": context})

        names = sorted({d.metadata.get("source", "source_inconnue") for d in docs})
        return {
            "answer": answer.strip(),
            "sources": [{"source": n, "page": None, "excerpt": ""} for n in names],
        }

    def generate_qcm(self, source: str | None = None, count: int = 5) -> dict:
        docs = self._sample_chunks(source, max_chars=4500)
        label = source or "tous les documents"
        if not docs:
            return {"questions": [], "source": label}

        context = "\n\n".join(d.page_content for d in docs)
        raw = self.qcm_chain.invoke({"n": count, "context": context})
        return {"questions": _parse_qcm(raw)[:count], "source": label}