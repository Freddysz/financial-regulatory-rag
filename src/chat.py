import logging
from pathlib import Path

import streamlit as st

from rag import answer_question, page_reference


LOGO = Path(__file__).resolve().parents[1] / "images" / "dora_logo.png"

# Ambos modos comparten el contrato: pregunta -> respuesta y fuentes.
MODES = {
    "RAG clásico": answer_question,
    "RAG agéntico": None,
}
EXAMPLES = (
    "Según el Reglamento 2025/301, ¿cuándo debe presentarse la notificación inicial "
    "de un incidente grave relacionado con las TIC?",
    "¿Qué criterios se usan para designar a un proveedor TIC esencial según el "
    "artículo 31.2 del Reglamento 2022/2554?",
)


def open_view(view: str) -> None:
    st.session_state["view"] = view


def mode_button(mode: str, location: str, *, primary: bool = False) -> None:
    st.button(
        f"Chat con {mode}",
        key=f"{location}-{mode}",
        type="primary" if primary else "secondary",
        width="stretch",
        on_click=open_view,
        args=(mode,),
    )


def show_home() -> None:
    with st.container(key="cover", horizontal_alignment="center"):
        st.image(LOGO, width=150)
        st.html(
            """
            <header class="dora-intro">
                <h1>Asistente DORA</h1>
                <p>DORA (<em>Digital Operational Resilience Act</em>) es el
                <a href="https://eur-lex.europa.eu/legal-content/ES/TXT/?uri=CELEX%3A32022R2554"
                   target="_blank" rel="noopener noreferrer">Reglamento (UE) 2022/2554</a>
                sobre la resiliencia operativa digital del sector financiero. Establece
                requisitos para gestionar riesgos tecnológicos, notificar incidentes y
                reforzar la capacidad de resistir y recuperarse de interrupciones.</p>
                <p class="dora-invitation">Prueba el asistente y consulta tus dudas sobre el reglamento.</p>
            </header>
            """
        )
        classic, agentic = st.columns(2)
        with classic:
            mode_button("RAG clásico", "cover", primary=True)
        with agentic:
            mode_button("RAG agéntico", "cover")


def show_evidence(sources: list) -> None:
    if not sources:
        st.caption("La respuesta no cita ningún pasaje del corpus.")
        return

    # Varios pasajes pueden pertenecer a la misma página del PDF.
    pages = {}
    for source in sources:
        pages.setdefault(page_reference(source), []).append(source)

    with st.expander("Evidencia"):
        for reference, fragments in pages.items():
            metadata = fragments[0].metadata
            st.markdown(f"**{reference} del PDF**")
            st.caption(f"CELEX {metadata['celex']}")
            for fragment in fragments:
                st.text(fragment.page_content)
            st.link_button("Abrir en EUR-Lex", metadata["url"], icon=":material/open_in_new:")


def show_chat(mode: str, turns: list) -> None:
    ask = MODES[mode]
    input_key = f"question-{mode}"

    conversation = st.container(key="chat-page")
    with conversation:
        st.title(f"Chat con {mode}")
        if ask is None:
            st.info("No disponible. El RAG agéntico se incorporará en la fase con LangGraph.")
        else:
            with st.container(key="examples"):
                st.markdown("**Ejemplos de consultas**")
                for example in EXAMPLES:
                    if st.button(example, width="stretch"):
                        st.session_state[input_key] = example

        for question, answer, sources in turns:
            with st.chat_message("user", avatar=":material/person:"):
                st.text(question)
            with st.chat_message("assistant", avatar=":material/policy:"):
                st.markdown(answer)
                show_evidence(sources)

    # Fuera del contenedor, Streamlit fija la entrada al pie de la pantalla.
    question = st.chat_input(
        "Pregunta sobre el reglamento DORA" if ask else "Modo agéntico no disponible",
        key=input_key,
        disabled=ask is None,
    )
    if ask is None or not question or not question.strip():
        return

    question = question.strip()
    with conversation:
        with st.chat_message("user", avatar=":material/person:"):
            st.text(question)
        with st.chat_message("assistant", avatar=":material/policy:"):
            try:
                with st.spinner("Buscando evidencia en el corpus…"):
                    answer, sources = ask(question)
            except Exception:
                logging.exception("Error al consultar el RAG")
                st.error(
                    "No se pudo completar la consulta. Comprueba que Ollama está en ejecución "
                    "y que la indexación ha terminado. El detalle está en la terminal."
                )
            else:
                turns.append((question, answer, sources))
                st.markdown(answer)
                show_evidence(sources)


def main() -> None:
    st.set_page_config(page_title="Asistente DORA", layout="wide")
    st.html(Path(__file__).with_name("chat.css"))

    view = st.session_state.setdefault("view", "Inicio")
    conversations = st.session_state.setdefault("conversations", {})
    turns = conversations.setdefault(view, []) if view in MODES else []

    with st.sidebar:
        st.markdown("### DORA")
        st.button(
            "Inicio", icon=":material/home:", width="stretch", on_click=open_view, args=("Inicio",)
        )
        for mode in MODES:
            mode_button(mode, "sidebar", primary=view == mode)
        if view in MODES:
            st.button("Nueva conversación", width="stretch", on_click=turns.clear)
        st.divider()
        st.caption("© Juan Freddy Serrano")

    if view == "Inicio":
        show_home()
    else:
        show_chat(view, turns)


if __name__ == "__main__":
    main()
