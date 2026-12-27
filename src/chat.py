import logging
from pathlib import Path

import streamlit as st

from rag import answer_question, page_reference


IMAGES = Path(__file__).resolve().parents[1] / "images"
LOGO = IMAGES / "dora_logo.png"
EU_FLAG = IMAGES / "ue_flag.jpg"

# Ambos modos comparten el contrato: pregunta -> respuesta y fuentes.
MODES = {
    "RAG clásico": answer_question,
    "RAG agéntico": None,
}
EXAMPLES = (
    "Según el Reglamento Delegado (UE) 2025/301, ¿cuándo debe presentarse "
    "la notificación inicial de un incidente grave relacionado con las TIC?",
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
    show_dora_details()


def show_dora_details() -> None:
    with st.container(key="dora-details"):
        st.markdown(
            """
            ## Conoce más acerca de DORA

            La resiliencia operativa digital es la capacidad de una entidad financiera para
            mantener y recuperar sus servicios ante una interrupción tecnológica. DORA establece
            un marco común en la UE para gestionar los riesgos de las tecnologías de la información
            y la comunicación (TIC), notificar incidentes, probar los planes de recuperación y
            gestionar la dependencia de proveedores tecnológicos.

            ### Cómo se relacionan los 13 reglamentos

            El **Reglamento (UE) 2022/2554** es la norma principal. Define a quién se aplica DORA,
            las obligaciones generales y qué aspectos puede concretar la Comisión Europea.
            Los otros **12 reglamentos** desarrollan ese marco. **Diez reglamentos delegados**
            completan requisitos técnicos, como criterios y plazos, y **dos reglamentos de ejecución**
            establecen plantillas y procedimientos comunes.

            - **Gestión del riesgo TIC.** El **2024/1774** detalla las políticas, herramientas y
              procesos de gestión del riesgo, incluido el marco simplificado.
            - **Incidentes.** El **2024/1772** fija criterios y umbrales de clasificación. El
              **2025/301** indica qué se notifica y en qué plazos. El **2025/302** establece
              los formularios, plantillas y procedimientos de notificación.
            - **Pruebas de resiliencia.** El **2025/1190** concreta qué entidades deben realizar
              pruebas avanzadas basadas en amenazas y cómo se organizan.
            - **Contratos y subcontratación TIC.** El **2024/1773** desarrolla la política contractual,
              el **2024/2956** fija las plantillas para el registro de acuerdos y el **2025/532**
              detalla qué se debe evaluar cuando se subcontratan servicios que sustentan funciones
              esenciales o importantes.
            - **Supervisión de proveedores esenciales.** El **2024/1502** desarrolla los criterios
              de designación, el **2024/1505** regula las tasas, el **2025/295** armoniza las
              actividades de supervisión y el **2025/420** regula los equipos conjuntos de examinadores.

            Por ejemplo, el artículo 19 de DORA establece la obligación de notificar incidentes graves.
            Si quieres saber **cuándo** se notifica, consulta el **2025/301**. Si buscas el **formulario**,
            consulta el **2025/302** y sus anexos.

            [Reglamento DORA en EUR-Lex](https://eur-lex.europa.eu/eli/reg/2022/2554/oj?locale=es) ·
            [Normas de desarrollo en la Comisión Europea](https://finance.ec.europa.eu/regulation-and-supervision/financial-services-legislation/implementing-and-delegated-acts/digital-operational-resilience-regulation_en)
            """
        )
        st.divider()
        st.caption(
            "Asistente DORA es un proyecto académico personal de Juan Freddy Serrano, con fines "
            "educativos y sin afiliación con la Unión Europea. Para decisiones jurídicas, consulta "
            "la normativa oficial vigente y, si procede, recurre a asesoramiento profesional."
        )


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
            st.info("No disponible. El RAG agéntico se encuentra en fase de desarrollo")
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
        st.image(EU_FLAG, width=64)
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
