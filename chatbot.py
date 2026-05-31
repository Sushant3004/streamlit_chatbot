from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq
import uuid

# --------------------------------------------------
# LOAD ENV
# --------------------------------------------------

load_dotenv()

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "conversations" not in st.session_state:
    st.session_state.conversations = {}

if "current_chat_id" not in st.session_state:
    chat_id = str(uuid.uuid4())

    st.session_state.conversations[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.current_chat_id = chat_id

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def create_new_chat():
    chat_id = str(uuid.uuid4())

    st.session_state.conversations[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.current_chat_id = chat_id


def get_total_messages():
    total = 0

    for conversation in st.session_state.conversations.values():
        total += len(conversation["messages"])

    return total


def get_chat_preview(messages, max_length=50):
    """Get a preview of the chat from the first user message"""
    if not messages:
        return "No messages"
    
    for message in messages:
        if message["role"] == "user":
            preview = message["content"][:max_length]
            if len(message["content"]) > max_length:
                preview += "..."
            return preview
    
    return "No messages"


# --------------------------------------------------
# THEME
# --------------------------------------------------

if st.session_state.theme == "Dark":

    st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }

    section[data-testid="stSidebar"] {
        background-color: #161b22;
    }
    </style>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# LLM
# --------------------------------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("💬 Chats")

    st.button(
        "➕ New Chat",
        use_container_width=True,
        on_click=create_new_chat
    )

    st.divider()

    search_text = st.text_input(
        "🔍 Search Chats"
    )

    # theme = st.radio(
    #     "Theme",
    #     ["Light", "Dark"],
    #     index=0 if st.session_state.theme == "Light" else 1
    # )

    # st.session_state.theme = theme

    st.divider()

    st.subheader("📊 Analytics")

    st.metric(
        "Total Chats",
        len(st.session_state.conversations)
    )

    st.metric(
        "Total Messages",
        get_total_messages()
    )

    st.divider()

    st.subheader("History")

    chats_to_delete = None

    for chat_id, chat in reversed(
        list(st.session_state.conversations.items())
    ):

        title = chat["title"]
        preview = get_chat_preview(chat["messages"])

        if search_text:
            if search_text.lower() not in title.lower():
                continue

        col1, col2, col3 = st.columns([6, 2, 2])

        with col1:
            if st.button(
                f"{title}\n_{preview}_",
                key=f"chat_{chat_id}",
                use_container_width=True
            ):
                st.session_state.current_chat_id = chat_id

        with col2:
            rename_key = f"rename_{chat_id}"

            if st.button(
                "✏️",
                key=rename_key
            ):
                st.session_state[f"editing_{chat_id}"] = True

        with col3:
            if st.button(
                "🗑️",
                key=f"delete_{chat_id}"
            ):
                chats_to_delete = chat_id

        if st.session_state.get(f"editing_{chat_id}", False):

            new_title = st.text_input(
                "Rename",
                value=title,
                key=f"title_input_{chat_id}"
            )

            if st.button(
                "Save",
                key=f"save_{chat_id}"
            ):
                chat["title"] = new_title
                st.session_state[f"editing_{chat_id}"] = False
                st.rerun()

    if chats_to_delete:

        del st.session_state.conversations[chats_to_delete]

        if not st.session_state.conversations:
            create_new_chat()

        elif chats_to_delete == st.session_state.current_chat_id:
            st.session_state.current_chat_id = list(
                st.session_state.conversations.keys()
            )[0]

        st.rerun()

# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

st.title("🤖 Generative AI Chatbot")

current_chat = st.session_state.conversations[
    st.session_state.current_chat_id
]

chat_history = current_chat["messages"]

# --------------------------------------------------
# DISPLAY HISTORY
# --------------------------------------------------

for message in chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

user_prompt = st.chat_input(
    "Ask something..."
)

if user_prompt:

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Save user message
    chat_history.append({
        "role": "user",
        "content": user_prompt
    })

    # Generate title from first message
    if current_chat["title"] == "New Chat":

        try:

            title_response = llm.invoke([
                {
                    "role": "system",
                    "content": "Generate a chat title in maximum 5 words. Return only title."
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ])

            generated_title = title_response.content.strip()

            if generated_title:
                current_chat["title"] = generated_title

        except Exception:
            current_chat["title"] = user_prompt[:30]

    # Build messages
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant"
        },
        *chat_history
    ]

    # Assistant response
    with st.chat_message("assistant"):

        placeholder = st.empty()

        full_response = ""

        try:

            for chunk in llm.stream(messages):

                if chunk.content:

                    full_response += chunk.content

                    placeholder.markdown(
                        full_response + "▌"
                    )

            placeholder.markdown(full_response)

        except Exception as e:

            full_response = f"Error: {str(e)}"

            placeholder.markdown(full_response)

    # Save assistant response
    chat_history.append({
        "role": "assistant",
        "content": full_response
    })

    st.rerun()