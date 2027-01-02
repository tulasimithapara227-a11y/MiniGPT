
import streamlit as st
import torch

from tokenizer.tokenizer import CharTokenizer
from model.gpt_model import GPTLanguageModel


# Page configuration
st.set_page_config(
    page_title="MiniGPT AI Chatbot",
    page_icon="🤖",
    layout="centered"
)


# Load trained model
@st.cache_resource
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        "saved_model/model.pth",
        map_location=device,
        weights_only=False
    )

    tokenizer = CharTokenizer(
        "".join(checkpoint["chars"])
    )

    model = GPTLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        n_embd=checkpoint["n_embd"],
        block_size=checkpoint["block_size"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer, device


model, tokenizer, device = load_model()



# Generate response

def generate_response(prompt, history):
    try:
        conversation = ""

        for message in history:
            conversation += (
                message["role"] + ": " +
                message["content"] + "\n"
            )

        conversation += "user: " + prompt + "\nassistant:"

        # Remove characters not present in training data
        allowed_chars = set(tokenizer.chars)

        conversation = "".join(
            char for char in conversation
            if char in allowed_chars
        )

        encoded = tokenizer.encode(conversation)
        encoded = encoded[-model.block_size:]

        input_tensor = torch.tensor(
            [encoded],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():
            output = model.generate(
                input_tensor,
                max_new_tokens=100
            )

        generated_tokens = output[0].tolist()[len(encoded):]

        response = tokenizer.decode(generated_tokens)

        return response.strip() or "I am still learning!"

    except Exception as e:
        return f"Error: {e}"




# Website heading
st.title("🤖 MiniGPT AI Chatbot")

st.caption("Your own Transformer-based text generation model.")

st.divider()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.title("MiniGPT")

    st.write("Custom GPT Language Model")

    st.write("Built with Python and PyTorch")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Learning-scale GPT project")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input

st.set_page_config(
    page_title="MiniGPT AI",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #101827;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #60A5FA;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🤖 MiniGPT AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your Personal Transformer-Based Chatbot</div>',
    unsafe_allow_html=True
)

st.write("")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("⚙️ Settings")
    st.write("MiniGPT Language Model")
    st.write("Powered by PyTorch")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Built with Python, PyTorch & Streamlit")

st.subheader("💬 Chat with MiniGPT")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Ask MiniGPT anything...")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("MiniGPT is thinking..."):
            response = generate_response(
                prompt,
                st.session_state.messages[:-1]
            )
            st.write(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })



st.divider()

st.caption("MiniGPT | Built using PyTorch and Streamlit")
