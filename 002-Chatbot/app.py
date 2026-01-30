import os
import gradio as gr
from groq import Groq

# 1. API Key setup
# Hugging Face par 'Settings' tab mein ja kar 'GROQ_API_KEY' secret add karein
api_key = os.environ.get("GROQ_API_KEY")

client = Groq(api_key=api_key)

# 2. Model Selection
MODEL_NAME = "llama-3.1-8b-instant"

def chat_groq(message, history):
    """
    message: current user input
    history: list of past messages
    """
    try:
        system_prompt = "You are a helpful AI assistant."
        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history
        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            if bot_msg:
                messages.append({"role": "assistant", "content": bot_msg})

        # Add current user message
        messages.append({"role": "user", "content": message})

        # Groq API Call
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.7,
        )

        reply = completion.choices[0].message.content
        return reply

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# 3. Gradio UI Configuration
ui = gr.ChatInterface(
    fn=chat_groq,
    title="Madni's GenAI App (Groq)",
    description="Ask anything using Llama 3.1 on Groq hardware!",
    theme="soft" # Optional: thora modern look ke liye
)

# 4. Launch (Hugging Face ke liye optimized)
if __name__ == "__main__":
    ui.launch()