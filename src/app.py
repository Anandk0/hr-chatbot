# Run with: streamlit run src/app.py

import streamlit as st
import requests
import json

# Page configuration
st.set_page_config(page_title="HR Policy Chatbot", page_icon="🤖")

# Main header
st.header("Chat with the HR Policy Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your HR Policy Assistant. Ask me anything about company policies, procedures, or HR-related questions."}
    ]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("Ask me about HR policies..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response from backend API
    with st.chat_message("assistant"):
        try:
            response = requests.post(
                "http://localhost:8000/query",
                json={"query": prompt},
                timeout=30
            )
            
            if response.status_code == 200:
                bot_response = response.json()["response"]
                st.markdown(bot_response)
                st.session_state.messages.append({"role": "assistant", "content": bot_response})
            else:
                error_msg = "Sorry, I encountered an error processing your request. Please try again."
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                
        except requests.exceptions.ConnectionError:
            error_msg = "Unable to connect to the backend service. Please ensure the API server is running on http://localhost:8000"
            st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            
        except requests.exceptions.Timeout:
            error_msg = "Request timed out. Please try again with a shorter question."
            st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            
        except Exception as e:
            error_msg = "An unexpected error occurred. Please try again."
            st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})