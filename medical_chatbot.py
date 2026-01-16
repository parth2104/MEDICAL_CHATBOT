from streamlit import streamlit as st


def main():

    st.title("MEDICAL BOAT")

    prompt=st.chat_input("Write your query!!")

    if prompt:
        st.chat_message("user").markdown(prompt)

        response="hey I am chatbot!"
        st.chat_message('assistant').markdown(response)
if __name__=="__main__":
    main()