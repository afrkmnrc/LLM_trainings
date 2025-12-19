import re

from fontTools.ttLib.tables.ttProgram import instructions
from openai import OpenAI
from huggingface_hub import InferenceClient
from groq import Groq
import json

from sympy.physics.units import temperature

google_api_key = "YOUR API KEY HERE"

def response_model_creation_with_openai_gpt4o(message_text,temperature=0.2,top_p=0.7,max_tokens=3000):
    client = OpenAI(
        api_key="Your OpenAI API KEY HERE"
    )

    try:
        # Pass the properly formatted message_text directly
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=message_text,
            temperature=0.2,
            top_p=0.7,
            max_tokens=max_tokens,
            stream=False  # Simplify for now to handle responses easily
        )

        # Extract the content from the response
        response_text = response.choices[0].message.content
    except (KeyError, IndexError, AttributeError) as e:
        print("Error encountered while processing the response:", e)
        print("Full response object:", response)
        response_text = "An error occurred or no valid response was received."

    return response_text


from google import genai
from google.genai import types
def response_model_creation_with_gemma(user_prompt,max_output_tokens=3000):

    client = genai.Client(api_key=google_api_key)

    response = client.models.generate_content(
        model="gemma-3-27b-it",
        contents= user_prompt,
        config= types.GenerateContentConfig(temperature=0.1, top_p=0.7, max_output_tokens=max_output_tokens)
    )
    #print(response.text)
    return response.text

def response_model_creation_with_gemma_4b(user_prompt,max_output_tokens=3000):

    client = genai.Client(api_key=google_api_key)

    response = client.models.generate_content(
        model="gemma-3-4b-it",
        contents= user_prompt,
        config= types.GenerateContentConfig(temperature=0.2, top_p=0.7, max_output_tokens=max_output_tokens)
    )
    #print(response.text)
    return response.text