from google import genai

client = genai.Client(api_key="AIzaSyC1XbHgwDkLatExplcC2WtMKyh4VslB-NA")


def get_gemini_client() -> genai.Client:
    return client
