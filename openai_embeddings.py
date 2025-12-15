import os
from typing import List
from openai import OpenAI
import tiktoken

def get_openai_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of texts using OpenAI API with batching
    """
    try:
        api_key = os.environ.get("OPENAI_API_KEY_LETU")
        base_url = os.environ.get("OPENAI_BASE_URL_LETU")
        if not api_key:
            raise ValueError("OPENAI_API_KEY_LETU environment variable is not set")
        if not base_url:
            raise ValueError("OPENAI_BASE_URL_LETU environment variable is not set")
        
        client = OpenAI(api_key=api_key, base_url=base_url)
        
        embeddings = []
        current_batch = []
        current_tokens = 0
        
        # Use encoding for text-embedding models
        encoding = tiktoken.get_encoding("cl100k_base")
        
        for text in texts:
            tokens = len(encoding.encode(text))  # number of tokens in the text
            
            # If adding this text would exceed the token limit, process the current batch
            if current_tokens + tokens > 8192 and current_batch:
                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=current_batch,
                    encoding_format="float"
                )
                embeddings.extend(data.embedding for data in response.data)
                current_batch = []
                current_tokens = 0

            current_batch.append(text)
            current_tokens += tokens
        
        # Process any remaining texts
        if current_batch:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=current_batch,
                encoding_format="float"
            )
            embeddings.extend(data.embedding for data in response.data)
        
        return embeddings
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return []