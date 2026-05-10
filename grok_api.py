import os
import json
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class GrokAPIIntegration:
    def __init__(self):
        self.api_key = os.getenv("XAI_API_KEY")
        if not self.api_key or self.api_key == "your_xai_api_key_here":
            print("WARNING: XAI_API_KEY is not set or is the default. API calls will fail.")
        
        # Check if the user provided a Groq API key (starts with gsk_)
        if self.api_key and self.api_key.startswith("gsk_"):
            print("INFO: Detected Groq API Key. Using Groq endpoint for inference.")
            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "llama-3.3-70b-versatile"
        else:
            # xAI provides an OpenAI-compatible API endpoint
            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.x.ai/v1"
            )
            self.model = "grok-beta" # You can use grok-1 or grok-2 depending on the available model in your tier

    def evaluate_veracity(self, original_text: str, top_keywords: list[str], top_ngrams: list[str], morphological_roots: list[str]) -> dict:
        """
        Calls the Grok API to perform a 'Final Synthesis'.
        Identifies Semantic Dissonance by cross-referencing highly probable tokens with real-world facts.
        """
        prompt = f"""
You are the reasoning engine of Aletheia-Grok, a Neuro-Symbolic Hybrid Pipeline.
Your task is to evaluate the veracity of the provided text, find any "Semantic Dissonance" (where classical probability conflicts with real-world facts), and output a structured JSON Evidence Report.

Contextual Extraction (from Classical NLP Pipeline):
- Original Text: "{original_text}"
- Top Information-Dense Keywords (TF-IDF): {top_keywords}
- Probable N-Gram Chains: {top_ngrams}
- Morphological Roots: {morphological_roots}

Provide a JSON response with the following keys:
- "grok_verdict": string (The intelligent, real-time factual analysis and verdict).
- "semantic_dissonance_found": boolean (True if the phrasing is common but factually wrong, or vice versa).
- "confidence_score": float (0.0 to 1.0).
- "real_time_benchmark": string (Briefly mention if recent data confirms or refutes the claim).

Ensure the response is ONLY valid JSON.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise JSON-outputting fact-checking agent."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                response_format={ "type": "json_object" }
            )
            
            result_content = response.choices[0].message.content
            return json.loads(result_content)
            
        except Exception as e:
            return {
                "grok_verdict": f"Error calling Grok API: {str(e)}",
                "semantic_dissonance_found": False,
                "confidence_score": 0.0,
                "real_time_benchmark": "N/A"
            }

if __name__ == "__main__":
    grok = GrokAPIIntegration()
    # Dummy test
    print(grok.evaluate_veracity("The earth is flat.", ["earth", "flat"], ["earth is", "is flat"], ["earth", "flat"]))
