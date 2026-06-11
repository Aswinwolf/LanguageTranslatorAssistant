import os

os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/huggingface"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from google import genai
from google.genai import types
from dotenv import load_dotenv
import evaluate

load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')
client = genai.Client(api_key = gemini_api_key)

languages = {
  "Hindi": "Translate the given sentence into Hindi.",
  "Telugu": "Translate the given sentence into Telugu.",
  "French": "Translate the given sentence into French.",
  "Tamil": "Translate the given sentence into Tamil"
}

def language_translator(question, language):
  system_prompt = languages[language]
  response = client.models.generate_content(
      model = "gemini-2.5-flash",
      config = types.GenerateContentConfig(
          system_instruction = system_prompt,
          temperature = 0.3,
          max_output_tokens = 2000
          ),
      contents = question
      )
  return response.text


test_data = [
  {
        "question": "Welcome to the course Building LLM Applications",
        "reference": "LLM अनुप्रयोग बनाना पाठ्यक्रम में आपका स्वागत है"
    },
    {
        "question": "Machine learning is a branch of artificial intelligence	",
        "reference": "मशीन लर्निंग कृत्रिम बुद्धिमत्ता की एक शाखा है"
    },
    {
        "question": "Please submit your assignment before the deadline",
        "reference": "कृपया अपना असाइनमेंट समय सीमा से पहले जमा करें"
    }
]


def evaluate_language_translator(test_data,language) :
  predictions = []
  references = []

  for test in test_data :

    question = test["question"]
    reference = test["reference"]

    ai_response = language_translator(question,language)
    predictions.append(ai_response)
    references.append(reference)

 
  bleu = evaluate.load("bleu")
  bertscore = evaluate.load("bertscore")

  bleu_score = bleu.compute(
      predictions=predictions,
      references=[[ref] for ref in references],
      max_order=2
  )

  bert_score = bertscore.compute(
      predictions=predictions,
      references=references,
      lang="hi"
  )

  print("BLEU Score:", bleu_score["bleu"])

  avg_f1 = sum(bert_score["f1"]) / len(bert_score["f1"])
  print(f"BERTScore F1: {avg_f1:.3f}")


evaluate_language_translator(test_data,"Hindi")
