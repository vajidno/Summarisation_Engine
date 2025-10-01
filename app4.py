# simple_llm_ui_abacus.py
import streamlit as st
import os
import time
import json
import re
from dotenv import load_dotenv
from abacusai import ApiClient
from jsonschema import validate, ValidationError

# ------------------ Config ------------------
load_dotenv()
default_key = os.getenv("ABACUS_API_KEY")

# ------------------ Streamlit Page Config ------------------
st.set_page_config(
    page_title="Summarization Engine",
    page_icon="📝",  # You can change this to any emoji or URL of an image
    layout="wide"
)


st.sidebar.subheader("🔐 API Configuration")
user_api_key = st.sidebar.text_input("Enter your Abacus.AI API Key:", type="password")
active_api_key = user_api_key.strip() if user_api_key else default_key

if not active_api_key:
    st.sidebar.warning("Please enter your Abacus API key.")
    st.stop()

client = ApiClient(api_key=active_api_key)

# ------------------ Model Options ------------------
MODEL_OPTIONS = {
    "GPT-4.1": "OPENAI_GPT4_1",
    "Gemini Flash": "GEMINI_2_FLASH",
    "Claude 3 Opus": "CLAUDE_V3_OPUS"
}

# ------------------ JSON Schema ------------------
request_schema = {
    "type": "object",
    "properties": {
        "content": {"type": "string"},
        "title": {"type": "string"},
        "source": {"type": "string"},
        "requestedBy": {"type": "string"},
        "requests": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["summaryLength", "summaryFormat"],
                "properties": {
                    "summaryLength": {"type": "string", "enum": ["ultra-short", "short", "medium", "long"]},
                    "summaryFormat": {"type": "string", "enum": ["paragraph", "bullet-points", "numbered-list", "table"]},
                    "summaryLanguage": {"type": "string"},
                    "summaryType": {"type": "string", "enum": ["general-purpose", "analytical", "thematic", "5Ws1H"]},
                    "tone": {"type": "string", "enum": ["formal", "neutral", "conversational", "persuasive"]},
                    "audience": {"type": "string", "enum": ["general-public", "executives", "students", "journalists", "tech-experts"]},
                    "keywordsToEmphasize": {"type": "array", "items": {"type": "string"}},
                    "keywordsToAvoid": {"type": "array", "items": {"type": "string"}},
                    "outputLimit": {
                        "type": "object",
                        "properties": {
                            "limitType": {"type": "string", "enum": ["characters", "words", "tokens"]},
                            "limitValue": {"type": "integer"},
                            "hardLimit": {"type": "boolean"},
                            "htmlSummaryRequired": {"type": "boolean"}
                        }
                    }
                }
            }
        }
    },
    "required": ["content", "requests"]
}

# ------------------ Helper Functions ------------------
def flatten_json(y, prefix=''):
    """Flatten JSON for placeholder injection; merges requests[0] fields to top-level
       Converts arrays to comma-separated strings for prompt injection"""
    out = {}
    if isinstance(y, dict):
        for k, v in y.items():
            if k == "requests" and isinstance(v, list) and len(v) > 0:
                # Merge first request fields directly
                out.update(flatten_json(v[0], prefix=''))
            else:
                out.update(flatten_json(v, f"{prefix}{k}." if prefix else k))
    elif isinstance(y, list):
        # Convert list of strings to comma-separated string
        out[prefix.rstrip('.')] = ', '.join(map(str, y))
    else:
        out[prefix.rstrip('.')] = y
    return out

def inject_placeholders(prompt, variables):
    """Replace {placeholders} in prompt with values from variables dict"""
    pattern = re.compile(r"{([^{}]+)}")
    return pattern.sub(lambda m: str(variables.get(m.group(1), "")), prompt)

# ------------------ Streamlit UI ------------------
st.title("📝 Content Summarization Playground (Abacus.AI)")

# Step 1: Prompt
st.subheader("✍️ Step 1: Enter Prompt")
prompt_instruction = st.text_area(
    "Prompt (use placeholders like {summaryLength}, {audience}, {tone}, {keywordsToEmphasize}):",
    height=150
)

# Step 2: Content JSON
st.subheader("📄 Step 2: Enter Request JSON")
user_request_text = st.text_area("Enter Request JSON (must include 'requests' array):", height=250)

# Step 3: Model Selection (optional)
with st.expander("🤖 Step 3: Select Model (Optional)", expanded=False):
    selected_model = st.selectbox("Choose LLM:", options=list(MODEL_OPTIONS.keys()), index=0)

# Step 4: Generate final prompt and combined JSON
if user_request_text:
    try:
        request_json = json.loads(user_request_text)
        variables = flatten_json(request_json)
        final_prompt = inject_placeholders(prompt_instruction, variables)
        combined_request = {"final_prompt": final_prompt, "request_json": request_json}

        with st.expander("📦 Step 4: API Request (Read-only)", expanded=False):
            st.json(combined_request)

        # Step 5: Schema validation
        with st.expander("✅ Step 5: Validate JSON Schema", expanded=False):
            try:
                validate(instance=request_json, schema=request_schema)
                st.success("🎉 JSON is valid against schema.")
            except ValidationError as ve:
                st.error(f"❌ Schema validation failed: {ve.message}")
            except Exception as e:
                st.error(f"⚠️ Invalid JSON: {e}")

        # Step 6: Run Model
        if st.button("🚀 Run Model"):
            if not prompt_instruction or not user_request_text:
                st.warning("⚠️ Please provide both prompt and request JSON.")
            else:
                model_id = MODEL_OPTIONS.get(selected_model, "OPENAI_GPT4_1")
                with st.spinner(f"🔄 Running {selected_model}..."):
                    start = time.time()
                    response = client.evaluate_prompt(prompt=final_prompt, llm_name=model_id)
                    latency = round(time.time() - start, 2)
                    tokens = getattr(response, "total_tokens", "N/A")
                    content = response.content.strip()

                st.subheader("📤 Model Output")
                st.text_area("Response:", value=content, height=250)

                st.subheader("📊 Run Info")
                st.write({
                    "Model": selected_model,
                    "Latency (s)": latency,
                    "Tokens Used": tokens
                })

    except Exception as e:
        st.error(f"⚠️ Invalid JSON: {e}")
