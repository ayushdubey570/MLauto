import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import VibeState

def vibe_selector_node(state: VibeState) -> VibeState:
    """LangGraph Node for Agent 2: The Lead Data Scientist"""
    print("--- AGENT 2: SELECTING OPTIMAL ALGORITHM ---")
    
    # Use a stable, high-tier reasoning model
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.1)
    
    # 1. Pure String Prompt (No LangChain template variables to break)
    system_prompt = """You are a Lead Data Scientist.
    Analyze the metadata and the user's business intent.
    Determine if the task is 'classification' or 'regression'.
    Select the single best scikit-learn or lightgbm algorithm for this specific dataset.
    Provide a 2-sentence justification.
    
    CRITICAL RULE: Respond ONLY with raw, valid JSON. Do not include markdown formatting, backticks, or any conversational text.
    
    Required JSON Format:
    {
        "task_type": "classification",
        "selected_algorithm": "LightGBMClassifier",
        "justification": "Your reasoning here."
    }
    """
    
    # 2. Safely construct the human message using native Python formatting
    intent = state.get("user_intent", "Predict the target variable.")
    metadata_str = json.dumps(state.get("data_metadata", {}))
    human_text = f"Intent: {intent}\nMetadata: {metadata_str}"
    
    # 3. Use raw message objects to bypass LangChain's template parser
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_text)
    ]
    
    try:
        # 4. Invoke the LLM directly
        raw_response = llm.invoke(messages).content
        
        # 5. The "Markdown Trap" Sanitizer
        cleaned_response = raw_response.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response.replace("```json", "", 1)
        elif cleaned_response.startswith("```"):
            cleaned_response = cleaned_response.replace("```", "", 1)
            
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response.rsplit("```", 1)[0]
            
        cleaned_response = cleaned_response.strip()
        
        # 6. Parse the sanitized JSON
        parsed_json = json.loads(cleaned_response)
        
        return {
            "task_type": parsed_json.get("task_type", "classification"),
            "selected_algorithm": parsed_json.get("selected_algorithm", "RandomForestClassifier"),
            "justification": parsed_json.get("justification", "Automatically selected.")
        }
        
    except Exception as e:
        # 7. THE FAILSAFE: Prints the error to your terminal but lets the app continue
        print(f"\n[CRITICAL ERROR in Agent 2]: {e}")
        
        return {
            "task_type": "classification", 
            "selected_algorithm": "RandomForestClassifier",
            "justification": "System fallback triggered due to complex metadata. Defaulted to the robust Random Forest ensemble method."
        }