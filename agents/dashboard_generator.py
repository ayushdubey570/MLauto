from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core.state import VibeState
from utils.file_handlers import save_generated_code

def dashboard_generator_node(state: VibeState) -> VibeState:
    """LangGraph Node for Agent 3: The ML Engineer & UI Developer"""
    print("--- AGENT 3: GENERATING STREAMLIT DASHBOARD CODE ---")
    
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.1)
    parser = StrOutputParser()

    # --- UPGRADED SAAS PROMPT ---
    system_prompt = """You are an expert Machine Learning Engineer and UX Designer.
    Your task is to write a complete, bug-free Streamlit application script in Python.
    
    CRITICAL RULES:
    1. Output ONLY raw Python code. Do not include markdown code blocks (```python ... ```).
    2. Do not include introductory or concluding text. 
    3. PREPROCESSING IS MANDATORY: You MUST encode all categorical (string/object) columns using `sklearn.preprocessing.LabelEncoder` before splitting the data.
    4. USER INPUT ALIGNMENT: If you create a sidebar for user predictions, apply the exact same fitted LabelEncoders to the user's input.
    5. DO NOT use `st.set_option('deprecation.showPyplotGlobalUse', False)`. It causes errors. Use `st.pyplot(fig)` directly.
    6. UX REQUIREMENT: This app is for beginners! Add simple `st.info()` or `st.caption()` boxes above your hyperparameter sliders in the sidebar explaining what they do in plain English.
    7. NO PREDICTION LIMITS: When creating `st.number_input` or `st.slider` fields for the "Make a Prediction" section, DO NOT set `min_value` or `max_value` boundaries. Users MUST be allowed to enter future or extreme out-of-bounds values (like the year 2050).
    
    REQUIREMENTS FOR THE GENERATED CODE:
    - Import pandas, streamlit, sklearn (including LabelEncoder), and matplotlib/seaborn.
    - Load the dataset exactly from this path: '{data_path}'
    - The task is: {task_type}. Let the user select the Target variable from a dropdown.
    - Drop any rows with NaNs right after loading the data to prevent training errors.
    - Use the {algorithm} algorithm for the model.
    - Split the data, train the model, and display the primary accuracy metric (e.g., R2 for regression, Accuracy for classification).
    - Plot one relevant visualization.
    
    Data Metadata for your awareness: {metadata}
    Statistical Justification to display in the app: {justification}
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Write the Streamlit app code now. Remember to LabelEncode all strings and handle NaNs!")
    ])

    chain = prompt | llm | parser
    
    raw_code = chain.invoke({
        "data_path": state.get("cleaned_data_path", "data.csv"),
        "task_type": state.get("task_type", "classification"),
        "algorithm": state.get("selected_algorithm", "RandomForestClassifier"),
        "metadata": state.get("data_metadata", {}),
        "justification": state.get("justification", "Automatically selected.")
    })
    
    # Clean up the output
    if raw_code.startswith("```python"):
        raw_code = raw_code.replace("```python", "", 1)
    elif raw_code.startswith("```"):
        raw_code = raw_code.replace("```", "", 1)
        
    if raw_code.endswith("```"):
        raw_code = raw_code.rsplit("```", 1)[0]
        
    raw_code = raw_code.strip()
    
    saved_path = save_generated_code(raw_code, "auto_dashboard.py")
    print(f"Dashboard generated and saved to: {saved_path}")
    
    return {"dashboard_code": raw_code}