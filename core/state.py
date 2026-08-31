from typing import TypedDict, Annotated, List, Dict, Any
import operator
from langchain_core.messages import BaseMessage

class VibeState(TypedDict):
    """
    This dictionary represents the state of our multi-agent system.
    It is passed from node to node (agent to agent) in our graph.
    """
    
    # 1. Orchestration & Chat History
    # Annotated with operator.add means new messages are appended, not overwritten
    messages: Annotated[List[BaseMessage], operator.add]
    
    # 2. File Tracking
    raw_data_path: str
    cleaned_data_path: str
    
    # 3. Data Insights (populated by Agent 1)
    # Holds things like {'rows': 1000, 'cols': 5, 'target': 'price'}
    data_metadata: Dict[str, Any] 
    
    # 4. ML Pipeline Decisions (populated by Agent 2)
    user_intent: str
    task_type: str            # e.g., "classification", "regression"
    selected_algorithm: str
    justification: str        # The statistical reason why it was chosen
    
    # 5. Final Output (populated by Agent 3)
    dashboard_code: str