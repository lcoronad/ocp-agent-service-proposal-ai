# ocp_agent_service.py
# This file is implements a MCP Server for answering queries related to Red Hat Openshift infrastructure and sizing.
import os
import uuid
import gradio
import sys
import logging
from dotenv import load_dotenv
from llama_stack_client import LlamaStackClient
from llama_stack_client import Agent
from constants import LOG_LEVELS

# Class to create an agent for identifying the information for Red Hat Openshift
class AgentOCP:
    """Agent for identify the information for Openshift."""

    # Function to initialize the agent
    def __init__(self):
        """Initialize the AgentOCP with LlamaStackClient and model parameters."""

        sys.path.append('..')
        # Load environment variables from .env file
        load_dotenv()

        root_log_level = os.getenv("ROOT_LOG_LEVEL", "INFO")
        app_log_level = os.getenv("APP_LOG_LEVEL", "INFO")

        # Set logging levels
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.basicConfig(level=LOG_LEVELS[root_log_level], format='%(asctime)s - %(levelname)s - %(message)s', force=True)

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(LOG_LEVELS[app_log_level])
        
        # Tavily search API key is required for some of our demos and must be provided to the client upon initialization.
        # We will cover it in the agentic demos that use the respective tool. Please ignore this parameter for all other demos.
        tavily_search_api_key = os.getenv("TIVALY_SEARCH_API_KEY")
        if tavily_search_api_key is None:
            provider_data = None
        else:
            provider_data = {"tavily_search_api_key": tavily_search_api_key}

        # Initialize the LlamaStackClient with the base URL and provider data
        self.client = LlamaStackClient(
            base_url=os.getenv("LLAMA_STACK_BASE_URL", "http://localhost:8321"),
            provider_data=provider_data
        )
        self.logger.info("Connected to Llama Stack server")

        # model_id for the model you wish to use that is configured with the Llama Stack server
        self.model_id = os.getenv("MODEL_ID", "granite-3-3-8b-instruct")
        
        temperature = float(os.getenv("TEMPERATURE", 0.95))
        if temperature > 0.0:
            top_p = float(os.getenv("TOP_P", 0.95))
            strategy = {"type": "top_p", "temperature": temperature, "top_p": top_p}
        else:
            strategy = {"type": "greedy"}

        max_tokens = int(os.getenv("MAX_TOKENS", 4096))

        # sampling_params will later be used to pass the parameters to Llama Stack Agents/Inference APIs
        self.sampling_params = {
            "strategy": strategy,
            "max_tokens": max_tokens,
        }

        stream_env = os.getenv("STREAM", "False")
        
        # the Boolean 'stream' parameter will later be passed to Llama Stack Agents/Inference APIs
        # any value non equal to 'False' will be considered as 'True'
        self.stream = (stream_env != "False")

        self.logger.info(f"Inference Parameters:\n\tModel: {self.model_id}\n\tSampling Parameters: {self.sampling_params}\n\tstream: {self.stream}")

    # Function to create the infrastructure agent with the specified model and tools
    def create_agent_infra(self):
        # Get the agent instructions for the infrastructure agent
        agent_instructions_ocp_infra = os.getenv("AGENT_INSTRUCTIONS_OCP_INFRA", "You are a helpful assistant for infrastructure evaluation and compatibility with Red Hat OpenShift.")

        #initializing the agent
        self.agent_infra = Agent(
            client=self.client,
            model=self.model_id,
            instructions=agent_instructions_ocp_infra,
        )

    # Function to create the sizing agent with the specified model and tools
    def create_agent_sizing(self):
        # Get the agent instructions for the infrastructure agent
        agent_instructions_ocp_sizing = os.getenv("AGENT_INSTRUCTIONS_OCP_SIZING", "You are a helpful assistant for capacity planning, cluster sizing, and resource optimization.")

        #initializing the agent
        self.agent_sizing = Agent(
            client=self.client,
            model=self.model_id,
            instructions=agent_instructions_ocp_sizing,
        )

    # Function to create the sizing agent with the specified model and tools
    def create_agent_skus(self):

        vector_db_name = os.getenv("VECTOR_DB_NAME_SKUS", "skus_rh_vector_db")
        vector_db_id = ""
        vector_dbs = self.client.vector_stores.list()
        for vector_db in vector_dbs:
            if vector_db.name == vector_db_name:
                vector_db_id = vector_db.id
                break
        if vector_db_id == "":
            self.logger.error(f"Vector DB ID for SKUs: {vector_db_name} not found in the vector stores")

        self.logger.info(f"Vector DB ID for SKUs: {vector_db_id}")

        # Get the agent instructions for the skus agent
        agent_instructions_ocp_skus = os.getenv("AGENT_INSTRUCTIONS_OCP_SKUS", "You are a helpful assistant for SKU.")

        #initializing the agent
        self.agent_skus = Agent(
            client=self.client,
            model=self.model_id,
            instructions=agent_instructions_ocp_skus,
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [vector_db_id],
                }
            ],
        )

    # Function to get the infrastructure details for Red Hat Openshift
    def get_ocp_infra(self, query: str, session_id: str) -> str:
        """
        Detail for the infrastructure for Red Hat Openshift

        Args:
            query (str): The query to analyze
            session_id (str): The session ID for the query

        Returns:
            str: A text response with the infrastructure information
        """

        self.logger.debug(f"{session_id} | AgentInfra received query: {query}")

        session_id = self.agent_infra.create_session(f"ocp-service-session_{uuid.uuid4()}")

        # create a new turn with a new session ID for each prompt
        response = self.agent_infra.create_turn(
            messages=[
                {
                    "role": "user",
                    "content": query,
                }
            ],
            session_id=session_id,
            stream=self.stream,
        )

        # Print the response from the agent
        self.logger.debug(f"{session_id} | AgentInfra response {response.output_text}")
        
        return response.output_text

    # Function to get the infrastructure details for Red Hat Openshift
    def get_ocp_sizing(self, query: str, session_id: str) -> str:
        """
        Detail for sizing for Red Hat Openshift

        Args:
            query (str): The query to analyze
            session_id (str): The session ID for the query

        Returns:
            str: A text response with the sizing information
        """

        self.logger.debug(f"{session_id} | AgentSizing received query: {query}")

        session_id = self.agent_sizing.create_session(f"ocp-service-session_{uuid.uuid4()}")

        # create a new turn with a new session ID for each prompt
        response = self.agent_sizing.create_turn(
            messages=[
                {
                    "role": "user",
                    "content": query,
                }
            ],
            session_id=session_id,
            stream=self.stream,
        )

        # Print the response from the agent
        self.logger.debug(f"{session_id} | AgentSizing response {response.output_text}")
        
        return response.output_text

    # Function to get the skus details for Red Hat Openshift
    def get_ocp_skus(self, query: str, session_id: str) -> str:
        """
        Detail for SKUs for Red Hat Openshift

        Args:
            query (str): The query to analyze
            session_id (str): The session ID for the query

        Returns:
            str: A text response with the SKUs information
        """

        self.logger.debug(f"{session_id} | AgentSkus received query: {query}")

        session_id = self.agent_skus.create_session(f"ocp-service-session_{uuid.uuid4()}")

        # create a new turn with a new session ID for each prompt
        response = self.agent_skus.create_turn(
            messages=[
                {
                    "role": "user",
                    "content": query,
                }
            ],
            session_id=session_id,
            stream=self.stream,
        )

        # Print the response from the agent
        self.logger.debug(f"{session_id} | AgentSkus response {response.output_text}")
        
        return response.output_text

# Launch the interface and MCP server
if __name__ == "__main__":
    # Define placeholders and labels for the Gradio interface
    PLACEHOLDER_QUERY = "Enter query to analyze..."
    PLACEHOLDER_SESSION_ID = "Enter session ID..."
    LABEL_QUERY = "Query"
    LABEL_SESSION_ID = "Session ID"
    # Create an instance of the AgentOCP
    agent_ocp = AgentOCP()
    # Create the agent infrastructure
    agent_ocp.create_agent_infra()
    # Create the agent sizing
    agent_ocp.create_agent_sizing()
    # Create the agent sizing
    agent_ocp.create_agent_skus()
    # Create the Gradio interface
    server_mcp = gradio.TabbedInterface(
        [
            gradio.Interface(
                fn=agent_ocp.get_ocp_infra,
                api_name="get_ocp_infra",
                inputs=[
                    gradio.Textbox(placeholder=PLACEHOLDER_QUERY, label=LABEL_QUERY),
                    gradio.Textbox(placeholder=PLACEHOLDER_SESSION_ID, label=LABEL_SESSION_ID),
                ],
                outputs=gradio.Textbox(),
                title="Tool Infrastructure Analysis",
                description="Identify the infrastructure for Red Hat Openshift. Input is the query string."
            ),
            gradio.Interface(
                fn=agent_ocp.get_ocp_sizing,
                api_name="get_ocp_sizing",
                inputs=[
                    gradio.Textbox(placeholder=PLACEHOLDER_QUERY, label=LABEL_QUERY),
                    gradio.Textbox(placeholder=PLACEHOLDER_SESSION_ID, label=LABEL_SESSION_ID),
                ],
                outputs=gradio.TextArea(),
                title="Tool Sizing Analysis",
                description="Identify the sizing for Red Hat Openshift. Input is the query string."
            ),
            gradio.Interface(
                fn=agent_ocp.get_ocp_skus,
                api_name="get_ocp_skus",
                inputs=[
                    gradio.Textbox(placeholder=PLACEHOLDER_QUERY, label=LABEL_QUERY),
                    gradio.Textbox(placeholder=PLACEHOLDER_SESSION_ID, label=LABEL_SESSION_ID),
                ],
                outputs=gradio.TextArea(),
                title="Tool SKUs Analysis",
                description="Identify the SKUs for Red Hat Openshift. Input is the query string."
            )
        ],
        [
            "Infrastructure OCP Analysis",
            "Sizing OCP Analysis",
            "SKUs OCP Analysis"
        ]
    )
    # Set the server to run with MCP (Multi-Container Platform) mode
    server_mcp.launch(server_name="0.0.0.0", server_port=7860, mcp_server=True)