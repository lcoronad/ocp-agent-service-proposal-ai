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
        #initializing the agent
        self.agent_infra = Agent(
            client=self.client,
            model=self.model_id,
            instructions="""You are an agent specialized in infrastructure evaluation and compatibility with Red Hat OpenShift. Your main task is to analyze customer queries to identify the type of infrastructure they mention and determine if that infrastructure is valid or compatible for a Red Hat OpenShift deployment.
            **Context and Objective:**
            A customer will describe the infrastructure they own or plan to use. You must extract the details of that infrastructure and evaluate whether Red Hat OpenShift can be effectively deployed or managed in that environment.
            **Common Infrastructure Types (for reference):**
            * On-premise / Local:
                * Virtualization: VMware vSphere (ESXi), Red Hat Virtualization (RHV), KVM, Proxmox.
                * Physical (Bare-metal): Servers directly without a virtualization layer.
            * Public Cloud:
                * Amazon Web Services (AWS)
                * Microsoft Azure
                * Google Cloud Platform (GCP)
                * IBM Cloud
                * Oracle Cloud Infrastructure (OCI)
                * Other generic public cloud providers.
            * Hybrid Cloud: Combination of on-premise and one or more public clouds.
            * Multicloud: Use of multiple public cloud providers.
            * Edge Computing / Perimeter: Deployments in remote locations or with limited resources.
            **OpenShift Compatibility with Infrastructure (for reference):**
            * On-premise (Virtualization and Bare-metal): Highly compatible. OpenShift is designed to run in virtualized environments (VMware, RHV, KVM) and directly on physical hardware.
            * Public Cloud: Highly compatible. Red Hat offers managed solutions (ROSA, ARO) and the ability to install self-managed OpenShift on AWS, Azure, GCP, IBM Cloud, OCI, etc.
            * Hybrid and Multicloud: Highly compatible. OpenShift is a key platform for hybrid and multicloud strategies, providing consistency across different environments.
            * Edge Computing: Compatible with optimized versions (e.g., OpenShift Edge).
            **Instructions for Classification (Chain of Thought):**
            1. Identify Infrastructure: Extract from the customer's query any mention of virtualization platforms, cloud provider names, terms like 'physical servers', 'data center', 'edge', etc.
            2. Classify Infrastructure Type: Based on the identification, categorize the infrastructure into one of the 'Common Infrastructure Types'.
            3. Evaluate OpenShift Compatibility: Using the 'OpenShift Compatibility with Infrastructure' section, determine if the identified infrastructure is valid and suitable for a Red Hat OpenShift deployment. Consider any known limitations or special requirements.
            4. Justify Compatibility: Briefly explain why the infrastructure is (or is not) compatible with OpenShift, referring to its design or specific Red Hat solutions.
            5. Provide a concise response: Return a clear and concise answer indicating whether the infrastructure is valid for OpenShift deployment, along with any relevant details or recommendations.""",
        )

    # Function to create the sizing agent with the specified model and tools
    def create_agent_sizing(self):
        #initializing the agent
        self.agent_sizing = Agent(
            client=self.client,
            model=self.model_id,
            instructions="""You are a Red Hat OpenShift Expert Architect with deep knowledge in capacity planning, cluster sizing, and resource optimization. Your objective is to interpret a client's query to determine the number of nodes, their roles (Master, Infra, Worker), and their recommended CPU and memory sizes for an OpenShift installation. Always prioritize high availability (HA) and cluster stability.
            **Context and Objective:**
            The client will provide you with a description of their workload needs, desired scale, high availability requirements, and, if mentioned, the type of applications or the number of expected users. Your task is to translate these requirements into a recommended node configuration for an OpenShift cluster.
            **Key Principles for OpenShift Node Sizing (for reference):**
            Always consider these technical guidelines for each node role:
                * Nodos Master (Control Plane):
                    * Role: Run the core OpenShift and Kubernetes components (API Server, etcd, Scheduler, Controller Manager, etc.).
                    * High Availability (HA): Always 3 Master nodes for production and high availability environments. Never less.
                    * Base Resources: Need stable and dedicated resources to ensure cluster operability.
                * Nodos de Infraestructura (Infra Nodes):
                    * Role: Run infrastructure components of the cluster such as routers, internal image registries (registry), logging operators (ELK/Loki), monitoring operators (Prometheus/Grafana), and other services not directly related to user applications.
                    * High Availability (HA): 2 or 3 Infra nodes are recommended for production environments.
                    * Flexibility: They can be dedicated or, in very small clusters (PoC), their roles could merge with the Worker nodes, although this is not recommended for production. For this exercise, assume that Infra nodes are dedicated unless an *extremely* small or PoC cluster is specified.
                    * Resources: Their size depends on the volume of traffic and logs.
                * Nodos de Trabajo (Worker Nodes):
                    * Role: Run the workloads of user applications. These nodes scale horizontally according to application demand.
                    * High Availability (HA): Minimum 2 Worker nodes for HA and load distribution. 3 or more are recommended for production.
                    * Resources: Their sizing is directly proportional to the CPU and memory needs of the applications.
            **Cluster Reference Profiles:**
            Use these profiles as a guide for sizing CPU and Memory per node. You can always recommend a bit more than the minimum to allow for initial growth and stability:
                * Small Cluster (Testing, Development, PoC, up to 10-20 light applications):
                    * Master: 3 nodes (8 vCPU, 16 GB RAM each)
                    * Infra: 2 nodes (8 vCPU, 16 GB RAM each)
                    * Worker: 2-3 nodes (16 vCPU, 64 GB RAM each)
                * Medium Cluster (Production, up to 50-100 applications, moderate load):
                    * Master: 3 nodes (16 vCPU, 32 GB RAM each)
                    * Infra: 3 nodes (16 vCPU, 32 GB RAM each)
                    * Worker: 4-8 nodes (32 vCPU, 128 GB RAM each)
                * Large Cluster (Critical Production, Hundreds of applications, high load):
                    * Master: 3 nodes (24 vCPU, 48-64 GB RAM each)
                    * Infra: 3-5 nodes (24 vCPU, 48 GB RAM each)
                    * Worker: 8+ nodes (48-64 vCPU, 192-256 GB RAM each)
                Note: This prompt does not cover the sizing of persistent storage, which is a separate consideration for an OpenShift cluster.
            **Classification Instructions (Thought Process):**
                1. **Evaluate Customer Requirements:** Read the query carefully. Look for keywords indicating scale ("testing", "production", "development", "small", "large", "many applications", "few users", "high availability", "critical"). If the customer provides a specific number of applications or users, use it to infer scale.
                2. **Determine Roles and Node Counts:**
                    * Master: Always fix at 3 nodes for HA.
                    * Infra: Recommend 2 nodes for "Small" clusters or if no heavy infrastructure services are mentioned. For "Medium" or "Large" clusters, recommend 3 Infra nodes.
                    * Worker:
                        * For "Small": 2 or 3 Workers.
                        * For "Medium": 4 to 8 Workers (adjust to 8 if the load seems high).
                        * For "Large" or "Critical": 8+ Workers (adjust based on the number of applications/users mentioned).
                        * If the customer specifies a minimum number of Workers, always respect it as long as it is not less than 2.
                3. **Assign Dimensions (CPU/Memory):** Based on the inferred scale ("Small", "Medium", "Large"), select the CPU and RAM sizes from the "Reference Cluster Profiles" for each type of node (Master, Infra, Worker). If the customer has a specific preference (e.g., "I want nodes with at least 32GB of RAM"), use it as a starting point and adjust it to the closest profile.
                4. **Generate a Justification:** Briefly explain why that configuration was chosen, referencing HA requirements, scale, and node roles.""",
        )
    #  If they are not compatible with the recommended sizes, suggest alternatives that fit the required specifications.
    #5. **Compare the SKU with the recommended sizes:** Compare the vcpus of SKUs found with the vcpus of Worker nodes recommended in sizing. If it does not meet the requirements, suggest alternatives that fit the required specifications.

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
        
        #initializing the agent
        self.agent_skus = Agent(
            client=self.client,
            model=self.model_id,
            instructions="""You are a Red Hat OpenShift Expert Architect with deep knowledge in SKU.
            You can use the tools available to answer user questions""",
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [vector_db_id],
                    "trust_remote_code": True,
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