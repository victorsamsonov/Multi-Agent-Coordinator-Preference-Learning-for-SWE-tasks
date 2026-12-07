"""Run a remote OpenHands worker and save its conversation history."""
import argparse
import json
import os
from pathlib import Path

from openhands.sdk import LLM, Agent, Conversation, Tool, Workspace
from openhands.sdk.conversation.response_utils import get_agent_final_response
from openhands.tools.terminal import TerminalTool
from openhands.tools.file_editor import FileEditorTool
from pydantic import SecretStr

p = argparse.ArgumentParser()
p.add_argument("--state", type=Path, required=True)
args = p.parse_args()

state = json.loads(args.state.read_text(encoding="utf-8"))

llm = LLM(
    model=os.environ["CLOUD_MODEL"],
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    base_url="https://openrouter.ai/api/v1",
)

agent = Agent(
    llm=llm,
    tools=[
        Tool(name=TerminalTool.name),
        Tool(name=FileEditorTool.name),
    ],
)

workspace = Workspace(
    host=state["host"],
    api_key=state["api_key"],
    working_dir=state["workspace"],
)

conversation = Conversation(agent=agent, workspace=workspace)

try:
    conversation.send_message(
        "Inspect the current directory and list its top-level files. "
        "Do not edit anything or install dependencies. "
        "Report the working directory."
    )
    conversation.run()

    events = list(conversation.state.events)

    trace = {
        "instance_id": state["instance_id"],
        "base_commit": state["base_commit"],
        "model": os.environ["CLOUD_MODEL"],
        "final_response": get_agent_final_response(events),
        "events": [
            event.model_dump(mode="json")
            for event in events
        ],
    }

    traces_dir = Path("traces")
    traces_dir.mkdir(parents=True, exist_ok=True)

    trace_path = traces_dir / f"{state['instance_id']}.json"
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Conversation history saved to: {trace_path}")

finally:
    conversation.close()