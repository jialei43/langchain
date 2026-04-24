from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv('DASHSCOPE_API_KEY')
base_url = os.getenv('DASHSCOPE_URL')

# --- 配置部分 ---
os.environ["DASHSCOPE_API_KEY"] = api_key
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"明天是晴天，温度为 25 摄氏度， {city}!"

model = init_chat_model(
    model="qwen-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="你是一个帮助查询天气的助手。",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "明天北京的天气如何？"}]}
)
print(result["messages"][-1].content_blocks)
