# AgentLoop 模块总结

## 概述

AgentLoop 是 verl 框架中用于**异步推理生成**的核心模块，支持单轮对话、多轮工具调用、多模态输入等场景。该模块负责管理推理服务器集群，并通过负载均衡和会话粘滞机制高效地生成训练所需的序列数据。

---

## 核心架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      AgentLoopManager                           │
│  ┌─────────────────┐  ┌──────────────────┐  ┌───────────────┐  │
│  │ RolloutReplicas │  │ GlobalLoadBalancer│  │ AgentLoopWorkers│ │
│  │  (推理服务器集群) │  │   (负载均衡器)    │  │   (执行引擎)    │ │
│  └────────┬────────┘  └────────┬─────────┘  └───────┬───────┘  │
└───────────┼────────────────────┼────────────────────┼──────────┘
            │                    │                    │
            ▼                    ▼                    ▼
    ┌───────────────┐    ┌──────────────┐    ┌─────────────────┐
    │ vLLM / SGLang │    │ Sticky Session│    │ AgentLoopBase   │
    │   推理引擎     │    │  + In-flight  │    │ ├─SingleTurn    │
    └───────────────┘    │  Load Balance │    │ ├─ToolAgent     │
                         └──────────────┘    │ └─DiffusionAgent │
                                             └─────────────────┘
```

---

## 核心组件

### 1. AgentLoopManager

**位置**: `agent_loop.py:1048-1280`

**职责**: 管理整个 AgentLoop 生命周期的顶层管理器

**核心属性**:
- `rollout_replicas`: 推理服务器副本列表
- `server_addresses`: HTTP 端点列表（对外）
- `server_handles`: Ray Actor 引用列表（对内）
- `global_load_balancer`: 全局负载均衡器
- `agent_loop_workers`: 工作进程列表

**生命周期**:
```python
await AgentLoopManager.create(config, worker_group, ...)
    ├── _initialize_llm_servers()      # 初始化推理服务器
    ├── _init_global_load_balancer()   # 初始化负载均衡器
    └── _init_agent_loop_workers()     # 初始化工作进程
```

---

### 2. GlobalRequestLoadBalancer

**位置**: `agent_loop.py:89-128`

**职责**: 全局负载均衡，实现会话粘滞和在途请求负载均衡

**核心机制**:
```python
# 数据结构
_inflight_requests: dict[str, int]   # server_id -> 在途请求数
_request_id_to_server: LRUCache      # request_id -> server_id 映射

# 获取服务器
def acquire_server(request_id):
    if request_id in _request_id_to_server:
        # 会话粘滞：多轮对话返回同一服务器
        return _request_id_to_server[request_id]
    else:
        # 负载均衡：选择最少负载服务器
        return min(_inflight_requests, key=count)
```

**为什么需要 Sticky Session**:
- 多轮对话场景中，KV Cache 保存在推理服务器本地内存
- 如果后续请求路由到不同服务器，需要重新计算 prefix，浪费资源且延迟增加

---

### 3. AgentLoopWorker

**位置**: `agent_loop.py:471-1024`

**职责**: 执行实际的 AgentLoop 逻辑，处理批量请求

**核心流程**:
```python
async def generate_sequences(batch: DataProto):
    # 1. 准备采样参数
    sampling_params = {...}
    
    # 2. 并发执行每个样本的 agent loop
    tasks = [self._run_agent_loop(...) for sample in batch]
    outputs = await asyncio.gather(*tasks)
    
    # 3. 后处理（padding、batch 合并）
    return self._postprocess(outputs)
```

---

### 4. AgentLoopBase (抽象基类)

**位置**: `agent_loop.py:315-449`

**职责**: 定义 Agent Loop 的统一接口

**子类实现**:

| 类名 | 注册名 | 用途 |
|------|--------|------|
| `SingleTurnAgentLoop` | `single_turn_agent` | 单轮对话生成 |
| `DiffusionSingleTurnAgentLoop` | `diffusion_single_turn_agent` | 扩散模型生成 |
| `ToolAgentLoop` | `tool_agent` | 多轮工具调用 |

---

## Agent Loop 类型详解

### SingleTurnAgentLoop

**位置**: `single_turn_agent_loop.py`

**流程**:
```
Messages → Chat Template → Tokenize → LLM Generate → Output
```

**特点**: 最简单的单轮对话，无状态维护

---

### ToolAgentLoop

**位置**: `tool_agent_loop.py`

**状态机**:
```
          ┌──────────────────────────────────────────┐
          │                                          │
          ▼                                          │
    ┌─────────┐    ┌────────────┐    ┌──────────────┴─┐
    │ PENDING │───▶│ GENERATING │───▶│ PROCESSING_TOOLS│
    └─────────┘    └─────┬──────┘    └───────┬────────┘
                        │                   │
                        │                   ▼
                        │           ┌──────────────┐
                        └──────────▶│  TERMINATED  │
                                    └──────────────┘
                        │
                        ▼ (如有交互)
                  ┌─────────────┐
                  │ INTERACTING │
                  └──────┬──────┘
                         │
                         ▼
                   ┌───────────┐
                   │ GENERATING│
                   └───────────┘
```

**状态说明**:
- `PENDING`: 初始化 prompt，准备生成
- `GENERATING`: 调用 LLM 生成响应
- `PROCESSING_TOOLS`: 执行工具调用，处理工具响应
- `INTERACTING`: 与外部交互系统通信（如环境反馈）
- `TERMINATED`: 终止状态

**关键特性**:
- 支持多轮工具调用（`max_user_turns`, `max_assistant_turns`）
- 支持并行工具调用（`max_parallel_calls`）
- 支持多模态工具返回（图像、视频）
- 工具响应会被添加到 prompt，但 `response_mask=0`

---

### DiffusionAgentLoop

**位置**: `diffusion_agent_loop.py`

**特点**: 专门用于扩散模型（如图像/视频生成）

**输出**: `DiffusionAgentLoopOutput`
- `response_diffusion_output`: 生成的图像/视频 tensor
- `response_logprobs`: 去噪过程中的 log probabilities

---

## Tool Parser 系统

**位置**: `tool_parser.py`

**职责**: 从 LLM 输出中解析工具调用

**支持的格式**:

| Parser | 注册名 | 模型 |
|--------|--------|------|
| `HermesToolParser` | `hermes` | 通用 Hermes 格式 |
| `GptOssToolParser` | `gpt-oss` | OpenAI GPT-OSS 格式 |
| `Qwen3XMLToolParser` | `qwen3_coder` | Qwen3 Coder XML 格式 |

**解析示例** (Hermes 格式):
```python
# LLM 输出
"Let me check the weather.umentos_tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}untos_tool_call"

# 解析结果
FunctionCall(name="get_weather", arguments='{"city": "Beijing"}')
```

---

## 辅助模块

### AsyncLLMServerManager

**位置**: `agent_loop.py:138-208`

**职责**: 封装 LLM 服务器调用逻辑

```python
async def generate(request_id, prompt_ids, sampling_params, ...):
    server_id, server = await self._acquire_server(request_id)
    try:
        output = await server.generate.remote(...)
        return output
    finally:
        self._release_server(server_id)  # Fire-and-forget
```

### Prometheus 集成

**位置**: `prometheus_utils.py`

**职责**: 更新 Prometheus 配置以监控推理服务器

---

## 数据结构

### AgentLoopOutput

```python
class AgentLoopOutput(BaseModel):
    prompt_ids: list[int]           # Prompt token IDs
    response_ids: list[int]         # Response token IDs（含工具响应）
    response_mask: list[int]        # 1=LLM生成, 0=工具响应
    response_logprobs: list[float]  # Log probabilities
    multi_modal_data: dict          # 多模态数据
    reward_score: float             # 奖励分数
    num_turns: int                  # 对话轮数
    metrics: AgentLoopMetrics       # 性能指标
```

### _InternalAgentLoopOutput

在 AgentLoopOutput 基础上增加 padding 后的 tensor 字段：
- `input_ids`: `[prompt_ids, response_ids]` 拼接
- `attention_mask`: padding mask
- `position_ids`: 位置编码
- `teacher_logprobs`, `teacher_ids`: 蒸馏相关

---

## 关键配置

### RolloutConfig 关键字段

| 字段 | 说明 | 默认值 |
|------|------|--------|
| `prompt_length` | Prompt 最大长度 | 512 |
| `response_length` | Response 最大长度 | 512 |
| `tensor_model_parallel_size` | TP 大小 | 2 |
| `data_parallel_size` | DP 大小 | 1 |
| `agent.num_workers` | AgentLoopWorker 数量 | 8 |
| `multi_turn.max_user_turns` | 最大用户轮数 | None |
| `multi_turn.max_assistant_turns` | 最大助手轮数 | None |

---

## 典型使用流程

```python
# 1. 创建 AgentLoopManager
manager = await AgentLoopManager.create(
    config=config,
    worker_group=trainer.worker_group,  # hybrid mode
)

# 2. 准备输入数据
batch = DataProto.from_dict({
    "raw_prompt": [...],  # List[dict] 对话消息
    "extra_info": {...},  # 工具配置等
})

# 3. 生成序列
output = await manager.generate_sequences(batch)

# 4. 输出包含训练所需数据
# - output.batch["prompts"]: [bsz, prompt_len]
# - output.batch["responses"]: [bsz, response_len]
# - output.batch["response_mask"]: [bsz, response_len]
# - output.batch["rm_scores"]: [bsz, 1]
```

---

## 设计亮点

1. **异步并发**: 全程使用 `asyncio`，支持高并发推理请求
2. **会话粘滞**: 确保多轮对话路由到同一服务器，利用 KV Cache
3. **负载均衡**: 基于在途请求数的动态负载均衡
4. **模块化**: AgentLoopBase 抽象使不同场景易于扩展
5. **工具系统**: 灵活的工具解析和执行框架
6. **蒸馏支持**: 原生支持 teacher model 蒸馏场景
7. **多模态**: 支持图像、视频等多模态输入输出