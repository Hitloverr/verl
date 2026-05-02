# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Generator, TypedDict

import ray
import torch

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.utils.distributed import initialize_global_process_group_ray
from verl.utils.import_utils import import_external_libs
from verl.utils.ray_utils import auto_await
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.rollout import BaseRollout, RolloutReplica, get_rollout_class


class TensorMeta(TypedDict):
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int


class CheckpointEngineRegistry:
    """Checkpoint engine registry.
    检查点引擎注册表，管理所有可用的通信后端（如 nccl、nixl 等）。
    通过装饰器 @CheckpointEngineRegistry.register("backend_name") 注册引擎类。
    """

    _registry: dict[str, type["CheckpointEngine"]] = {}

    def register(backend: str):
        """Register a checkpoint engine.
        注册一个检查点引擎，作为类装饰器使用。

        Args:
            backend: The backend of the checkpoint engine. 通信后端名称，如 "nccl"、"nixl"
        """

        def wrapper(cls: type["CheckpointEngine"]):
            CheckpointEngineRegistry._registry[backend] = cls
            return cls

        return wrapper

    @classmethod
    def get(cls, backend: str) -> type["CheckpointEngine"]:
        """Get the checkpoint engine class.
        根据后端名称获取已注册的引擎类。

        Args:
            backend: The backend of the checkpoint engine. 通信后端名称

        Returns:
            The checkpoint engine class. 对应的引擎类
        """
        return cls._registry[backend]

    @classmethod
    def new(cls, backend: str, *args, **kwargs) -> "CheckpointEngine":
        """Create a new checkpoint engine instance.
        创建检查点引擎实例。

        Args:
            backend: The backend of the checkpoint engine. 通信后端名称
            *args: Variable length argument pass to the checkpoint engine constructor.
            **kwargs: Arbitrary keyword arguments pass to the checkpoint engine constructor.

        Returns:
            A new checkpoint engine instance. 新创建的引擎实例
        """
        if backend not in cls._registry:
            raise ValueError(f"Checkpoint engine {backend} not registered")
        return cls._registry[backend](*args, **kwargs)


class CheckpointEngine(ABC):
    """CheckpointEngine is an abstraction to transfer weights from trainer to rollout.
    检查点引擎抽象基类，定义了权重从训练端传输到推理端的统一接口。

    核心生命周期：prepare → init_process_group → send/receive_weights → finalize

    In trainer process:
    >>> trainer = EngineRegistry.new(...) # FSDP, Megatron, VeOmni, TorchTitan, ...
    >>> engine = CheckpointEngine.new(...) # NCCLCheckpointEngine, NIXLCheckpointEngine, ...
    >>> await engine.send_weights(trainer.get_per_tensor_param())

    In rollout process:
    >>> engine = CheckpointEngine.new(...)
    >>> server_adapter = ServerAdapter()
    >>> await server_adapter.update_weights(engine.get_weights()) # update weights via cuda ipc
    """

    @abstractmethod
    def prepare(self) -> dict[str, Any]:
        """Prepare checkpoint engine before each step send_weights/receive_weights.
        在每次权重传输前准备引擎资源。

        1. Allocate weight bucket. 分配权重桶（send_buf 和 recv_buf）
        2. [Optional] Register weight bucket for RDMA. 可选：注册 RDMA 内存
        3. Return metadata to build communication topology: master ip:port, register RDMA description, etc.
           返回通信元数据：master IP:端口、RDMA 注册信息等

        Args:
            worker_group: The worker group that the checkpoint engine will be used.

        Returns:
            A dictionary that contains the metadata of the worker group.
            包含 worker 通信元数据的字典
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def build_topology(
        cls, trainer_world_size: int, rollout_world_size: int, metadata: list[dict]
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        """Build communication topology between all workers.
        构建 trainer 和 rollout 之间的通信拓扑（谁和谁通信、rank 分配等）。

        Args:
            trainer_world_size: The world size of the trainer worker group. 训练端 worker 数量
            rollout_world_size: The world size of the rollout replica. 推理端 worker 数量
            metadata: A list of metadata `prepare` from all workers. 所有 worker 的 prepare 返回值

        Returns:
            A tuple of two dictionaries that contains the communication topology for trainer and rollout worker group.
            返回两个字典，分别为 trainer 和 rollout 的 init_process_group 参数。
            Each dict value should be a list argument equal to the world size of the worker group to dispatch to
            `init_process_group`.

            ```
            world_size = rollout.world_size + trainer.world_size
            kwargs = {
                "rank": list(range(world_size)),
                "world_size": [world_size] * world_size,
                "master_metadata": [metadata[0]] * world_size,
            }
            ```
        """
        raise NotImplementedError

    @abstractmethod
    def init_process_group(self, **kwargs):
        """Init process group for checkpoint engine.
        初始化通信组，建立 trainer 和 rollout 之间的实际通信连接。

        Args:
            **kwargs: Keyword arguments from `build_topology`. 由 build_topology 生成的参数
        """
        raise NotImplementedError

    @abstractmethod
    def finalize(self):
        """Finalize checkpoint engine after each step send_weights/receive_weights.
        在权重传输完成后清理资源。

        1. Free weight bucket. 释放权重桶（send_buf 和 recv_buf）
        1. [Optional] Deregister weight bucket for RDMA. 可选：取消 RDMA 内存注册
        2. [Optional] Destroy process group. 可选：销毁通信组
        """
        raise NotImplementedError

    @abstractmethod
    async def send_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None]):
        """Send the weights of the model.
        发送模型权重（训练端调用），将权重按分桶方式逐桶发送。

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
            权重生成器，逐个产出 (参数名, 张量) 元组
        """
        raise NotImplementedError

    @abstractmethod
    async def receive_weights(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.
        接收模型权重（推理端调用），从通信对端逐桶接收权重。

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
            逐个产出 (参数名, 张量) 元组
        """
        raise NotImplementedError


class CheckpointEngineWithCache(CheckpointEngine):
    """Checkpoint engine with local cache: shm, disk, etc. This allow to synchronize weights without interrupting
    rollout ongoing requests (partial rollout). After requests exhausted, rollout can get weights from local cache.
    带本地缓存的检查点引擎，支持在不中断推理请求的情况下同步权重（部分 rollout）。
    推理请求处理完毕后，从本地缓存获取最新权重。

    Laminar: https://arxiv.org/abs/2510.12633
    """

    @abstractmethod
    async def get_weights(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get the weights of the model from local cache.
        从本地缓存获取模型权重。

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        raise NotImplementedError


@CheckpointEngineRegistry.register("naive")
class ColocatedCheckpointEngine(CheckpointEngine):
    """Checkpoint engine for trainer and rollout colocated on same GPU.
    共置模式的检查点引擎，训练和推理在同一 GPU 上运行，无需跨进程通信。
    send_weights 只是暂存权重引用，receive_weights 直接从同一进程内存读取。

    In trainer process:
    >>> engine = ColocatedCheckpointEngine()
    >>> trainer = Trainer()
    >>> server_adapter = ServerAdapter()
    >>> engine.send_weights(trainer.get_per_tensor_param())
    >>> server_adapter.update_weights(engine.receive_weights())
    """

    def __init__(self, bucket_size: int, is_master: bool = False) -> None:
        self.bucket_size = bucket_size
        self.is_master = is_master

    def prepare(self):
        raise NotImplementedError

    def init_process_group(self, **kwargs):
        raise NotImplementedError

    def finalize(self):
        raise NotImplementedError

    @classmethod
    def build_topology(cls, *args, **kwargs):
        raise NotImplementedError

    def send_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None]):
        """Send the weights of the model.
        暂存权重生成器引用，不做实际传输（同进程内直接共享内存）。

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        self.weights = weights

    def receive_weights(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.
        从暂存的引用中逐个产出权重张量（同进程内，零拷贝）。

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        yield from self.weights
        self.weights = None


class CheckpointEngineWorker(Worker):
    """CheckpointEngineWorker colocated with inference engine's WorkerProc on same GPU.
    检查点引擎 Worker，与推理引擎的 WorkerProc 共置在同一 GPU 上。
    在推理端进程中运行，接收训练端传来的权重并更新推理模型。

    Args:
        rollout_config: The rollout configuration. 推理配置
        model_config: The model configuration. 模型配置
        server_adapter: The server adapter to update weights. 推理服务适配器（vLLM/SGLang 等）
    """

    def __init__(
        self,
        rollout_config: RolloutConfig,
        model_config: HFModelConfig,
        server_adapter: BaseRollout = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self.rollout_config = rollout_config
        self.model_config = model_config

        self.server_adapter: BaseRollout = server_adapter
        backend = self.rollout_config.checkpoint_engine.backend
        # 将 MB 转换为字节作为分桶大小
        bucket_size = self.rollout_config.checkpoint_engine.update_weights_bucket_megabytes << 20
        engine_kwargs = self.rollout_config.checkpoint_engine.engine_kwargs.get(backend, {})
        # If custom_backend_module is set, import it so plugins can register
        # in CheckpointEngineRegistry before the backend is instantiated.
        # 如果设置了自定义后端模块，先导入以便插件在实例化前注册到注册表
        import_external_libs(self.rollout_config.checkpoint_engine.custom_backend_module or None)
        self.checkpoint_engine: CheckpointEngine = CheckpointEngineRegistry.new(
            backend, bucket_size=bucket_size, **engine_kwargs
        )
        self.extra_rollout_args = args
        self.extra_rollout_kwargs = kwargs
        # 如果没有传入 server_adapter，则根据配置自动创建推理服务适配器
        if self.server_adapter is None:
            self.server_adapter = get_rollout_class(self.rollout_config.name, self.rollout_config.mode)(
                *self.extra_rollout_args,
                config=self.rollout_config,
                model_config=self.model_config,
                device_mesh=None,
                **self.extra_rollout_kwargs,
            )
        # sglang and trt-llm need device_mesh for internal communication
        # sglang 和 trt-llm 需要 device_mesh 进行内部通信
        initialize_global_process_group_ray(timeout_second=None, backend="cpu:gloo")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None):
        """接收权重并更新推理模型。
        流程：checkpoint_engine.receive_weights() -> server_adapter.update_weights()
        即：从通信引擎获取权重张量，再通过 CUDA IPC 加载到推理模型中。
        """
        weights = self.checkpoint_engine.receive_weights()
        await self.server_adapter.update_weights(weights, global_steps=global_steps)

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        """执行检查点引擎的指定方法（如 prepare、finalize 等）。
        通过反射调用 checkpoint_engine 的方法，由 Manager 远程调度。
        """
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_replica_rank(self) -> int:
        """Get replica rank from the underlying rollout server adapter.
        获取当前 worker 在副本中的 rank。
        """
        return self.server_adapter.replica_rank

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def is_leader_rank(self) -> bool:
        """Get leader rank flag from the underlying rollout server adapter.
        判断当前 worker 是否为副本中的 leader rank。
        """
        return self.server_adapter.is_leader_rank


_worker_cls = ray.remote(CheckpointEngineWorker)


class CheckpointEngineManager:
    """Checkpoint engine manager to coordinate weight synchronization between trainer and rollout replicas.

    权重同步管理器，协调训练端和推理端之间的权重传输。
    核心理念：训练端产生权重，通过 checkpoint engine 传输到推理端（rollout），实现模型参数的实时同步。

    - ME: model engine, FSDP, MCore, VeOmni, export full tensor generator `get_per_tensor_param`
      ME（模型引擎）：FSDP、Megatron-Core、VeOmni 等，负责导出完整参数张量
    - CE: checkpoint engine, NCCL, NIXL, etc
      CE（检查点引擎）：NCCL、NIXL 等，负责实际的权重传输

    In trainer, model engine and checkpoint engine are in same process.
    训练端：模型引擎和检查点引擎在同一进程中，直接通过内存访问获取权重。
    In rollout, checkpoint engine and rollout worker are in separate process, update weights via cuda ipc.
    推理端：检查点引擎和 rollout worker 在不同进程中，通过 CUDA IPC（进程间通信）更新权重。

    架构图 Architecture Diagram：
    ```
    ┌────────┬────────┬─────┬────────┐         ┌───────────────────┬───────────────────┐
    │ ┌────┐ │ ┌────┐ │     │ ┌────┐ │         │     Replica 0     │     Replica 1     │
    │ │ ME0│ │ │ ME1│ │     │ │ MEn│ │         ├────┬────┬────┬────┼────┬────┬────┬────┤
    │ └──┬─┘ │ └────┘ │ ... │ └────┘ │         │ 0  │ 1  │ 2  │ 3  │ 0  │ 1  │ 2  │ 3  │
    │    v   |        |     |        |         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
    | ┌──┴─┐ │ ┌────┐ │     │ ┌────┐ │            ^    ^    ^   cuda ipc   ^    ^    ^
    │ │ CE │ │ │ CE │ │     │ │ CE │ │         ┌──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┐
    │ └──┬─┘ │ └────┘ │     │ └────┘ │         │ CE │ CE │ CE │ CE │ CE │ CE │ CE │ CE |
    └────┼───┴────────┴─────┴────────┘         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
         v                                        |    |    |    |    |    |    |    |
         └─────────────(nccl/nixl/..)─────────────┴────┴────┴────┴────┴────┴────┴────┘
    ```
    左侧为训练端（Trainer），右侧为推理端（Rollout Replicas）。
    ME 通过 get_per_tensor_param 导出权重，CE 通过 NCCL/NIXL 等通信库传输到推理端。

    Args:
        config: The checkpoint engine config. 检查点引擎配置（backend、bucket_size 等）
        trainer: The trainer worker group. 训练端的 RayWorkerGroup
        replicas: The list of rollout replicas. 推理端的副本列表，每个副本包含多个 worker
    """

    def __init__(
        self,
        config: CheckpointEngineConfig,
        trainer: RayWorkerGroup,
        replicas: list[RolloutReplica],
    ) -> None:
        self.config = config
        self.backend = config.backend  # 通信后端：nccl, nixl, mooncake, hccl, naive
        import_external_libs(self.config.custom_backend_module or None)
        self.backend_cls = CheckpointEngineRegistry.get(config.backend)  # 从注册表获取引擎类
        self.trainer = trainer  # 训练端 worker group
        self.replicas = replicas  # 推理端副本列表

    def build_process_group(self, rollout: RayWorkerGroup):
        """Build process group for trainer and rollout replicas.
        建立训练端和推理端之间的通信组（process group），这是权重传输的前置步骤。

        流程 Steps：
        1. prepare - 每个 worker 分配缓冲区、注册内存，返回元数据（IP、端口等）
        2. build_topology - 根据元数据构建通信拓扑（谁和谁通信）
        3. init_process_group - 初始化通信组，建立实际连接
        """
        trainer = self.trainer

        # 1. prepare all workers
        # 步骤1：准备所有 worker，分配 send_buf 和 recv_buf，返回通信元数据
        # metadata 包含：master IP、端口、RDMA 注册信息等
        metadata = ray.get(
            trainer.execute_checkpoint_engine(["prepare"] * trainer.world_size) # 让所有worker都执行这些方法
            + rollout.execute_checkpoint_engine(["prepare"] * rollout.world_size)
        )

        # 2. build communication topology between all workers
        # 步骤2：构建通信拓扑
        # 不同引擎的拓扑策略不同：
        # - NCCL: rank 0 broadcast 给所有 rollout workers
        # - NIXL: 链式传输，trainer_rank0 → rollout_rank1 → rollout_rank2 → ...
        trainer_kwargs, rollout_kwargs = self.backend_cls.build_topology(
            trainer.world_size, rollout.world_size, metadata
        )
        for k, v in trainer_kwargs.items():
            assert len(v) == trainer.world_size, f"trainer_kwargs[{k}] must have length of {trainer.world_size}"
        for k, v in rollout_kwargs.items():
            assert len(v) == rollout.world_size, f"rollout_kwargs[{k}] must have length of {rollout_world_size}"

        trainer_kwargs["method"] = ["init_process_group"] * trainer.world_size
        rollout_kwargs["method"] = ["init_process_group"] * rollout.world_size

        # 3. init process group between all workers
        # 步骤3：初始化通信组，trainer 和 rollout 各 worker 建立连接，等待 barrier 同步
        ray.get(
            trainer.execute_checkpoint_engine(**trainer_kwargs) + rollout.execute_checkpoint_engine(**rollout_kwargs)
        )

    def add_replicas(self, replicas: list[RolloutReplica]):
        """Add rollout replicas to the manager for elastic scale up, will rebuild process group.
        添加推理端副本，用于弹性扩容（需重建通信组）。

        Args:
            replicas: The list of rollout replicas to add. 要添加的副本列表
        """
        self.replicas.extend(replicas)

    def remove_replicas(self, replicas: list[RolloutReplica]):
        """Remove rollout replicas from the manager for elastic scale down, will rebuild process group.
        移除推理端副本，用于弹性缩容（需重建通信组）。

        Args:
            replicas: The list of rollout replicas to remove. 要移除的副本列表
        """
        replicas_set = set(replicas)
        self.replicas = [r for r in self.replicas if r not in replicas_set]

    @auto_await
    async def sleep_replicas(self):
        """Sleep all rollout replicas: free weight and kv_cache device memory.
        让所有推理端副本进入休眠状态：释放权重和 KV cache 的显存。
        用于训练期间腾出显存给训练使用（GPU 显存复用）。
        """
        await asyncio.gather(*[r.sleep() for r in self.replicas])

    @auto_await
    async def wake_up_replicas(self):
        """Resume all rollout replicas: recover kv_cache and weights device memory.
        唤醒所有推理端副本：恢复 KV cache 和权重的显存。
        用于权重同步完成后恢复推理能力。
        """
        await asyncio.gather(*[r.wake_up() for r in self.replicas])

    @auto_await
    async def update_weights(self, global_steps: int = None):
        """Update weights from trainer to rollout replicas.
        将训练端的新权重同步到所有推理端副本。

        核心流程 Steps：
        0. naive 模式：训练和推理在同一 GPU，直接更新
        1. abort：中断推理端正在处理的请求（部分 rollout 场景）
        2. collect workers：收集所有推理端 worker
        3. sleep：释放 KV cache 显存
        4. build_process_group：建立通信组
        5. update_weights：执行权重传输（send_weights + receive_weights）
        6. finalize：销毁通信组，释放资源
        7. wake_up：恢复 KV cache 显存
        8. resume：恢复被中断的请求

        Args:
            global_steps: The global steps of the trainer. 当前训练步数，用于日志和监控
        """

        # 0. update weights for sync training with colocated trainer and rollout
        # 模式1：naive 后端，训练和推理在同一 GPU，直接更新无需复杂通信
        if self.backend == "naive":
            ray.get(self.trainer.update_weights(global_steps=global_steps))
            return

        # 1. abort and save all unfinished requests for partial rollout
        # 步骤1：中断所有正在处理的请求，保存状态以便恢复
        # 这样可以在不停止推理服务的情况下更新权重（部分 rollout）
        await asyncio.gather(*[r.abort_all_requests() for r in self.replicas])

        # 2. create a temporay worker group for all replicas
        # 步骤2：将所有副本的 worker 收集成一个临时的 RayWorkerGroup
        workers = []
        for replica in self.replicas:
            workers.extend(replica.workers)
        rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))
        trainer