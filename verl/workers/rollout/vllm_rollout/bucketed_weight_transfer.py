# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""

零拷贝（Zero-copy） 指数据在传输过程中不需要在内存之间复制，直接共享同一块物理内存。

传统方式 vs 零拷贝

传统方式（需要多次拷贝）：
┌─────────────┐    拷贝1    ┌─────────────┐    拷贝2    ┌─────────────┐
│ Sender GPU  │ ─────────► │  CPU 内存   │ ─────────► │ Receiver GPU│
│  原始数据    │            │  中间缓冲   │            │   目标数据   │
└─────────────┘            └─────────────┘            └─────────────┘

零拷贝（CUDA IPC）：
┌─────────────┐                              ┌─────────────┐
│ Sender GPU  │  ═══════ 共享同一块物理内存 ═══════► │ Receiver GPU│
│  原始数据    │        （只传指针/句柄）         │  直接访问    │
└─────────────┘                              └─────────────┘
本代码中的零拷贝

# Sender 端：reduce_tensor 生成"句柄"（指针信息），不拷贝数据
handle = reduce_tensor(buffer)  # 只序列化指针，不拷贝数据内容

# Receiver 端：rebuild_ipc 用句柄直接访问 Sender 的 GPU 内存
buffer = rebuild_ipc(handle, device_id)  # 直接映射，无数据拷贝
Receiver 拿到的 buffer 和 Sender 的 buffer 指向同一块物理 GPU 内存。

为什么能零拷贝？
CUDA IPC 利用 GPU 的统一内存寻址机制：

GPU 内存有全局唯一的物理地址
不同进程可以通过"句柄"获取这个地址的访问权限
只传递元数据（句柄），不传递数据本身
性能差异示例
假设传输 10GB 权重：

方式	拷贝次数	数据移动量	时间（假设 10GB/s 带宽）
传统方式	2次 (GPU→CPU→GPU)	20GB	~2秒
零拷贝	0次	~KB（仅元数据）	~毫秒
这就是为什么同机场景下 CUDA IPC 比网络传输快几十倍。



解决的是同机共置场景下actor和rollout进程间的权重传输，零拷贝IPC实现高效率
分桶式权重传输模块，通过 ZMQ + IPC（或共享内存回退）实现跨进程权重传输。


核心设计思想：
- 将大模型权重分成固定大小的"桶"进行传输，避免一次性传输大量数据导致内存溢出
- 支持 CUDA IPC（GPU 间零拷贝传输）和共享内存（NPU 兼容）两种传输方式
- 使用 ZMQ 作为消息队列进行进程间协调和元数据传输

工作流程：
1. Sender 初始化通信缓冲区，将权重打包到桶中
2. 通过 ZMQ 发送桶元数据（张量名称、形状、偏移量等）
3. Receiver 接收元数据，从缓冲区重建张量
4. 通过回调函数处理每个桶的权重

警告：不建议依赖 vllm 来运行此文件。
"""

import gc
import logging
import os
from multiprocessing import shared_memory
from typing import Callable, TypedDict

import torch
import zmq
from torch.multiprocessing.reductions import reduce_tensor

from verl.utils.device import get_device_id, get_device_name, get_torch_device

# 配置日志记录器
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class TensorMetadata(TypedDict):
    """张量元数据类型定义，用于描述传输中的每个权重张量。

    Attributes:
        name: 张量名称（对应模型参数名）
        shape: 张量形状
        dtype: 张量数据类型
        offset: 张量在缓冲区中的字节偏移量
    """
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int


# 复制自 https://github.com/vllm-project/vllm/blob/main/examples/offline_inference/rlhf_utils.py
def rebuild_ipc(handle: tuple[Callable, tuple], device_id: int | None = None) -> torch.Tensor:
    """从 PyTorch IPC 句柄重建 GPU 张量。

    用于 CUDA IPC 场景，接收方通过此函数访问发送方的 GPU 内存。
    这是跨进程共享 GPU 张量的关键步骤。

    Args:
        handle: PyTorch 张量的序列化句柄，包含重建张量所需的所有信息
        device_id: 目标设备 ID，用于处理不同进程使用不同 CUDA_VISIBLE_DEVICES 的情况

    Returns:
        重建后的 GPU 张量

    工作原理：
        - handle 由 reduce_tensor() 生成，包含指向原始张量的指针
        - 通过修改设备 ID 参数，可以将张量映射到正确的 GPU
        - 实现零拷贝的跨进程张量共享
    """
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        # 关键：修改设备 ID 为当前进程的设备 ID
        # 这是因为不同进程可能有不同的 CUDA_VISIBLE_DEVICES 设置
        # args[6] 是设备 ID 在序列化句柄中的位置
        list_args[6] = device_id
    buffer = func(*list_args)
    return buffer


def create_shared_memory(size: int, name: str):
    """创建或附加到共享内存段。

    用于共享内存传输模式（替代 CUDA IPC），主要用于 NPU 兼容场景。

    Args:
        size: 共享内存大小（字节）
        name: 共享内存名称（跨进程访问的唯一标识）

    Returns:
        SharedMemory 对象

    设计说明：
        - 如果共享内存已存在（可能是上次运行残留），则附加到它
        - 通过断言确保残留内存大小足够，否则报错
    """
    try:
        # 尝试创建新的共享内存
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        # 如果已存在，直接附加（可能是上次运行残留）
        shm = shared_memory.SharedMemory(name=name)
        # 确保残留内存大小足够，否则说明存在过时的内存段
        assert shm.size >= size, f"过时的共享内存段 '{name}'：期望 {size} 字节，实际 {shm.size} 字节"
    return shm


def rebuild_shared_memory(name: str, size: int, dtype=torch.uint8):
    """从共享内存重建张量。

    接收方使用此函数访问发送方创建的共享内存。

    Args:
        name: 共享内存名称
        size: 要读取的大小（字节）
        dtype: 张量数据类型，默认 uint8（原始字节）

    Returns:
        tuple: (张量, 共享内存对象)
        返回共享内存对象是为了后续正确释放资源
    """
    shm = shared_memory.SharedMemory(name=name)
    tensor = torch.frombuffer(shm.buf[:size], dtype=dtype)

    return tensor, shm


class BucketedWeightSender:
    """分桶式权重发送器。

    通过 ZMQ + IPC 将模型权重分桶发送给接收方。
    将权重张量打包到固定大小的通信缓冲区中，按桶发送。
    支持 CUDA IPC 和共享内存两种传输方式。

    使用场景：
        - RLHF/GRPO 训练中，Actor 进程将更新后的权重发送给 Rollout 进程
        - 分布式推理中，主进程将权重同步到工作进程

    工作流程：
        1. 初始化 ZMQ REQ socket 并绑定
        2. 创建通信缓冲区（CUDA IPC 或共享内存）
        3. 遍历权重，填充缓冲区
        4. 桶满时发送元数据，等待确认
        5. 清理资源

    Args:
        zmq_handle: ZMQ IPC socket 路径（如 "ipc:///tmp/rl-colocate-zmq-<uuid>.sock"）
        bucket_size_mb: 通信缓冲区大小（MB），默认 512MB
        use_shm: 是否使用共享内存替代 CUDA IPC（用于 NPU 兼容），默认 False
    """

    def __init__(
        self,
        zmq_handle: str,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.bucket_size_mb = bucket_size_mb
        # 将 MB 转换为字节数：左移 20 位 = 乘以 1024*1024
        self.bucket_size = int(bucket_size_mb) << 20
        self.use_shm = use_shm

        # 使用单例模式获取 ZMQ context
        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None

    async def async_send_weights(self, weights):
        """异步发送权重到接收方。

        将权重打包成桶并通过 ZMQ 发送。支持同步生成器和异步迭代器。

        Args:
            weights: 生成器或异步迭代器，产出 (name, tensor) 元组

        处理流程：
            1. 初始化 socket 和缓冲区
            2. 遍历权重，将每个张量拷贝到缓冲区
            3. 当缓冲区满时，发送桶元数据
            4. 接收方处理后发送确认
            5. 继续下一个桶，直到所有权重发送完毕
        """
        from verl.workers.rollout.utils import ensure_async_iterator

        try:
            self._init_socket()
            self._init_buffer()

            # 发送桶权重
            offset = 0  # 当前桶中的偏移量
            bucket_meta: dict[str, TensorMetadata] = {}  # 当前桶的元数据

            # 遍历权重生成器（支持同步和异步）
            async for name, weight in ensure_async_iterator(weights):
                # 关于精度转换的说明：
                # 模型参数通常是 fp32 全精度
                # 此处不强制转换精度的原因：
                # 1. 某些参数（如 MoE gate）必须保持 fp32 精度
                # 2. 如果 rollout 端是 bf16，应该在接收端按需转换
                # 3. 强制转换会增加权重传输量
                # 详见 vermouth1992 的注释

                # 检查当前桶是否能容纳此权重，如果满了则发送当前桶
                if offset + weight.nbytes > self.bucket_size:
                    # 同步 GPU 确保所有拷贝操作完成
                    get_torch_device().synchronize()
                    # 发送桶元数据，is_last=False 表示还有更多数据
                    self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": False})
                    # 等待接收方确认
                    self.socket.recv()
                    # 重置桶状态
                    bucket_meta = {}
                    offset = 0

                # 确保单个权重能放入桶中（目前不支持分片）
                # TODO: 将 embedding 层权重切片分块传输
                assert offset + weight.nbytes <= self.bucket_size, (
                    f"权重 {name}({weight.shape}, {weight.dtype}) 太大，无法放入桶中。"
                    f"请增加 rollout.update_weights_bucket_megabytes({self.bucket_size_mb} MB)。"
                )

                # 记录此权重在桶中的元数据
                bucket_meta[name] = {
                    "name": name,
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": offset,
                }
                # 将权重拷贝到缓冲区：
                # 1. 展平为一维
                # 2. 视图为 uint8 字节
                # 3. 非阻塞拷贝提高效率
                self.buffer[offset : offset + weight.nbytes].copy_(weight.view(-1).view(torch.uint8), non_blocking=True)
                offset += weight.nbytes

            # 发送最后一个桶（可能未满）
            get_torch_device().synchronize()
            self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": True})
            self.socket.recv()
        finally:
            # 确保资源被清理
            self._cleanup()

    def _init_socket(self):
        """初始化 ZMQ REQ socket 并绑定到指定路径。

        REQ socket 是请求-响应模式中的请求端：
        - 调用 send() 后必须先调用 recv() 等待响应
        - 形成 send-recv-send-recv 的严格交替模式
        """
        self.socket = self.zmq_context.socket(zmq.REQ)
        self.socket.bind(self.zmq_handle)

    def _init_buffer(self):
        """初始化通信缓冲区。

        根据传输模式创建不同类型的缓冲区：
        - CUDA IPC 模式：在 GPU 上分配内存，使用 reduce_tensor 序列化句柄
        - 共享内存模式：使用系统共享内存，适用于 NPU 等非 CUDA 设备

        握手流程：
            1. 发送方创建缓冲区并发送访问信息
            2. 接收方收到后重建缓冲区访问
            3. 接收方发送确认，握手完成
        """
        buffer, shm = None, None
        if not self.use_shm:
            # CUDA IPC 模式：在 GPU 上分配缓冲区
            buffer = torch.empty(self.bucket_size, dtype=torch.uint8, device=f"{get_device_name()}:{get_device_id()}")
            # reduce_tensor 将 GPU 张量转换为可跨进程传递的句柄
            handle = reduce_tensor(buffer)
            # 发送句柄给接收方
            self.socket.send_pyobj(handle)
        else:
            # 共享内存模式：使用系统共享内存（NPU 兼容）
            import uuid

            # 生成唯一的共享内存名称
            shm_name = f"verl_weights_{uuid.uuid4().hex}"
            shm = create_shared_memory(self.bucket_size, shm_name)
            # 从共享内存创建张量视图
            buffer = torch.frombuffer(shm.buf, dtype=torch.uint8)

            # 发送共享内存元数据给接收方
            comm_metadata = {"name": shm_name, "size": self.bucket_size}
            self.socket.send_pyobj(comm_metadata)

        # 等待接收方确认准备就绪
        self.socket.recv()
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """清理资源。

        释放 socket、缓冲区和共享内存等资源，并触发垃圾回收和 GPU 缓存清理。
        这是防止内存泄漏的关键步骤。
        """
        # 关闭 ZMQ socket
        if self.socket is not None:
            self.socket.close()
            self.socket = None

        # 释放缓冲区引用
        del self.buffer
        self.buffer = None

        # 释放共享内存（仅在使用共享内存模式时）
        if self.shm is not None:
            self.shm.close()  # 关闭访问
            self.shm.unlink()  # 删除共享内存段
            del self.shm
            self.shm = None

        # 强制垃圾回收
        gc.collect()
        # 清理 GPU IPC 资源（释放跨进程共享的张量句柄）
        get_torch_device().ipc_collect()
        # 清空 GPU 缓存
        get_torch_device().empty_cache()


class BucketedWeightReceiver:
    """分桶式权重接收器。

    通过 ZMQ + IPC 从发送方接收模型权重，并通过回调函数处理每个桶的权重。

    使用场景：
        - Rollout 进程接收 Actor 进程发送的权重更新
        - 分布式推理工作进程接收主进程的权重

    工作流程：
        1. 初始化 ZMQ REP socket 并连接
        2. 接收并重建通信缓冲区
        3. 循环接收桶元数据
        4. 从缓冲区提取权重张量
        5. 调用回调函数处理权重
        6. 发送确认，继续下一个桶

    Args:
        zmq_handle: ZMQ IPC socket 路径（必须与发送方匹配）
        device: 接收张量的目标设备
        use_shm: 是否使用共享内存代替 CUDA IPC，默认 False
    """

    def __init__(
        self,
        zmq_handle: str,
        device: torch.device,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.device = device
        self.use_shm = use_shm

        # 使用单例模式获取 ZMQ context
        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None

    def receive_weights(self, on_bucket_received: callable):
        """接收权重并通过回调处理每个桶。

        Args:
            on_bucket_received: 回调函数，签名为 (weights: list[(name, tensor)]) -> None
                每接收一个桶就调用一次，用于将权重加载到模型中

        处理流程：
            1. 初始化 socket 和缓冲区
            2. 接收桶元数据
            3. 从缓冲区重建权重张量
            4. 调用回调函数处理权重
            5. 发送确认，等待下一个桶或结束
        """
        try:
            self._init_socket()
            self._init_buffer()

            # 接收桶并更新权重
            while True:
                # 接收桶元数据
                metadata = self.socket.recv_pyobj()
                weights, tensor = [], None

                # 遍历桶中的所有权重
                for name, meta in metadata["bucket_meta"].items():
                    shape, dtype, offset = meta["shape"], meta["dtype"], meta["offset"]
                    # 计算权重在缓冲区中的大小
                    size = dtype.itemsize * shape.numel()
                    # 从缓冲区视图重建张量：
                    # 1. 切片获取数据范围
                    # 2. 视图为正确 dtype
                    # 3. 视图为正确 shape
                    tensor = self.buffer[offset : offset + size].view(dtype=dtype).view(shape)

                    # 共享内存模式：数据在 CPU，需要显式传输到 GPU
                    if self.use_shm:
                        tensor = tensor.to(self.device)

                    weights.append((name, tensor))

                # 调用回调处理此桶的权重
                on_bucket_received(weights)

                # 同步 GPU 确保权重已被正确处理
                get_torch_device().synchronize()
                # 发送确认
                self.socket.send(b"")

                # 清理临时变量，释放内存
                del weights, tensor

                # 检查是否是最后一个桶
                if metadata["is_last"]:
                    break
        finally:
            # 确保资源被清理
            self._cleanup()

    def _init_socket(self):
        """初始化 ZMQ REP socket 并连接到发送方的地址。

        REP socket 是请求-响应模式中的响应端：
        - 必须先调用 recv() 等待请求
        - 处理后调用 send() 发送响应
        - 形成 recv-send-recv-send 的严格交替模式
        """
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.connect(self.zmq_handle)

    def _init_buffer(self):
        """接收并重建通信缓冲区。

        握手流程：
            1. 接收发送方发来的缓冲区访问信息
            2. 根据模式重建缓冲区访问
            3. 发送确认，表示准备就绪
        """
        # 接收缓冲区元数据
        comm_metadata = self.socket.recv_pyobj()
        buffer, shm = None, None

        if not self.use_shm:
            # CUDA IPC 模式：从句柄重建 GPU 缓冲区
            handle = comm_metadata
            buffer = rebuild_ipc(handle, self.device.index)
            assert buffer.dtype == torch.uint8
        else:
            # 共享内存模式：附加到发送方创建的共享内存
            shm_name = comm_metadata["name"]
            shm_size = comm_metadata["size"]
            buffer, shm = rebuild_shared_memory(shm_name, shm_size, dtype=torch.uint8)

        # 发送确认，表示缓冲区已准备好
        self.socket.send(b"")
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """清理资源。

        释放 socket、缓冲区和共享内存等资源。
        注意：相对于发送方，接收方不调用 unlink()，因为共享内存由发送方创建和销毁。
        """
        # 关闭 ZMQ socket
        if self.socket is not None:
            self.socket.close()
            self.socket = None

        # 在释放缓冲区前同步 GPU，确保所有异步操作完成
        # 这包括 clone()、.to() 等可能引用缓冲区的操作
        get_torch_device().synchronize()

        # 释放缓冲区引用
        del self.buffer
        self.buffer = None

        # 释放共享内存访问（不删除，由发送方负责删除）
        if self.shm is not None:
            self.shm.close()
            del self.shm
            self.shm = None

        # 强制垃圾回收
        gc.collect()
        # 清理 GPU IPC 资源
        get_torch_device().ipc_collect()
        # 清空 GPU 缓存
        get_torch_device().empty_cache()
