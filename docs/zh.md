# Pairax 使用指南

Pairax 把词表预先编成查找表，适合需要反复启动的命令行工具和多线程服务。当前验证范围是 cl100k_base 和 o200k_base 的普通文本编码。特殊标记和聊天模板由应用处理。

本源码版使用通用求解器处理西里尔文片段。请使用可信的本地词表重新生成缓存。第三方许可与归属见 [来源说明](NOTICE.md)。

## Python 快速开始

支持 Python 3.10 及以上版本，适用于 Windows x64 和 Linux x86-64（建议 glibc 2.35 及以上）。

    python -m pip install pairax-bpe==1.0.0rc6

    from pairax_bpe import get_encoding

    with get_encoding("cl100k_base") as enc:
        print(enc.encode("integrity"))  # [396, 68312]

也可换用 o200k_base。首次打开时，Pairax 从 OpenAI 下载对应词表，核对 SHA-256，在本地建表。输入文本留在本机，无需另装 tiktoken 或 Rust。建议打开一次，连续编码多条文本。

通过 cache_dir 参数或 PAIRAX_CACHE_DIR 环境变量指定自己控制的可信目录。首次建表后，用 get_encoding("cl100k_base", offline=True) 禁止联网。缓存中的词表 JSON 缺失或校验失败时会抛出 PairaxError。

## 从源码运行命令行工具

在源码根目录运行以下命令。如果安装了 Windows 发行包，可以直接使用包内的 pairax.exe。

    cargo build --release --locked
    python -m pip install tiktoken==0.12.0
    python tools/export_model.py cl100k_base cl.json
    target\release\pairax.exe prepare cl.json cl.pairax
    target\release\pairax.exe cached cl.json cl.pairax "你好，世界"

导出工具首次使用时可能联网获取词表。服务运行阶段只需本地文件。需要另一套词表时，把名称改为 o200k_base，另取一对文件名。

## 三种加载方式

- 开发时用 cached。它按原文件大小和修改时间检查缓存。Built 表示刚建表并保存，Mapped 表示直接映射。MemoryOnly 表示建表成功但落盘失败，下次还需重建。
- 固定部署用 mapped。它跳过源文件检查，可以只带预先生成的缓存。更换词表或引擎时，请重新生成缓存并使用新的版本路径。
- 长期运行用 stream。每行 UTF-8 输入对应一行 ID 数组。行末换行符不参与编码，空行返回空数组。要保留换行符，请用 cached 并通过标准输入传入全文。

## 短文本编码

CPython 加速包对 256 字节以内的 UTF-8 文本使用 C 扩展，直接调用同一个 Rust 编码器。短调用保留 GIL，较长输入通过 PyO3 调用同一套原生接口并释放 GIL。两条路径都遵循 reset 参数，每次返回新的 ID 列表。并行吞吐请单独评估批处理和线程池接口。

通过 enc.backend 查看后端，通过 enc.library_path 查看实际加载的 CPU 库。默认自动选择。可在打开实例前设置 PAIRAX_BACKEND 为 auto、bridge、pyo3 或 ctypes。自动模式优先组合两个扩展，仅有 C 扩展时长文回退到 ctypes，仅有 PyO3 时全程使用 PyO3。两个扩展都无法加载时使用 ctypes。强制指定缺失扩展时会报错。

## Python 多线程

    from pairax_bpe import Tokenizer

    with Tokenizer("cl.json", cache_path="cl.pairax") as root:
        print(root.cache_status, root.library_path)
        worker = root.fork()
    with worker:
        print(worker.encode("今天天气不错。"))

每个工作线程创建一个 worker，连续处理多条请求。fork 只创建进程内的共享句柄和独立工作区，不会启动子进程。默认每次编码重置请求状态。reset=False 可让同一工作区复用此前的片段结果。工作区内存会随输入增长。

## 计时怎么看

bench 输出首条编码和随后 31 次重置编码的中位数。模型加载时间单独写到标准错误。映射时系统可推迟读取数据页，首次编码仍会产生访存开销。请用自己的输入核对首条延迟和稳定吞吐。

只使用自己生成的可信缓存。请勿让上传接口直接接收缓存，也不要原地改写正在使用的文件。详见 [部署与验证](deployment.md)。

## 批量编码

    with Tokenizer("cl.json", cache_path="auto") as tok:
        ids, offsets = tok.encode_batch(["你好", "", "world"], output="buffer")
        for a, b in zip(offsets, offsets[1:]):
            print(ids[a:b].tolist())

默认返回嵌套列表。output="buffer" 返回两个 memoryview。安装 NumPy 后可用 output="numpy" 得到 uint32 的 ID 和 uintp 的偏移。第 i 条文本对应 ids[offsets[i]:offsets[i+1]]，空文本的左右偏移相等。关闭分词器后结果仍有效。

输入需要拼接为 UTF-8，Rust 也会整理各线程的结果。两种连续输出都省去了逐个构造 Python 整数的成本。底层按输入字节数预留 ID 空间，长期保存小切片时建议复制。

默认 workers=1。reset=False 要求单线程，以保留跨文档缓存顺序。大批量可试 workers=4。每次调用会临时创建额外线程和工作区。建议用实际语料比较线程数，短批次通常更适合单线程。

## 连续处理多批数据

    with Tokenizer("cl.json", cache_path="auto") as tok:
        with tok.pool(workers=4) as pool:
            for batch in batches:
                ids, offsets = pool.encode_batch(batch, output="numpy")

把线程池建在循环外。4 个执行通道包含当前调用线程，最多另建 3 个后台线程。pool.workers 返回实际通道上限。每个通道复用工作区，每条非空文档独立重置 memo。单篇文档不会拆给多个线程。目前按 64 KiB 粒度调度，小批次留在当前线程。

同一池上的调用依次执行。后台线程会复制各自负责的输入，缓冲区可能保留峰值容量。关闭池时等待后台线程退出。原分词器可先关闭，已返回的数据在池关闭后仍可用。每个进程单独创建池。若原生任务中断，请重新创建池。需要跨文档复用 memo 时请用原单线程接口。

## 连续输入与预分配输出

    import numpy as np
    from pairax_bpe import Tokenizer

    data = "hello世界".encode()
    cuts = np.array([0, 5, 5, len(data)], dtype=np.uintp)
    ids = np.empty(len(data), dtype=np.uint32)
    ends = np.empty(len(cuts), dtype=np.uintp)
    with Tokenizer("cl.json", cache_path="auto") as tok, tok.pool(4) as pool:
        flat, positions = pool.encode_packed(data, cuts)
        used = pool.encode_into(data, cuts, ids, ends)
        print(ids[:used], ends)

输入表示三篇文档，依次是 hello、空文本、世界。cuts 按 UTF-8 字节计，必须从零开始、单调不减、以总字节数结束，每个偏移都要落在字符边界。输出按 Token 计。需要 NFC 规范化的模型请用 encode_batch 处理非 ASCII 文本。

encode_packed 自动分配结果，默认返回两个 memoryview。encode_into 复用调用者的输出数组。为每个输入字节预留一个 uint32 位置，为每个输入边界预留一个 uintp 位置。数组须一维、连续、对齐、可写，四段内存彼此独立。调用期间独占这些缓冲区。每次只读取 ids[:used] 和 ends[:len(cuts)]，保留历史结果请在复用前复制。

已有 bytes 可直接传入，其他只读视图可能产生复制。后台线程仍会复制分段输入并整理结果。性能对比请将上游拼接及预分配的成本纳入自己的流水线。
