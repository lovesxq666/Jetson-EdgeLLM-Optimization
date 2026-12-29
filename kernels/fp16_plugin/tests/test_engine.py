import ctypes as C
import time
import numpy as np
import tensorrt as trt
from pathlib import Path

K = 2048
N = 151936

ROOT = Path.cwd()

LIB = ROOT / "plugin/build/libhalf2_lm_head_plugin.so"

WEIGHT = ROOT / "results/real_weight/weight_fp16.bin"

OUT = ROOT / "plugin/results"

LOGGER = trt.Logger(trt.Logger.WARNING)

plugin_lib = C.CDLL(
    str(LIB), mode=C.RTLD_GLOBAL
)

cuda = C.CDLL("libcudart.so.12")

P = C.c_void_p
I = C.c_int
S = C.c_size_t

def bind(name, args):
    fn = getattr(cuda, name)
    fn.argtypes = args
    fn.restype = I
    return fn

malloc = bind("cudaMalloc", [C.POINTER(P), S])
free = bind("cudaFree", [P])

memcpy = bind("cudaMemcpy", [P, P, S, I])

stream_create = bind(
    "cudaStreamCreate", [C.POINTER(P)]
)

stream_sync = bind(
    "cudaStreamSynchronize", [P]
)

stream_destroy = bind(
    "cudaStreamDestroy", [P]
)

event_create = bind(
    "cudaEventCreate", [C.POINTER(P)]
)

event_record = bind(
    "cudaEventRecord", [P, P]
)

event_sync = bind(
    "cudaEventSynchronize", [P]
)

event_elapsed = bind(
    "cudaEventElapsedTime",
    [C.POINTER(C.c_float), P, P]
)

event_destroy = bind(
    "cudaEventDestroy", [P]
)

capture_begin = bind(
    "cudaStreamBeginCapture", [P, I]
)

capture_end = bind(
    "cudaStreamEndCapture", [P, C.POINTER(P)]
)

graph_instantiate = bind(
    "cudaGraphInstantiateWithFlags",
    [C.POINTER(P), P, C.c_ulonglong]
)

graph_launch = bind(
    "cudaGraphLaunch", [P, P]
)

graph_destroy = bind(
    "cudaGraphDestroy", [P]
)

graph_exec_destroy = bind(
    "cudaGraphExecDestroy", [P]
)

def check(code):
    if code != 0:
        raise RuntimeError(f"CUDA error: {code}")

def alloc(size):
    ptr = P()
    check(malloc(C.byref(ptr), size))
    return ptr

def h2d(dst, arr):
    check(memcpy(
        dst, P(arr.ctypes.data), arr.nbytes, 1
    ))

def d2h(arr, src):
    check(memcpy(
        P(arr.ctypes.data), src, arr.nbytes, 2
    ))

print("===== BUILD ENGINE =====", flush=True)

registry = trt.get_plugin_registry()

creator = registry.get_creator(
    "Half2LmHeadPlugin", "1", ""
)

assert creator is not None

plugin = creator.create_plugin(
    "lm_head",
    trt.PluginFieldCollection([]),
    trt.TensorRTPhase.BUILD
)

assert plugin is not None

builder = trt.Builder(LOGGER)

network = builder.create_network(0)

config = builder.create_builder_config()

config.set_flag(trt.BuilderFlag.FP16)

config.builder_optimization_level = 0

config.max_aux_streams = 0

config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    256 * 1024 * 1024
)

x = network.add_input(
    "hidden_state",
    trt.float16,
    (1, 1, K)
)

w = network.add_input(
    "weight",
    trt.float16,
    (N, K)
)

layer = network.add_plugin_v3(
    [x, w], [], plugin
)

assert layer is not None

layer.name = "custom_half2_lm_head"

y = layer.get_output(0)
y.name = "logits_fp16"

network.mark_output(y)

layer.set_output_type(0, trt.float16)
y.dtype = trt.float16

config.set_flag(
    trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS
)

print("Requested output dtype:", y.dtype)


start = time.perf_counter()

serialized = builder.build_serialized_network(
    network, config
)

assert serialized is not None, "Engine build failed"

engine_path = OUT / "half2_lm_head.engine"

engine_path.write_bytes(bytes(serialized))

print("Engine build: PASS")
print("Build seconds:", time.perf_counter() - start)
print("Engine bytes:", engine_path.stat().st_size)

print("\n===== DESERIALIZE ENGINE =====")

runtime = trt.Runtime(LOGGER)

engine = runtime.deserialize_cuda_engine(
    engine_path.read_bytes()
)

assert engine is not None

context = engine.create_execution_context()

assert context is not None

for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)

    print(
        name,
        engine.get_tensor_shape(name),
        engine.get_tensor_dtype(name)
    )

print("Engine deserialization: PASS")

expected = {
    "hidden_state": trt.float16,
    "weight": trt.float16,
    "logits_fp16": trt.float16,
}

for name, dtype in expected.items():
    actual = engine.get_tensor_dtype(name)

    print(
        "Dtype check:",
        name,
        "expected =", dtype,
        "actual =", actual
    )

    assert actual == dtype, (
        f"Unexpected tensor dtype: {name}"
    )

print("Engine tensor dtype validation: PASS")


print("\n===== LOAD REAL WEIGHTS =====")

assert WEIGHT.stat().st_size == N * K * 2

weight = np.memmap(
    WEIGHT,
    dtype=np.float16,
    mode="r",
    shape=(N, K)
)

def tensor_nbytes(name):
    shape = tuple(engine.get_tensor_shape(name))

    assert all(d > 0 for d in shape), shape

    dtype = np.dtype(
        trt.nptype(engine.get_tensor_dtype(name))
    )

    size = int(np.prod(shape)) * dtype.itemsize

    print(
        "Buffer:",
        name,
        "shape =", shape,
        "dtype =", dtype,
        "bytes =", size
    )

    return size

dx = alloc(tensor_nbytes("hidden_state"))
dw = alloc(tensor_nbytes("weight"))
dy = alloc(tensor_nbytes("logits_fp16"))


h2d(dw, weight)

assert context.set_tensor_address(
    "hidden_state", dx.value
)

assert context.set_tensor_address(
    "weight", dw.value
)

assert context.set_tensor_address(
    "logits_fp16", dy.value
)

stream = P()

check(stream_create(C.byref(stream)))

def run():
    assert context.execute_async_v3(
        stream_handle=stream.value
    )

def reference(inp):
    ref = np.empty(N, dtype=np.float32)

    x32 = inp.reshape(-1).astype(np.float32)

    for lo in range(0, N, 4096):
        hi = min(lo + 4096, N)

        ref[lo:hi] = (
            weight[lo:hi].astype(np.float32) @ x32
        )

    return ref.astype(np.float16)

print("\n===== NUMERICAL VALIDATION =====")

rng = np.random.default_rng(42)

output_dtype = np.dtype(
    trt.nptype(
        engine.get_tensor_dtype("logits_fp16")
    )
)

output = np.empty(N, dtype=output_dtype)

assert output.nbytes == tensor_nbytes("logits_fp16")

print("Output buffer validation: PASS")


for case in range(5):

    scale = [0.01, 0.1, 1.0, 2.0, 4.0][case]

    inp = (
        rng.standard_normal(K) * scale
    ).astype(np.float16).reshape(1, 1, K)

    h2d(dx, inp)

    run()
    check(stream_sync(stream))

    d2h(output, dy)

    ref = reference(inp)

    a = ref.astype(np.float32)
    b = output.astype(np.float32)

    err = np.abs(a - b)

    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & (err <= 1e-3 + 2e-3 * np.abs(a))
    )

    failed = int(np.count_nonzero(~valid))

    top1_ref = int(np.argmax(a))
    top1_out = int(np.argmax(b))

    top10_ref = set(np.argsort(a)[-10:])
    top10_out = set(np.argsort(b)[-10:])

    print(f"\nCase {case + 1}, scale={scale}")
    print("Max absolute error:", float(err.max()))
    print("RMSE:", float(np.sqrt(np.mean(err**2))))
    print("FP16 exact agreement:", float(np.mean(a == b)))
    print("Failed elements:", failed)
    print("Reference Top-1:", top1_ref)
    print("Plugin Top-1:", top1_out)
    print("Top-10 overlap:", len(top10_ref & top10_out))

    assert failed == 0, "Numerical validation failed"

    assert top1_ref == top1_out, "Top-1 mismatch"

    print("Correctness: PASS", flush=True)

print("\n===== LATENCY BENCHMARK =====")

def benchmark(fn, warmup=10, iterations=50):

    for _ in range(warmup):
        fn()

    check(stream_sync(stream))

    start = P()
    stop = P()

    check(event_create(C.byref(start)))
    check(event_create(C.byref(stop)))

    check(event_record(start, stream))

    for _ in range(iterations):
        fn()

    check(event_record(stop, stream))
    check(event_sync(stop))

    elapsed = C.c_float()

    check(event_elapsed(
        C.byref(elapsed), start, stop
    ))

    check(event_destroy(start))
    check(event_destroy(stop))

    return elapsed.value / iterations

for repeat in range(3):

    ms = benchmark(run)

    print(
        f"TensorRT repeat {repeat+1}: "
        f"{ms:.6f} ms"
    )

print("\n===== CUDA GRAPH TEST =====")

run()
check(stream_sync(stream))

graph = P()
graph_exec = P()

check(capture_begin(stream, 0))

run()

check(capture_end(stream, C.byref(graph)))

check(graph_instantiate(
    C.byref(graph_exec), graph, 0
))

def run_graph():
    check(graph_launch(graph_exec, stream))

run_graph()
check(stream_sync(stream))

graph_output = np.empty_like(output)

d2h(graph_output, dy)

assert np.array_equal(
    graph_output, output
), "CUDA Graph output mismatch"

print("CUDA Graph correctness: PASS")

for repeat in range(3):

    ms = benchmark(run_graph)

    print(
        f"CUDA Graph repeat {repeat+1}: "
        f"{ms:.6f} ms"
    )

check(graph_exec_destroy(graph_exec))
check(graph_destroy(graph))

del context

check(stream_destroy(stream))

for ptr in [dx, dw, dy]:
    check(free(ptr))

print("\n===== ALL PLUGIN ENGINE TESTS PASS =====")
