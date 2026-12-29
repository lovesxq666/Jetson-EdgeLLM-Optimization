#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace half2_lmhead
{

using namespace nvinfer1;

constexpr int K = 2048;
constexpr int N = 151936;
constexpr int BLOCK = 128;

constexpr char NAME[] = "Half2LmHeadPlugin";
constexpr char VERSION[] = "1";

__global__ void half2_lm_head(
    const half* __restrict__ W,
    const half* __restrict__ x,
    half* __restrict__ y)
{
    int lane = threadIdx.x % 32;

    int row =
        blockIdx.x * (blockDim.x / 32)
        + threadIdx.x / 32;

    if (row >= N) return;

    const half2* w2 =
        reinterpret_cast<const half2*>(
            W + static_cast<size_t>(row) * K
        );

    const half2* x2 =
        reinterpret_cast<const half2*>(x);

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int j = lane; j < K / 2; j += 32)
    {
        float2 w = __half22float2(w2[j]);
        float2 v = __half22float2(x2[j]);

        sum0 = fmaf(w.x, v.x, sum0);
        sum1 = fmaf(w.y, v.y, sum1);
    }

    float sum = sum0 + sum1;

    for (int offset = 16;
         offset > 0;
         offset /= 2)
    {
        sum += __shfl_down_sync(
            0xffffffff, sum, offset
        );
    }

    if (lane == 0)
    {
        y[row] = __float2half_rn(sum);
    }
}

class Half2LmHeadPlugin final :
    public IPluginV3,
    public IPluginV3OneCore,
    public IPluginV3OneBuild,
    public IPluginV3OneRuntime
{
private:
    PluginFieldCollection mFields{0, nullptr};

public:

    IPluginCapability* getCapabilityInterface(
        PluginCapabilityType type) noexcept override
    {
        switch (type)
        {
        case PluginCapabilityType::kCORE:
            return static_cast<IPluginV3OneCore*>(this);

        case PluginCapabilityType::kBUILD:
            return static_cast<IPluginV3OneBuild*>(this);

        case PluginCapabilityType::kRUNTIME:
            return static_cast<IPluginV3OneRuntime*>(this);
        }

        return nullptr;
    }

    IPluginV3* clone() noexcept override
    {
        try
        {
            return new Half2LmHeadPlugin();
        }
        catch (...)
        {
            return nullptr;
        }
    }

    char const* getPluginName()
        const noexcept override
    {
        return NAME;
    }

    char const* getPluginVersion()
        const noexcept override
    {
        return VERSION;
    }

    char const* getPluginNamespace()
        const noexcept override
    {
        return "";
    }

    int32_t getNbOutputs()
        const noexcept override
    {
        return 1;
    }

    int32_t getOutputDataTypes(
        DataType* outputTypes,
        int32_t nbOutputs,
        DataType const* inputTypes,
        int32_t nbInputs)
        const noexcept override
    {
        if (nbInputs != 2 || nbOutputs != 1)
            return -1;

        if (inputTypes[0] != DataType::kHALF ||
            inputTypes[1] != DataType::kHALF)
            return -1;

        outputTypes[0] = DataType::kHALF;

        return 0;
    }

    int32_t getOutputShapes(
        DimsExprs const* inputs,
        int32_t nbInputs,
        DimsExprs const*,
        int32_t,
        DimsExprs* outputs,
        int32_t nbOutputs,
        IExprBuilder& builder)
        noexcept override
    {
        if (nbInputs != 2 || nbOutputs != 1)
            return -1;

        if (inputs[0].nbDims != 3 ||
            inputs[1].nbDims != 2)
            return -1;

        outputs[0].nbDims = 3;

        outputs[0].d[0] = inputs[0].d[0];
        outputs[0].d[1] = inputs[0].d[1];
        outputs[0].d[2] = builder.constant(N);

        return 0;
    }

    bool supportsFormatCombination(
        int32_t pos,
        DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs,
        int32_t nbOutputs)
        noexcept override
    {
        if (nbInputs != 2 || nbOutputs != 1)
            return false;

        if (pos < 0 || pos >= 3)
            return false;

        auto const& d = inOut[pos].desc;

        if (d.type != DataType::kHALF ||
            d.format != PluginFormat::kLINEAR)
            return false;

        if (pos == 0)
        {
            return d.dims.nbDims == 3
                && d.dims.d[2] == K;
        }

        if (pos == 1)
        {
            return d.dims.nbDims == 2
                && d.dims.d[0] == N
                && d.dims.d[1] == K;
        }

        return d.dims.nbDims == 3
            && d.dims.d[2] == N;
    }

    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in,
        int32_t nbInputs,
        DynamicPluginTensorDesc const*,
        int32_t nbOutputs)
        noexcept override
    {
        if (nbInputs != 2 || nbOutputs != 1)
            return -1;

        auto const& lo = in[0].min;
        auto const& hi = in[0].max;

        if (lo.nbDims != 3 || hi.nbDims != 3)
            return -1;

        if (lo.d[0] != 1 || hi.d[0] != 1 ||
            lo.d[1] != 1 || hi.d[1] != 1 ||
            lo.d[2] != K || hi.d[2] != K)
            return -1;

        return 0;
    }

    size_t getWorkspaceSize(
        DynamicPluginTensorDesc const*,
        int32_t,
        DynamicPluginTensorDesc const*,
        int32_t)
        const noexcept override
    {
        return 0;
    }

    int32_t onShapeChange(
        PluginTensorDesc const* in,
        int32_t nbInputs,
        PluginTensorDesc const* out,
        int32_t nbOutputs)
        noexcept override
    {
        if (nbInputs != 2 || nbOutputs != 1)
            return -1;

        auto const& x = in[0].dims;
        auto const& w = in[1].dims;
        auto const& y = out[0].dims;

        if (x.nbDims != 3 ||
            w.nbDims != 2 ||
            y.nbDims != 3)
            return -1;

        if (x.d[0] != 1 ||
            x.d[1] != 1 ||
            x.d[2] != K)
            return -1;

        if (w.d[0] != N ||
            w.d[1] != K)
            return -1;

        if (y.d[0] != 1 ||
            y.d[1] != 1 ||
            y.d[2] != N)
            return -1;

        return 0;
    }

    int32_t enqueue(
        PluginTensorDesc const* inputDesc,
        PluginTensorDesc const* outputDesc,
        void const* const* inputs,
        void* const* outputs,
        void*,
        cudaStream_t stream)
        noexcept override
    {
        if (onShapeChange(
            inputDesc, 2, outputDesc, 1) != 0)
            return -1;

        auto const* x =
            static_cast<const half*>(inputs[0]);

        auto const* W =
            static_cast<const half*>(inputs[1]);

        auto* y =
            static_cast<half*>(outputs[0]);

        if (!x || !W || !y)
            return -1;

        if ((reinterpret_cast<uintptr_t>(x) % 4) ||
            (reinterpret_cast<uintptr_t>(W) % 4))
            return -1;

        constexpr int WARPS = BLOCK / 32;

        constexpr int GRID =
            (N + WARPS - 1) / WARPS;

        half2_lm_head<<<GRID, BLOCK, 0, stream>>>(
            W, x, y
        );

        return cudaPeekAtLastError()
            == cudaSuccess ? 0 : -1;
    }

    IPluginV3* attachToContext(
        IPluginResourceContext*)
        noexcept override
    {
        return clone();
    }

    PluginFieldCollection const*
    getFieldsToSerialize() noexcept override
    {
        return &mFields;
    }
};

class Half2LmHeadPluginCreator final :
    public IPluginCreatorV3One
{
private:
    PluginFieldCollection mFields{0, nullptr};

public:

    char const* getPluginName()
        const noexcept override
    {
        return NAME;
    }

    char const* getPluginVersion()
        const noexcept override
    {
        return VERSION;
    }

    char const* getPluginNamespace()
        const noexcept override
    {
        return "";
    }

    PluginFieldCollection const*
    getFieldNames() noexcept override
    {
        return &mFields;
    }

    IPluginV3* createPlugin(
        char const*,
        PluginFieldCollection const* fc,
        TensorRTPhase)
        noexcept override
    {
        if (fc && fc->nbFields != 0)
            return nullptr;

        try
        {
            return new Half2LmHeadPlugin();
        }
        catch (...)
        {
            return nullptr;
        }
    }
};

REGISTER_TENSORRT_PLUGIN(
    Half2LmHeadPluginCreator
);

}
