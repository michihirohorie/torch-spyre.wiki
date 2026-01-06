1. Find target op in existing DDLs
    * You can find DeepTools supports [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in unary_parallel.ddl
2. Check if gelu op is unexpectedly decomposed into sub ops.
    * Gelu is decomposed into sub ops in the fx graph.

Write [gelu sample](https://github.com/torch-spyre/torch-spyre/blob/main/examples/gelu.py) code:
```
import torch

import torch.nn.functional as F

DEVICE = torch.device("spyre")
torch.manual_seed(0xAFFE)

# Create input tensor
x = torch.rand(512, 1024, dtype=torch.float16)

# Compute softplus on the cpu
cpu_result = F.gelu(x)

# Send input tensor to device
x_device = x.to(DEVICE)

# Compute on the device in compiled mode and get the result back to the host
compiled = torch.compile(lambda a: F.gelu(a))
compiled_result = compiled(x_device).cpu()

```

```
class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[512, 1024]"):
         # File: /home/horie/dt-inductor/torch-spyre/examples/gelu.py:31 in <lambda>, code: compiled = torch.compile(lambda a: F.gelu(a))
        mul: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(arg0_1, 0.5)
        mul_1: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(arg0_1, 0.7071067811865476);  arg0_1 = None
        erf: "f16[512, 1024]" = torch.ops.aten.erf.default(mul_1);  mul_1 = None
        add: "f16[512, 1024]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_2: "f16[512, 1024]" = torch.ops.aten.mul.Tensor(mul, add);  mul = add = None
        return (mul_2,)
```