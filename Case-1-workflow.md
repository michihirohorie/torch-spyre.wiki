1. Find target op in existing DDLs
    * You can find DeepTools supports [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in unary_parallel.ddl
2. Check if the upstream decomposition unexpectedly decomposes target op into sub ops.
    * For example, gelu is decomposed into sub ops in the fx graph.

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