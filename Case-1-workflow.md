* Target op match an existing DDL
    * You can find DeepTools support [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in its DDL
* Check if the upstream decomposition unexpectedly decomposes target op into sub ops.
    * For example, gelu is decomposed 