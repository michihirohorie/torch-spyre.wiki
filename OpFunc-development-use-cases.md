**Case 1: Does target op match an existing DDL?**
* If yes, you can just use the DDL in torch-spyre
    * Register the target op in torch-spyre
        * Disable the upstream decomposition (with monkey patch) if the op is decomposed into multiple ops in the generated fx graph
    * [Case 1 workflow - gelu- ](https://github.com/michihirohorie/torch-spyre/wiki/Case-1-workflow)
    * Example: [gelu](https://github.com/torch-spyre/torch-spyre/pull/246), [mean](https://github.com/torch-spyre/torch-spyre/pull/109)

**Case 2: Does target op not match an existing DDL, but can easily define one?**
* If yes, you can first try to define a new DDL in DeepTools
    * Define a DDL in DeepTools, then try Case 1.
    * Example: ne

**Case 3: Can target op be implemented using other DDLs?**
* Goal is to maximize the reuse of existing DDLs. So, check if sub-ops in the FX graph match any DDL. 
    * A. If upstream decomposition works, use it and try Case 1. 
        * Example: Softmax.
    *  B. If no suitable decomposition exists or it does not fit DDLs
        * Try to define a custom decomposition to align custom sub-op decomposition with DDL
            * Example: LayerNorm
        * If it is still too difficult, try Case 5.

**Case 4: Is target op data operation?**
* DeepTools does not have a DDL for data operation but it still generates SDSC via dcg
* First try to run DeepTools and find the generated SDSCs
* Next step is to try to …


**Case 5: CPU fallback**
* If it turned out compiling the target op is difficult, you can define CPU fallback (1. sin, cos, arange, new_ones,  2. full->fill->cpu fallback)
    * Define an eager CPU fallback in torch_spyre/fallbacks.py
