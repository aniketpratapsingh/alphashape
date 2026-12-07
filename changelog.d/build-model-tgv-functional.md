Added

- **BuildModel TGV functional.** `chunk.buildModel(ooc_functional="tgv", functional_lambda_data=1.0, functional_lambda_tv=0.1, functional_lambda_tgv=0.2, functional_sigma=1.0)` regularises the fused depth-map volume with second-order total generalised variation (Chambolle-Pock, diagonally preconditioned; `"tikhonov"` is also available), which removes the staircasing TV leaves on ramps. The default `ooc_functional="tv"` is the existing TV-L1 fusion, so BuildModel's default output is unchanged.
