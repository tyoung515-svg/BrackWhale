add_library(model_bailing_hybrid STATIC
  src/models/bailing_hybrid/adapter.cpp
  src/models/bailing_hybrid/pack.cpp
  src/models/bailing_hybrid/model.cpp
  src/models/bailing_hybrid/session.cpp
  src/models/bailing_hybrid/kernels/dflash2.cu
  src/models/bailing_hybrid/kernels/draft_ops.cu
  src/models/bailing_hybrid/kernels/kda.cu
  src/models/bailing_hybrid/kernels/mla.cu
  src/models/bailing_hybrid/kernels/router_noaux.cu)
target_include_directories(model_bailing_hybrid PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_bailing_hybrid PUBLIC model tokenizer engine_session session_core kernels window_gemm
  fp8_tma prefill_fp4 cublas_library core ${_gpu_runtime_target} warnings)

# Opt-in integration checks take paths to real Ling packs.
foreach(check IN ITEMS pack ubtree)
  add_executable(bailing_${check}_test EXCLUDE_FROM_ALL tests/models/bailing_hybrid/${check}_test.cpp)
  target_include_directories(bailing_${check}_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(bailing_${check}_test PRIVATE model_bailing_hybrid)
endforeach()
